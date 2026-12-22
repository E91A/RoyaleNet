"""RoyaleNet v3.3 simulator policy and public next-card forecast.

The recurrent state belongs to one game and seat. The successive policy heads
refine the same card and placement logits using public play history. All weights
and public lookup tables are embedded in the v3.3 checkpoint.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import decks as dc
from .model import RoyaleNet, RoyaleNetConfig
from .obs_extractor import CRForgeExtractor
from .stat_catalog import StatCatalog


KEYS = "board entities entity_ids entity_mask hand_feats hand_ids globals slot_mask tile_masks".split()

HISTORY = ["enemy_play_" + s for s in ("card", "ticks", "x", "y", "kind")]


class EventBlock(nn.Module):
    """Attend across public events or candidate cards."""

    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))

    def forward(self, x):
        b, length, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, length, 3, 4, d // 4).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, length, d)
        x = x + self.out(y)
        return x + self.ff(x)


def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class V3(nn.Module):
    """Encode the last eight public plays and adjust the recurrent Hog 2.6 policy."""

    def __init__(self, base, vocab):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.vocab = list(vocab)
        d = 128
        m = len(vocab)
        c = base.cfg.d_core
        self.card = nn.Embedding(m + 1, d, padding_idx=0)
        self.event = nn.Linear(10, d)
        self.position = nn.Parameter(torch.randn(1, 9, d) * 0.05)
        self.read = nn.Linear(c, d)
        self.blocks = nn.Sequential(EventBlock(d), EventBlock(d), nn.LayerNorm(d))
        self.forecast = nn.Linear(d, m)
        self.imminent = nn.Linear(d, 1)
        self.fuse = nn.Sequential(
            nn.Linear(c + 2 * d + 1, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 192), nn.SiLU()
        )
        self.shift = zero(nn.Linear(192, c))
        self.wait = zero(nn.Linear(192, 1))
        self.play = nn.Sequential(nn.Linear(192 + base.cfg.d_model, 128), nn.SiLU(), zero(nn.Linear(128, 1)))
        self.dv = zero(nn.Linear(192, 1))
        self.place = nn.Sequential(
            nn.Linear(192 + base.cfg.d_model, 128),
            nn.SiLU(),
            zero(nn.Linear(128, base.cfg.spatial_out_ch + 40)),
        )

    def state(self, x, h, hist):
        core, hn, sf, hand = self.base.encode(*x[:7], h)
        return (core, sf, hand, x[7], x[8], hist), hn

    def forward(self, s):
        core, sf, hand, sm, tm, history = s
        cid, t, x, y, k = history[:, :, :5].long().unbind(-1)
        vec = torch.cat(
            (
                torch.stack(
                    (
                        t.float().clamp(0, 1200) / 1200,
                        torch.log1p(t.clamp_min(0).float()) / 8,
                        x.float() / 18000,
                        y.float() / 32000,
                        (x >= 0).float(),
                    ),
                    -1,
                ),
                (k.unsqueeze(-1) == torch.arange(1, 6, device=k.device)).float(),
            ),
            -1,
        )
        tok = (self.card((cid + 1).clamp_min(0)) + self.event(vec)) * (k > 0).unsqueeze(-1)
        memory = self.blocks(torch.cat((self.read(core)[:, None], tok), 1) + self.position)[:, 0]
        pred = self.forecast(memory).float()
        soon = self.imminent(memory).float()
        expectation = pred.softmax(1) @ self.card.weight[1:]
        z = self.fuse(torch.cat((core, memory, expectation, soon.sigmoid()), -1))
        raw, ctx = self.base._card_logits(core + 0.35 * torch.tanh(self.shift(z).float()), hand, sm)
        pieces = torch.cat((ctx, z[:, None].expand(-1, 4, -1)), 2)
        bias = torch.cat((self.wait(z), self.play(pieces).squeeze(-1)), 1).float()
        logits = (raw + 1.6 * torch.tanh(bias)).masked_fill(~sm, -1e9)
        value = self.base.value(core)[0] + self.dv(z).squeeze(-1).float()
        return logits, value, ctx, z, pred, soon.squeeze(1)

    def tiles(self, s, o, i, j):
        sf = s[1][i]
        ctx = o[2][i, j]
        key = self.base.spatial_key(sf)
        old = self.base._tile_logits_for_slot(sf, key, ctx).float()
        delta = self.place(torch.cat((ctx, o[3][i]), 1)).float()
        dot = (key.float() * delta[:, 40:, None, None]).sum(1) / math.sqrt(key.shape[1])
        coarse = F.interpolate(
            delta[:, :40].reshape(-1, 1, 8, 5), size=(32, 18), mode="bilinear", align_corners=False
        )
        return (old + 2 * torch.tanh(dot.flatten(1) + coarse.flatten(1))).masked_fill(~s[4][i, j], -1e9)

    def act(self, s, o, sample=False):
        logc = o[0].log_softmax(1)
        card = torch.distributions.Categorical(logits=logc).sample() if sample else logc.argmax(1)
        lp = logc.gather(1, card[:, None]).squeeze(1)
        a = torch.zeros_like(card)
        i = torch.where(card > 0)[0]
        if i.numel():
            lt = self.tiles(s, o, i, card[i] - 1).log_softmax(1)
            tile = torch.distributions.Categorical(logits=lt).sample() if sample else lt.argmax(1)
            a[i] = 1 + (card[i] - 1) * 576 + tile
            lp[i] += lt.gather(1, tile[:, None]).squeeze(1)
        return a, lp

    def logp(self, s, o, a):
        a = a.reshape(len(s[0]), -1)
        card = (a + 575) // 576
        lp = o[0].log_softmax(1).gather(1, card)
        i, j = torch.where(a > 0)
        if i.numel():
            logt = self.tiles(s, o, i, card[i, j] - 1).log_softmax(1)
            lp = lp.index_put((i, j), lp[i, j] + logt.gather(1, ((a[i, j] - 1) % 576)[:, None]).squeeze(1))
        return lp


GROUPS = [
    dc.WINCONS,
    dc.MINI_TANKS,
    dc.ANTI_AIR,
    dc.SWARM_CYCLE,
    dc.BUILDINGS,
    dc.SMALL_SPELLS,
    dc.BIG_SPELLS,
]


class V31(V3):
    """Frozen v3 plus a cycle-aware pointer and policy corrections conditioned on expected threats."""

    def __init__(self, base, vocab, tables):
        super().__init__(base, vocab)
        self.requires_grad_(False)
        facts, pool, compat = tables
        self.register_buffer("facts", facts)
        self.register_buffer("pool", pool)
        self.register_buffer("compat", compat)
        self.register_buffer("order", torch.arange(8).float() / 7)
        self.context = nn.Sequential(nn.Linear(self.base.cfg.d_core + 10, 128), nn.LayerNorm(128), nn.SiLU())
        self.describe = nn.Sequential(nn.Linear(facts.size(1), 64), nn.SiLU(), nn.Linear(64, 48))
        self.encode_option = nn.Sequential(
            nn.Linear(48 + 16, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 96)
        )
        self.compare = EventBlock(96)
        self.score = nn.Sequential(nn.Linear(96 + 128, 96), nn.SiLU(), nn.Linear(96, 1))
        self.unknown = nn.Sequential(nn.Linear(128 + 96, 96), nn.SiLU(), nn.Linear(96, len(pool) + 2))
        self.strategy = nn.Sequential(
            nn.Linear(128 + 96 + 48 + 2, 144), nn.LayerNorm(144), nn.SiLU(), nn.Linear(144, 128), nn.SiLU()
        )
        self.change = nn.Sequential(
            nn.Linear(128 + self.base.cfg.d_model, 96),
            nn.SiLU(),
            zero(nn.Linear(96, 1 + 40 + self.base.cfg.spatial_out_ch)),
        )
        self.wait_value = zero(nn.Linear(128, 2))

    def forward(self, s):
        parent = super().forward(s)
        core, _, _, mask, _, history = s
        m = len(self.vocab)
        seen = history[:, :, 5].long()
        shown = (seen >= 0) & (seen < m)
        safe = seen.clamp(0, m - 1)
        dest = torch.where(shown, safe, m)
        previous = history[:, :, 0].long()
        matches = (safe[:, :, None] == previous[:, None, :]) & shown[:, :, None]
        cooling = matches[:, :, :4].any(2)
        age = torch.where(matches, history[:, None, :, 1], 1.0e4).amin(2).clamp(0, 2000)
        fit = self.compat[dest].all(1).any(1, keepdim=True).float()
        globals_ = history[:, :, 6].float()
        nknown = shown.sum(1, keepdim=True).float()
        ctx = self.context(torch.cat((core, globals_, fit, nknown / 8), 1))
        old = parent[4].log_softmax(1)
        clue = (old.gather(1, safe).clamp(-8, 0) + 4.0) / 4.0 * fit
        numeric = torch.cat(
            (
                matches.float(),
                torch.stack(
                    (
                        cooling.float(),
                        matches.sum(2).float() / 2,
                        torch.log1p(age) / 8,
                        (age >= 2000).float(),
                        self.order[None, :].expand_as(age),
                        shown.float(),
                        clue,
                        fit.expand_as(age),
                    ),
                    2,
                ),
            ),
            2,
        )
        descriptors = self.describe(self.facts)
        options = self.encode_option(torch.cat((descriptors[safe] * shown[:, :, None], numeric), 2))
        options = self.compare(options) * shown[:, :, None]
        summary = options.sum(1) / nknown.clamp_min(1)
        repeat = self.score(torch.cat((options, ctx[:, None].expand(-1, 8, -1)), 2)).squeeze(-1).float()
        repeat = repeat + 1.25 * clue - 9.0 * cooling.float()
        repeat = repeat.masked_fill(~shown, -1.0e6)
        new = self.unknown(torch.cat((ctx, summary), 1)).float()
        new_gate = new[:, :1].masked_fill(nknown >= 8, -1.0e6)
        # Split forecast probability between returning public cards and an unseen identity.
        choice = torch.cat((repeat, new_gate), 1).log_softmax(1)
        full = core.new_full((len(core), m + 1), -26.0)
        prior = new[:, 2:] + 0.25 * fit * old[:, self.pool].clamp(-8, 0)
        full = full.scatter(1, self.pool[None].expand(len(core), -1), prior)
        full = full.scatter(1, dest, -1.0e6)
        fresh = full[:, :m].log_softmax(1) + choice[:, 8:9]
        pred = F.pad(fresh, (0, 1), value=-1.0e6).scatter(1, dest, choice[:, :8])[:, :m]
        probs = pred.softmax(1)
        risk = probs @ descriptors
        soon = new[:, 1] + parent[5].detach() * 0.4
        intelligence = self.strategy(
            torch.cat((ctx, summary, risk, soon.sigmoid()[:, None], choice[:, 8:].exp()), 1)
        )
        corr = self.change(torch.cat((intelligence[:, None].expand(-1, 4, -1), parent[2]), 2)).float()
        wv = self.wait_value(intelligence).float()
        change = torch.cat((wv[:, :1], corr[:, :, 0]), 1)
        logits = (parent[0] + 1.5 * torch.tanh(change)).masked_fill(~mask, -1.0e9)
        return (
            logits,
            parent[1] + wv[:, 1],
            parent[2],
            parent[3],
            pred,
            soon,
            corr[:, :, 1:],
            parent[0],
            parent[4],
        )

    def tiles(self, s, o, i, j):
        raw = super().tiles(s, o, i, j)
        correction = o[6][i, j]
        coarse = F.interpolate(
            correction[:, :40].reshape(-1, 1, 8, 5), size=(32, 18), mode="bilinear", align_corners=False
        )
        spatial = self.base.spatial_key(s[1][i]).float()
        local = (spatial * correction[:, 40:, None, None]).sum(1) / math.sqrt(spatial.shape[1])
        return (raw + 1.9 * torch.tanh(coarse.flatten(1) + local.flatten(1))).masked_fill(~s[4][i, j], -1.0e9)


class V32(V31):
    """Frozen v3.1 plus deck completion, next-play likelihood and tactical adjustments."""

    def __init__(self, base, vocab, tables):
        super().__init__(base, vocab, tables)
        self.requires_grad_(False)
        n = len(self.pool)
        inv = torch.full((len(self.vocab) + 1,), n, dtype=torch.long)
        inv[self.pool] = torch.arange(n)
        self.register_buffer("inverse_id", inv)
        self.register_buffer("allowed", inv[:-1] < n)
        self.identity = nn.Embedding(n + 1, 48, padding_idx=n)
        self.physical = nn.Sequential(nn.Linear(self.facts.shape[1], 64), nn.SiLU(), nn.Linear(64, 48))
        self.normalize_card = nn.LayerNorm(48)
        self.complete = nn.Sequential(
            nn.Linear(48 + 7 + 1, 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, n)
        )
        self.intent = nn.Sequential(
            nn.Linear(self.base.cfg.d_core + 8, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, 96),
            nn.SiLU(),
        )
        self.energy = nn.Linear(96, 48)
        self.card_bias = nn.Parameter(torch.zeros(n))
        self.gate_new = nn.Sequential(nn.Linear(96 + 48 + 4, 64), nn.SiLU(), zero(nn.Linear(64, 1)))
        self.tactics = nn.Sequential(
            nn.Linear(self.base.cfg.d_core + 192 + 96 + 48 + 48 + 8 + 5 + 3, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Linear(224, 160),
            nn.SiLU(),
        )
        self.slot_adjust = nn.Sequential(
            nn.Linear(160 + 2 * self.base.cfg.d_model, 160),
            nn.SiLU(),
            zero(nn.Linear(160, 1 + 40 + self.base.cfg.spatial_out_ch)),
        )
        self.idle_adjust = zero(nn.Linear(160, 1))
        self.outcome = nn.Sequential(nn.Linear(160, 96), nn.SiLU(), zero(nn.Linear(96, 1)))

    def vectors(self):
        return self.normalize_card(self.identity.weight[:-1] + self.physical(self.facts[self.pool]))

    def complete_deck(self, public, keys):
        amount = public.sum(1, keepdim=True)
        summary = public @ keys / (1.0 + amount).sqrt()
        roles = public @ self.facts[self.pool, :7]
        return self.complete(torch.cat((summary, roles / 4.0, amount / 8.0), 1)).float(), summary

    def forward(self, s):
        with torch.no_grad():
            ref = super().forward(s)
        core, _, hand, mask, _, history = s
        seen = history[:, :, 5].long()
        known = seen >= 0
        sid = torch.where(known, seen, len(self.vocab))
        idx = self.inverse_id[sid]
        visible = core.new_zeros((len(core), len(self.pool) + 1)).scatter(1, idx, 1.0)[:, :-1].contiguous()
        keys = self.vectors()
        completion, summary = self.complete_deck(visible, keys)
        count = known.sum(1, keepdim=True)
        fit = self.compat[sid].all(1).any(1, keepdim=True).float()
        g = history[:, :, 6].float()
        q = self.intent(torch.cat((core, g), 1))
        # Learn which cards fit the situation even on repeat events. Learn membership separately.
        action_energy = (self.energy(q) @ keys.T).float() / 4.0 + self.card_bias
        old = ref[4].log_softmax(1)
        old_pool = old[:, self.pool]
        is_new = visible < 0.5
        new_mass = old_pool.masked_fill(~is_new, -1e6).logsumexp(1, keepdim=True).clamp(-25.0, 0.0)
        old_cond = (old_pool - new_mass).clamp(-9.0, 0.0)
        contextual = action_energy + 0.70 * F.logsigmoid(completion).clamp(-8, 0)
        blend = 0.42 + 0.39 * fit
        novel = (blend * old_cond + contextual).masked_fill(~is_new, -1e6).log_softmax(1)
        recency = torch.cat((new_mass.clamp(-8, 0) / 8, count.float() / 8, ref[5].sigmoid()[:, None], fit), 1)
        amend = self.gate_new(torch.cat((q, summary, recency), 1)).float()
        # The calibrated novelty gate changes total mass. Never remove previously revealed cards at test time.
        lift = (1.0 - fit) * 0.55 + 1.5 * torch.tanh(amend)
        candidate = torch.where(is_new, novel + new_mass + lift, old_pool)
        candidate = torch.where(count >= 8, old_pool, candidate)
        pred = old.scatter(1, self.pool[None].expand(len(core), -1), candidate).log_softmax(1)
        prob = pred[:, self.pool].exp()
        threat = prob @ keys
        latent = completion.masked_fill(~is_new, -1e6).softmax(1) @ keys
        latent = latent * (count < 8).float()
        details = torch.cat(
            (
                prob.max(1, keepdim=True).values,
                (is_new * prob).sum(1, keepdim=True),
                ref[5].sigmoid()[:, None],
            ),
            1,
        )
        # Separate gradients protect the forecast from a shortcut through the action loss.
        strat = self.tactics(
            torch.cat(
                (
                    core,
                    ref[3],
                    q.detach(),
                    threat.detach(),
                    latent.detach(),
                    g,
                    ref[0].softmax(1),
                    details.detach(),
                ),
                1,
            )
        )
        tweak = self.slot_adjust(
            torch.cat((strat[:, None].expand(-1, 4, -1), ref[2], hand[:, :4]), 2)
        ).float()
        adjust = torch.cat((self.idle_adjust(strat).float(), tweak[:, :, 0]), 1)
        logits = (ref[0] + 2.0 * torch.tanh(adjust)).masked_fill(~mask, -1.0e9)
        value = ref[1] + self.outcome(strat).squeeze(1).float()
        return (
            logits,
            value,
            ref[2],
            ref[3],
            pred,
            ref[5],
            ref[6],
            ref[0],
            ref[4],
            tweak[:, :, 1:],
            novel,
            action_energy,
            completion,
        )

    def tiles(self, s, o, i, j):
        prior = super().tiles(s, o, i, j)
        corr = o[9][i, j]
        coarse = F.interpolate(
            corr[:, :40].reshape(-1, 1, 8, 5), size=(32, 18), mode="bilinear", align_corners=False
        )
        sk = self.base.spatial_key(s[1][i]).float()
        local = (sk * corr[:, 40:, None, None]).sum(1) / math.sqrt(sk.size(1))
        return (prior + 2.3 * torch.tanh(coarse.flatten(1) + local.flatten(1))).masked_fill(
            ~s[4][i, j], -1.0e9
        )


class V33(V32):
    """Six latent strategic choices over a frozen, recurrent public-state encoder.
    Predict how each card or wait option affects the next exchange and its likely reply.
    """

    def __init__(self, base, vocab, tables):
        super().__init__(base, vocab, tables)
        self.requires_grad_(False)
        c = self.base.cfg.d_core
        m = self.base.cfg.d_model
        n = len(self.pool)
        self.plan_input = nn.Sequential(
            nn.Linear(c + 192 + 48 + 48 + 8 + 4, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Linear(224, 128),
            nn.SiLU(),
        )
        self.options = nn.Linear(128, 6)
        self.expert = nn.Linear(128, 6 * 48)
        self.unrevealed = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), zero(nn.Linear(96, n)))
        self.missing = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), zero(nn.Linear(96, n)))
        self.objectives = nn.Sequential(nn.Linear(128 + 48 + 48, 144), nn.LayerNorm(144), nn.SiLU())
        self.rest = nn.Parameter(torch.zeros(1, 1, 2 * m))
        self.slot_context = nn.Sequential(
            nn.Linear(144 + 2 * m + 1, 144), nn.LayerNorm(144), nn.SiLU(), nn.Linear(144, 112), nn.SiLU()
        )
        # Value, tower swing, own elixir cost, opponent cost, counterattack exposure, seven response roles.
        self.effects = nn.Sequential(nn.Linear(112, 96), nn.SiLU(), nn.Linear(96, 12))
        self.adjust33 = nn.Sequential(
            nn.Linear(112 + 12, 128), nn.SiLU(), zero(nn.Linear(128, 1 + 40 + self.base.cfg.spatial_out_ch))
        )
        self.quality = nn.Sequential(nn.Linear(144, 96), nn.SiLU(), zero(nn.Linear(96, 1)))
        self.future = nn.Sequential(nn.Linear(144, 64), nn.SiLU(), nn.Linear(64, 3))
        self.adv_gain = nn.Parameter(torch.zeros(()))
        roles = torch.tensor(
            [[float(c in group) for group in GROUPS] for c in self.vocab] + [[0.0] * 7], dtype=torch.float32
        )
        self.register_buffer("roles33", roles)

    def forward(self, s):
        core, _, hand, mask, _, hist = s
        with torch.no_grad():
            ref = super().forward(s)
            old = ref[4].log_softmax(1)
            p = old[:, self.pool].exp()
            keys = self.vectors().float()
            seen = hist[:, :, 5].long()
            visible = seen >= 0
            idx = self.inverse_id[torch.where(visible, seen, len(self.vocab))]
            public = core.new_zeros((len(core), len(self.pool) + 1)).scatter(1, idx, 1.0)[:, :-1].float()
            hidden = public < 0.5
            mask_new = hidden & (visible.sum(1, keepdim=True) < 8)
            known = public @ keys / (1.0 + public.sum(1, keepdim=True)).sqrt()
            latent = ref[12].masked_fill(~hidden, -1.0e6).softmax(1) @ keys
            latent = latent * mask_new.any(1, keepdim=True).float()
            pre = torch.cat(
                (
                    core,
                    ref[3],
                    known,
                    latent,
                    hist[:, :, 6].float(),
                    torch.cat(
                        (
                            visible.float().mean(1, keepdim=True),
                            p.max(1, keepdim=True).values,
                            (p * hidden).sum(1, keepdim=True),
                            ref[5].sigmoid()[:, None],
                        ),
                        1,
                    ),
                ),
                1,
            )
        ctx = self.plan_input(pre)
        prior_delta = self.unrevealed(ctx).float()
        member = ref[12] + self.missing(ctx).float()
        delta = (1.9 * torch.tanh(prior_delta) + 0.65 * (F.logsigmoid(member) - F.logsigmoid(ref[12]))).clamp(
            -3, 3
        )
        # No privileged hands, deck names or future cards enter the policy.
        raw = old[:, self.pool] + mask_new * delta
        pred = old.scatter(1, self.pool[None].expand(len(core), -1), raw).log_softmax(1)
        novel = raw.masked_fill(~hidden, -1.0e6).log_softmax(1)
        plan = self.options(ctx).float()
        mix = (self.expert(ctx).reshape(len(core), 6, 48) * plan.softmax(1)[:, :, None]).sum(1)
        forecast = pred[:, self.pool].exp().detach() @ keys
        strategy = self.objectives(torch.cat((ctx, mix, forecast), 1))
        hands = torch.cat((self.rest.expand(len(core), 1, -1), torch.cat((ref[2], hand[:, :4]), 2)), 1)
        tokens = self.slot_context(
            torch.cat((strategy[:, None].expand(-1, 5, -1), hands, ref[0].softmax(1)[:, :, None]), 2)
        )
        impacts = self.effects(tokens).float()
        features = torch.cat((impacts[:, :, :5].tanh(), impacts[:, :, 5:].sigmoid()), 2)
        shift = self.adjust33(torch.cat((tokens, features), 2)).float()
        lift = 2.15 * torch.tanh(shift[:, :, 0]) + 0.8 * torch.tanh(self.adv_gain) * impacts[:, :, 0].tanh()
        logits = (ref[0] + lift).masked_fill(~mask, -1.0e9)
        value = ref[1] + self.quality(strategy).squeeze(1).float()
        return (
            logits,
            value,
            ref[2],
            ref[3],
            pred,
            ref[5],
            ref[6],
            ref[0],
            ref[4],
            ref[9],
            shift[:, 1:, 1:],
            impacts,
            plan,
            novel,
            member,
            self.future(strategy).float(),
        )

    def tiles(self, s, o, i, j):
        prior = super().tiles(s, o, i, j)
        corr = o[10][i, j]
        coarse = F.interpolate(
            corr[:, :40].reshape(-1, 1, 8, 5), size=(32, 18), mode="bilinear", align_corners=False
        )
        sk = self.base.spatial_key(s[1][i]).float()
        local = (sk * corr[:, 40:, None, None]).sum(1) / math.sqrt(sk.size(1))
        return (prior + 2.25 * torch.tanh(coarse.flatten(1) + local.flatten(1))).masked_fill(
            ~s[4][i, j], -1.0e9
        )

    @torch.no_grad()
    def predict(
        self,
        arena: Any,
        extractor: CRForgeExtractor,
        seats: np.ndarray,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return greedy action IDs, next-card log probabilities and next GRU state.

        Use one seat index per battle. Keep each row on the same seat until that
        battle finishes, then reset its hidden state before the next game.
        """
        if self.vocab != list(arena.vocabulary):
            raise ValueError("CRForge vocabulary differs from the v3.3 checkpoint")
        seats = np.asarray(seats)
        if seats.shape != (arena.count,) or not np.isin(seats, (0, 1)).all():
            raise ValueError("Supply one seat (0 or 1) per battle")
        rows = np.arange(arena.count)
        obs = arena.observations[rows, seats]
        features = extractor.extract(
            obs, arena.masks[rows, seats], compute_priv=False, compute_potentials=False
        )
        device = self.pool.device
        x = tuple(torch.as_tensor(features[key], device=device) for key in KEYS)
        columns = arena.schema.header
        history = np.stack([obs[:, columns[key]] for key in HISTORY], axis=-1)
        # Keep distinct revealed cards even after they leave the eight-play history.
        seen = obs[:, columns["enemy_seen"]]
        aux = np.stack((seen, features["globals"][:, :8]), axis=-1)
        events = np.concatenate((history, aux), axis=-1).astype(np.float32)
        state, next_hidden = self.state(x, hidden, torch.as_tensor(events, device=device))
        output = self(state)
        actions, _ = self.act(state, output)
        return actions, output[4], next_hidden


def load_v33(path: str | Path, device: str | torch.device = "cpu") -> tuple[V33, StatCatalog, dict[str, Any]]:
    """Load the self-contained simulator checkpoint, stat catalog and run metadata."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    metadata = checkpoint.get("metadata", {})
    if metadata.get("version") != "3.3":
        raise ValueError("Expected a RoyaleNet v3.3 checkpoint")
    weights = checkpoint["state"]
    base = RoyaleNet(RoyaleNetConfig(**checkpoint["model_config"]))
    tables = (weights["facts"], weights["pool"], weights["compat"])
    net = V33(base, checkpoint["vocabulary"], tables)
    net.load_state_dict(weights, strict=True)
    catalog = StatCatalog.from_dict(checkpoint["stat_catalog"])
    return net.to(device).eval(), catalog, metadata
