"""RoyaleNet: Troop-aware Spatial U-Net + Entity-Hand Attention + GRU Hierarchical Actor-Critic.

Designed for:
1. True troop & spatial awareness (multi-scale 32x18 U-Net + entity self-attention +
   hand-to-entity cross-attention + 24-dim physical combat stat conditioning).
2. Unbiased Wait-vs-Play & Card-vs-Tile exploration via hierarchical factored policy:
   Level 1: 5-way [WAIT, Slot 0..3]
   Level 2: Card-conditioned 32x18 spatial tile distribution (only when playing a card)
3. Asymmetric CTDE Critic (Actor is 100% FAIR; Critic gets optional privileged enemy
   elixir/hand branch during training for low-variance GAE).
4. Blazing-fast CPU training & <2ms single-thread inference for NullsAI live deployment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Categorical

from .obs_extractor import C_BOARD, COLS, F_ENT, F_GLOBAL, F_HAND, F_PRIV, ROWS, TILES


def ortho_init(module: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    return module


class ResBlock2d(nn.Module):
    """Lightweight pre-normalized residual conv block for 32x18 arena grids."""

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = ortho_init(nn.Conv2d(channels, channels, 3, padding=1))
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = ortho_init(nn.Conv2d(channels, channels, 3, padding=1), gain=0.5)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class SpatialUNet(nn.Module):
    """Multi-scale 32x18 -> 16x9 -> 8x5 -> 16x9 -> 32x18 spatial encoder-decoder."""

    def __init__(self, in_ch: int = C_BOARD, c1: int = 24, c2: int = 36, c3: int = 48, out_ch: int = 32) -> None:
        super().__init__()
        self.stem = ortho_init(nn.Conv2d(in_ch, c1, 3, padding=1))
        self.enc1 = ResBlock2d(c1, groups=4)
        self.down1 = ortho_init(nn.Conv2d(c1, c2, 3, stride=2, padding=1))
        self.enc2 = ResBlock2d(c2, groups=4)
        self.down2 = ortho_init(nn.Conv2d(c2, c3, 3, stride=2, padding=1))
        self.enc3 = ResBlock2d(c3, groups=8)

        self.up2 = ortho_init(nn.Conv2d(c3 + c2, c2, 3, padding=1))
        self.up1 = ortho_init(nn.Conv2d(c2 + c1, out_ch, 3, padding=1))
        self.out_norm = nn.GroupNorm(4, out_ch)
        self.pool_proj = ortho_init(nn.Linear(c3 * 2, 96))

    def forward(self, board: Tensor) -> tuple[Tensor, Tensor]:
        e1 = self.enc1(F.silu(self.stem(board)))            # (B, c1, 32, 18)
        e2 = self.enc2(F.silu(self.down1(e1)))              # (B, c2, 16, 9)
        e3 = self.enc3(F.silu(self.down2(e2)))              # (B, c3, 8, 5)

        pool = torch.cat((e3.mean(dim=(2, 3)), e3.amax(dim=(2, 3))), dim=-1)
        spatial_summary = F.silu(self.pool_proj(pool))      # (B, 96)

        u2 = F.interpolate(e3, size=(16, 9), mode="bilinear", align_corners=False)
        d2 = F.silu(self.up2(torch.cat((u2, e2), dim=1)))   # (B, c2, 16, 9)
        u1 = F.interpolate(d2, size=(ROWS, COLS), mode="bilinear", align_corners=False)
        d1 = F.silu(self.out_norm(self.up1(torch.cat((u1, e1), dim=1))))  # (B, out_ch, 32, 18)
        return d1, spatial_summary


class AttentionBlock(nn.Module):
    """Pre-LN Multi-Head Attention + FFN (supports self- or cross-attention)."""

    def __init__(self, d_model: int, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = ortho_init(nn.Linear(d_model, d_model))
        self.k_proj = ortho_init(nn.Linear(d_model, d_model))
        self.v_proj = ortho_init(nn.Linear(d_model, d_model))
        self.o_proj = ortho_init(nn.Linear(d_model, d_model), gain=0.5)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            ortho_init(nn.Linear(d_model, d_model * 2)),
            nn.SiLU(),
            ortho_init(nn.Linear(d_model * 2, d_model), gain=0.5),
        )

    def forward(self, q_in: Tensor, kv_in: Tensor, kv_valid_mask: Tensor | None = None) -> Tensor:
        B, Lq, D = q_in.shape
        Lk = kv_in.shape[1]
        q = self.q_proj(self.norm_q(q_in)).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        kv_norm = self.norm_kv(kv_in)
        k = self.k_proj(kv_norm).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_norm).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if kv_valid_mask is not None:
            # kv_valid_mask: (B, Lk) bool, True = valid. Keep slot 0 safe if all masked.
            has_any = kv_valid_mask.any(dim=-1, keepdim=True)  # (B, 1)
            safe_mask = kv_valid_mask.clone()
            safe_mask[:, 0] = safe_mask[:, 0] | (~has_any.squeeze(-1))
            scores = scores.masked_fill(~safe_mask[:, None, None, :], -1e9)
            attn = scores.softmax(dim=-1)
            attn = attn * has_any[:, None, None, :].to(attn.dtype)
        else:
            attn = scores.softmax(dim=-1)

        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, Lq, D)
        x = q_in + self.o_proj(out)
        x = x + self.ff(self.norm_ff(x))
        return x


@dataclass
class RoyaleNetConfig:
    num_canonical_ids: int = 800
    id_emb_dim: int = 16
    id_dropout: float = 0.15
    d_model: int = 96
    n_heads: int = 4
    d_core: int = 192
    spatial_out_ch: int = 32
    c1: int = 24
    c2: int = 36
    c3: int = 48
    init_wait_bias: float = 1.4


class RoyaleNet(nn.Module):
    """Troop-aware, spatially equivariant, recurrent hierarchical Actor-Critic."""

    def __init__(self, cfg: RoyaleNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        H = cfg.d_core

        self.id_emb = nn.Embedding(cfg.num_canonical_ids, cfg.id_emb_dim, padding_idx=0)
        nn.init.normal_(self.id_emb.weight, mean=0.0, std=0.1)
        with torch.no_grad():
            self.id_emb.weight[0].zero_()

        self.spatial = SpatialUNet(C_BOARD, cfg.c1, cfg.c2, cfg.c3, cfg.spatial_out_ch)

        self.ent_proj = nn.Sequential(
            ortho_init(nn.Linear(F_ENT + cfg.id_emb_dim, D)),
            nn.LayerNorm(D),
            nn.SiLU(),
        )
        self.hand_proj = nn.Sequential(
            ortho_init(nn.Linear(F_HAND + cfg.id_emb_dim, D)),
            nn.LayerNorm(D),
            nn.SiLU(),
        )
        self.ent_self_attn = AttentionBlock(D, cfg.n_heads)
        self.hand_ent_attn = AttentionBlock(D, cfg.n_heads)
        self.ent_pool_proj = ortho_init(nn.Linear(D * 2, D))

        self.global_enc = nn.Sequential(
            ortho_init(nn.Linear(F_GLOBAL, D)),
            nn.LayerNorm(D),
            nn.SiLU(),
            ortho_init(nn.Linear(D, D)),
            nn.SiLU(),
        )

        # Fuse: spatial(96) + entity(D) + global(D) + hand_mean(D)
        self.fuse = nn.Sequential(
            ortho_init(nn.Linear(96 + D * 3, H)),
            nn.LayerNorm(H),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(H, H)
        for name, param in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

        # ---- Hierarchical Policy Head ----
        # Level 1: 5-way [WAIT, Slot 0..3]
        self.wait_head = ortho_init(nn.Linear(H, 1), gain=0.01)
        with torch.no_grad():
            self.wait_head.bias.fill_(cfg.init_wait_bias)

        self.slot_ctx = nn.Sequential(
            ortho_init(nn.Linear(H + D, D)),
            nn.SiLU(),
        )
        self.slot_logit_head = ortho_init(nn.Linear(D, 1), gain=0.01)

        # Level 2: Card-Conditioned Spatial 32x18 Tile Head
        self.spatial_key = ortho_init(nn.Conv2d(cfg.spatial_out_ch, cfg.spatial_out_ch, 1))
        self.spatial_query = ortho_init(nn.Linear(D, cfg.spatial_out_ch), gain=0.1)
        # Card-specific spatial bias on coarse 8x5 -> upsampled 32x18 (lets Hog/Cannon/etc. have learned spatial priors)
        self.coarse_spatial = ortho_init(nn.Linear(D, 8 * 5), gain=0.01)
        # Local spatial refinement conditioned on card query dot-product
        self.tile_refine = nn.Sequential(
            ortho_init(nn.Conv2d(cfg.spatial_out_ch + 2, 16, 3, padding=1)),
            nn.SiLU(),
            ortho_init(nn.Conv2d(16, 1, 1), gain=0.05),
        )

        # ---- Asymmetric CTDE Value Head ----
        self.v_fair = nn.Sequential(
            ortho_init(nn.Linear(H, 128)),
            nn.SiLU(),
            ortho_init(nn.Linear(128, 1), gain=1.0),
        )
        self.priv_enc = nn.Sequential(
            ortho_init(nn.Linear(F_PRIV, 64)),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.v_priv_res = nn.Sequential(
            ortho_init(nn.Linear(H + 64, 96)),
            nn.SiLU(),
            ortho_init(nn.Linear(96, 1), gain=0.5),
        )

    def initial_state(self, batch_size: int, device: torch.device | str = "cpu") -> Tensor:
        return torch.zeros((batch_size, self.cfg.d_core), dtype=torch.float32, device=device)

    def _embed_ids(self, ids: Tensor) -> Tensor:
        emb = self.id_emb(ids.clamp(0, self.cfg.num_canonical_ids - 1))
        if self.training and self.cfg.id_dropout > 0.0:
            keep = (torch.rand(ids.shape, device=ids.device) >= self.cfg.id_dropout).to(emb.dtype)
            emb = emb * keep.unsqueeze(-1)
        return emb

    def encode(
        self,
        board: Tensor,
        entities: Tensor,
        entity_ids: Tensor,
        entity_mask: Tensor,
        hand_feats: Tensor,
        hand_ids: Tensor,
        globals_: Tensor,
        h_prev: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Run shared FAIR encoder + GRUCell; returns (core, next_h, spatial_feat, hand_emb)."""
        spatial_feat, spatial_summary = self.spatial(board)

        ent_in = torch.cat((entities, self._embed_ids(entity_ids)), dim=-1)
        ent_h = self.ent_proj(ent_in)
        ent_h = self.ent_self_attn(ent_h, ent_h, entity_mask)

        hand_in = torch.cat((hand_feats, self._embed_ids(hand_ids)), dim=-1)
        hand_h = self.hand_proj(hand_in)
        hand_h = self.hand_ent_attn(hand_h, ent_h, entity_mask)

        # Masked entity mean & max pooling
        m = entity_mask.unsqueeze(-1).to(ent_h.dtype)
        denom = m.sum(dim=1).clamp_min(1.0)
        ent_mean = (ent_h * m).sum(dim=1) / denom
        ent_max = ent_h.masked_fill(~entity_mask.unsqueeze(-1), -1e4).amax(dim=1)
        ent_max = ent_max * entity_mask.any(dim=1, keepdim=True).to(ent_h.dtype)
        ent_summary = F.silu(self.ent_pool_proj(torch.cat((ent_mean, ent_max), dim=-1)))

        glob_summary = self.global_enc(globals_)
        hand_summary = hand_h.mean(dim=1)

        fused = self.fuse(torch.cat((spatial_summary, ent_summary, glob_summary, hand_summary), dim=-1))
        with torch.amp.autocast("cpu", enabled=False):
            fused_f = fused.float()
            next_h = self.gru(fused_f, h_prev.float())
            core = fused_f + next_h
        return core, next_h, spatial_feat, hand_h

    def _tile_logits_for_slot(
        self,
        spatial_feat: Tensor,
        spatial_k: Tensor,
        slot_c: Tensor,
    ) -> Tensor:
        """Compute (B, 576) spatial tile logits for a chosen slot's context vector slot_c (B, D)."""
        B = spatial_feat.shape[0]
        q = self.spatial_query(slot_c)                                    # (B, C)
        dot = torch.einsum("bchw,bc->bhw", spatial_k, q) * (spatial_k.shape[1] ** -0.5)
        coarse = self.coarse_spatial(slot_c).view(B, 1, 8, 5)
        coarse_up = F.interpolate(coarse, size=(ROWS, COLS), mode="bilinear", align_corners=False)
        refine_in = torch.cat((spatial_feat, dot.unsqueeze(1), coarse_up), dim=1)
        logits = dot + coarse_up.squeeze(1) + self.tile_refine(refine_in).squeeze(1)
        return logits.reshape(B, TILES)

    def _card_logits(self, core: Tensor, hand_h: Tensor, slot_mask: Tensor) -> tuple[Tensor, Tensor]:
        B = core.shape[0]
        wait_logit = self.wait_head(core)                                 # (B, 1)
        core_exp = core.unsqueeze(1).expand(B, 4, -1)
        s_ctx = self.slot_ctx(torch.cat((core_exp, hand_h[:, :4, :]), dim=-1))  # (B, 4, D)
        s_logits = self.slot_logit_head(s_ctx).squeeze(-1)                # (B, 4)
        card_logits = torch.cat((wait_logit, s_logits), dim=-1).float()   # (B, 5)
        card_logits = card_logits.masked_fill(~slot_mask, -1e9)
        return card_logits, s_ctx

    def value(self, core: Tensor, critic_priv: Tensor | None = None) -> tuple[Tensor, Tensor]:
        v_fair = self.v_fair(core).squeeze(-1).float()
        if critic_priv is None:
            return v_fair, v_fair
        priv_h = self.priv_enc(critic_priv)
        v_res = self.v_priv_res(torch.cat((core.detach(), priv_h), dim=-1)).squeeze(-1).float()
        return v_fair + v_res, v_fair

    def _card_dist(self, card_logits: Tensor, slot_mask: Tensor, card_eps: float = 0.0, temperature: float = 1.0) -> Categorical:
        probs = F.softmax(card_logits / temperature, dim=-1)
        if card_eps > 0.0:
            uniform = slot_mask.float()
            uniform = uniform / uniform.sum(dim=-1, keepdim=True).clamp_min(1.0)
            probs = (1.0 - card_eps) * probs + card_eps * uniform
            probs = probs.clamp_min(1e-8)
        return Categorical(probs=probs)

    def act(
        self,
        board: Tensor,
        entities: Tensor,
        entity_ids: Tensor,
        entity_mask: Tensor,
        hand_feats: Tensor,
        hand_ids: Tensor,
        globals_: Tensor,
        slot_mask: Tensor,
        tile_masks: Tensor,
        h_prev: Tensor,
        critic_priv: Tensor | None = None,
        *,
        deterministic: bool = False,
        temperature: float = 1.0,
        card_eps: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Sample (or argmax) hierarchical action.

        Returns:
            env_action: (B,) int64 CRForge action id (0 = WAIT, 1 + slot*576 + tile)
            card_choice: (B,) int64 in 0..4 (0 = WAIT, 1..4 = slot+1)
            tile_choice: (B,) int64 in 0..575 (0 when WAIT)
            log_prob: (B,) float32 joint log-prob
            value: (B,) float32 critic value (v_total if critic_priv given, else v_fair)
            next_h: (B, H) next GRU hidden state
        """
        core, next_h, spatial_feat, hand_h = self.encode(
            board, entities, entity_ids, entity_mask, hand_feats, hand_ids, globals_, h_prev
        )
        card_logits, s_ctx = self._card_logits(core, hand_h, slot_mask)
        B = core.shape[0]
        device = core.device

        if deterministic:
            card_choice = card_logits.argmax(dim=-1)
            card_logp = F.log_softmax(card_logits, dim=-1).gather(-1, card_choice.unsqueeze(-1)).squeeze(-1)
        else:
            c_dist = self._card_dist(card_logits, slot_mask, card_eps=card_eps, temperature=temperature)
            card_choice = c_dist.sample()
            card_logp = c_dist.log_prob(card_choice)

        is_play = card_choice > 0
        tile_choice = torch.zeros(B, dtype=torch.long, device=device)
        tile_logp = torch.zeros(B, dtype=torch.float32, device=device)

        if is_play.any():
            play_idx = is_play.nonzero(as_tuple=False).squeeze(-1)
            chosen_slot = card_choice[play_idx] - 1                       # (Bp,) in 0..3
            sf_p = spatial_feat[play_idx]
            sk_p = self.spatial_key(sf_p)
            sc_p = s_ctx[play_idx, chosen_slot]                           # (Bp, D)
            t_logits = self._tile_logits_for_slot(sf_p, sk_p, sc_p).float()       # (Bp, 576)
            t_mask = tile_masks[play_idx, chosen_slot]                    # (Bp, 576)
            t_logits = t_logits.masked_fill(~t_mask, -1e9)
            if deterministic:
                t_act = t_logits.argmax(dim=-1)
                t_lp = F.log_softmax(t_logits, dim=-1).gather(-1, t_act.unsqueeze(-1)).squeeze(-1)
            else:
                t_dist = Categorical(logits=t_logits / temperature)
                t_act = t_dist.sample()
                t_lp = t_dist.log_prob(t_act)
            tile_choice[play_idx] = t_act
            tile_logp[play_idx] = t_lp

        env_action = torch.where(
            is_play,
            1 + (card_choice - 1) * TILES + tile_choice,
            torch.zeros_like(card_choice),
        )
        total_logp = card_logp + tile_logp
        v_total, _ = self.value(core, critic_priv)
        return env_action, card_choice, tile_choice, total_logp, v_total, next_h

    def evaluate_sequence(
        self,
        board: Tensor,         # (T, B, C, 32, 18)
        entities: Tensor,      # (T, B, N_ent, F_ent)
        entity_ids: Tensor,    # (T, B, N_ent)
        entity_mask: Tensor,   # (T, B, N_ent)
        hand_feats: Tensor,    # (T, B, 5, F_hand)
        hand_ids: Tensor,      # (T, B, 5)
        globals_: Tensor,      # (T, B, F_global)
        slot_mask: Tensor,     # (T, B, 5)
        tile_masks: Tensor,    # (T, B, 4, 576)
        dones: Tensor,         # (T, B) float/bool: True if episode ended BEFORE this step (reset GRU)
        h_init: Tensor,        # (B, H)
        card_actions: Tensor,  # (T, B) int64
        tile_actions: Tensor,  # (T, B) int64
        critic_priv: Tensor | None = None,  # (T, B, F_PRIV)
        card_eps: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Vectorized sequence evaluation for recurrent PPO updates.

        All spatial CNN & entity attention layers run in one big flattened (T*B) batch
        for maximum AVX-512/oneDNN utilization, then GRU steps cleanly over T.
        Returns: (total_logp, card_entropy, tile_entropy, v_total, v_fair) each (T, B).
        """
        T, B = board.shape[0], board.shape[1]
        TB = T * B

        b_flat = board.reshape(TB, C_BOARD, ROWS, COLS)
        e_flat = entities.reshape(TB, -1, F_ENT)
        eid_flat = entity_ids.reshape(TB, -1)
        em_flat = entity_mask.reshape(TB, -1)
        hf_flat = hand_feats.reshape(TB, 5, F_HAND)
        hid_flat = hand_ids.reshape(TB, 5)
        g_flat = globals_.reshape(TB, F_GLOBAL)

        spatial_feat, spatial_summary = self.spatial(b_flat)
        ent_in = torch.cat((e_flat, self._embed_ids(eid_flat)), dim=-1)
        ent_h = self.ent_proj(ent_in)
        ent_h = self.ent_self_attn(ent_h, ent_h, em_flat)

        hand_in = torch.cat((hf_flat, self._embed_ids(hid_flat)), dim=-1)
        hand_h = self.hand_proj(hand_in)
        hand_h = self.hand_ent_attn(hand_h, ent_h, em_flat)

        m = em_flat.unsqueeze(-1).to(ent_h.dtype)
        ent_mean = (ent_h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        ent_max = ent_h.masked_fill(~em_flat.unsqueeze(-1), -1e4).amax(dim=1)
        ent_max = ent_max * em_flat.any(dim=1, keepdim=True).to(ent_h.dtype)
        ent_summary = F.silu(self.ent_pool_proj(torch.cat((ent_mean, ent_max), dim=-1)))

        glob_summary = self.global_enc(g_flat)
        hand_summary = hand_h.mean(dim=1)
        fused = self.fuse(torch.cat((spatial_summary, ent_summary, glob_summary, hand_summary), dim=-1))
        # Recurrent scan across T with episode resets (keep GRU in fp32 for numeric stability)
        h = h_init.float()
        fused_seq = fused.float().view(T, B, -1)
        cores = []
        reset_mask = (1.0 - dones.float()).unsqueeze(-1)  # (T, B, 1)
        with torch.amp.autocast("cpu", enabled=False):
            for t in range(T):
                h = h * reset_mask[t]
                h = self.gru(fused_seq[t], h)
                cores.append(fused_seq[t] + h)
        core_flat = torch.stack(cores, dim=0).reshape(TB, -1)

        sm_flat = slot_mask.reshape(TB, 5)
        card_logits, s_ctx = self._card_logits(core_flat, hand_h, sm_flat)
        c_dist = self._card_dist(card_logits, sm_flat, card_eps=card_eps)
        ca_flat = card_actions.reshape(TB)
        ta_flat = tile_actions.reshape(TB)
        card_logp = c_dist.log_prob(ca_flat)
        card_ent = c_dist.entropy()

        # Spatial tile log_prob & entropy ONLY on steps where a card was played!
        is_play = ca_flat > 0
        tile_logp = torch.zeros(TB, dtype=torch.float32, device=board.device)
        tile_ent = torch.zeros(TB, dtype=torch.float32, device=board.device)
        if is_play.any():
            play_idx = is_play.nonzero(as_tuple=False).squeeze(-1)
            chosen_slot = ca_flat[play_idx] - 1
            sf_p = spatial_feat[play_idx]
            sk_p = self.spatial_key(sf_p)
            sc_p = s_ctx[play_idx, chosen_slot]
            t_logits = self._tile_logits_for_slot(sf_p, sk_p, sc_p).float()
            t_mask = tile_masks.reshape(TB, 4, TILES)[play_idx, chosen_slot]
            t_logits = t_logits.masked_fill(~t_mask, -1e9)
            t_dist = Categorical(logits=t_logits)
            tile_logp[play_idx] = t_dist.log_prob(ta_flat[play_idx])
            tile_ent[play_idx] = t_dist.entropy()

        total_logp = (card_logp + tile_logp).view(T, B)
        priv_flat = critic_priv.reshape(TB, F_PRIV) if critic_priv is not None else None
        v_total, v_fair = self.value(core_flat, priv_flat)
        return (
            total_logp,
            card_ent.view(T, B),
            tile_ent.view(T, B),
            v_total.view(T, B),
            v_fair.view(T, B),
        )


def mirror_tensors_inplace(
    board: Tensor,       # (..., 28, 32, 18)
    entities: Tensor,    # (..., 32, 40)
    entity_mask: Tensor, # (..., 32) bool
    globals_: Tensor,    # (..., 64)
    tile_masks: Tensor,  # (..., 4, 576)
    tile_actions: Tensor | None = None,  # (...) int64
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
    """Exact left-right horizontal mirror transformation of Clash Royale states & actions."""
    b_m = board.flip(-1).clone()

    e_m = entities.clone()
    e_m[..., 1] = torch.where(entity_mask, 1.0 - entities[..., 1], entities[..., 1])
    e_m[..., 4] = -entities[..., 4]                # vx -> -vx
    # Swap dist_own_left (9) <-> dist_own_right (10), dist_enemy_left (11) <-> dist_enemy_right (12)
    e_m[..., 9] = entities[..., 10]
    e_m[..., 10] = entities[..., 9]
    e_m[..., 11] = entities[..., 12]
    e_m[..., 12] = entities[..., 11]

    g_m = globals_.clone()
    # Swap own_left (17..19) <-> own_right (20..22)
    g_m[..., 17:20] = globals_[..., 20:23]
    g_m[..., 20:23] = globals_[..., 17:20]
    # Swap enemy_left (26..28) <-> enemy_right (29..31)
    g_m[..., 26:29] = globals_[..., 29:32]
    g_m[..., 29:32] = globals_[..., 26:29]
    # Swap lethal spell enemy_left (32) <-> enemy_right (33)
    g_m[..., 32] = globals_[..., 33]
    g_m[..., 33] = globals_[..., 32]
    # Swap lane pressure left (36, 38) <-> right (37, 39)
    g_m[..., 36] = globals_[..., 37]
    g_m[..., 37] = globals_[..., 36]
    g_m[..., 38] = globals_[..., 39]
    g_m[..., 39] = globals_[..., 38]

    tm_shape = tile_masks.shape
    tm_m = tile_masks.view(*tm_shape[:-1], ROWS, COLS).flip(-1).reshape(tm_shape).contiguous()

    ta_m = None
    if tile_actions is not None:
        r = tile_actions // COLS
        c = tile_actions % COLS
        ta_m = r * COLS + (COLS - 1 - c)
    return b_m, e_m, g_m, tm_m, ta_m
