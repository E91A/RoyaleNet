"""Targeted 3-minute Hog Rider + Fireball + Lethal Spell unlock refresh on CRForge.

Preserves all learned spatial defense & positioning from a base checkpoint (via KL
anchoring on non-Hog/Fireball steps) while demonstrating clean Hog Rider pushes,
high-value Fireball casts (clusters, ranged support, buildings, spawners, lethal towers),
and lethal Log finishes so PPO explores all 8 Hog 2.6 cards cleanly without starvation.
"""

from __future__ import annotations

import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from crforge_env import LadderConfig, ScriptedBot, VectorBattle

from .decks import ALL_TRAIN_DECKS, BENCHMARK_16_DECKS, HOG_26, HOLDOUT_8_DECKS, sample_random_deck
from .eval_suite import evaluate_suite, load_checkpoint
from .model import mirror_tensors_inplace
from .obs_extractor import C_BOARD, COLS, CRForgeExtractor, F_ENT, F_GLOBAL, F_HAND, F_PRIV, N_ENT, ROWS, TILES
from .opponents import STYLE_NAMES, STYLE_WEIGHTS, build_styled_bots
from .train import save_checkpoint
from .warmstart import make_gaussian_tile_targets


# High-value Fireball targets (4+ elixir ranged/buildings/spawners/swarms)
FIREBALL_PRIORITY_UNITS = frozenset({
    "Musketeer", "Wizard", "Witch", "WitchMother", "ElectroWizard", "IceWizard",
    "EliteArcher", "DartBarrell", "MiniSparkys", "Hunter", "Barbarians", "AngryBarbarians",
    "RoyalHogs", "ThreeMusketeer", "ThreeMusketeers", "Xbow", "Mortar", "GoblinHut",
    "FirespiritHut", "Elixir Collector", "Tombstone", "GoblinCage", "Balloon",
    "MegaMinion", "SkeletonDragons", "MinionHorde", "Princess", "Firecracker",
    "BlowdartGoblin", "Archer", "ArcherQueen", "BabyDragon", "DarkWitch", "NightWitch",
})


class Hog26Teacher:
    """Clean CRForge teacher fixing ScriptedBot's IceGolem-over-Hog bug + Fireball value."""

    def __init__(self, arena: VectorBattle) -> None:
        self.arena = arena
        self.s = arena.schema
        self.base_bot = ScriptedBot(
            attack_elixir=75_000, support_elixir=35_000, defend_row=6,
            building_row=10, spell_targets=2, spell_worth=0.90,
        ).bind(arena)
        self.vocab = arena.vocabulary
        self.hog_id = arena.card_id("HogRider")
        self.fb_id = arena.card_id("Fireball")
        self.log_id = arena.card_id("Log")
        self.ig_id = arena.card_id("IceGolemite")
        self.priority_ids = frozenset(
            vid for vid, name in enumerate(self.vocab) if name in FIREBALL_PRIORITY_UNITS
        )

    def _open_near(self, mask: np.ndarray, slot: int, row: int, col: int) -> int | None:
        s = self.s
        first = 1 + slot * TILES
        act = first + row * COLS + col
        if mask[act]:
            return act
        open_tiles = np.flatnonzero(mask[first : first + TILES])
        if len(open_tiles) == 0:
            return None
        rs, cs = np.divmod(open_tiles, COLS)
        best = int(np.argmin((rs - row) ** 2 + (cs - col) ** 2))
        return int(first + open_tiles[best])

    def __call__(self, obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
        s = self.s
        if int(s.field(obs, "pending_count")) > 0:
            return 0
        hand = [int(v) for v in s.field(obs, "hand_card")]
        elix = (int(s.field(obs, "elixir")) - int(s.field(obs, "elixir_reserved"))) / 10_000.0
        el_hp = int(s.field(obs, "enemy_left_hp"))
        er_hp = int(s.field(obs, "enemy_right_hp"))

        # 1. Lethal Fireball (<=159 HP) or Lethal Log (<=35 HP)
        if self.fb_id in hand and elix >= 4.0:
            fb_slot = hand.index(self.fb_id)
            if 0 < el_hp <= 159:
                a = self._open_near(mask, fb_slot, 25, 3)
                if a is not None:
                    return a
            if 0 < er_hp <= 159:
                a = self._open_near(mask, fb_slot, 25, 14)
                if a is not None:
                    return a
        if self.log_id in hand and elix >= 2.0:
            lg_slot = hand.index(self.log_id)
            if 0 < el_hp <= 35:
                a = self._open_near(mask, lg_slot, 15, 3)
                if a is not None:
                    return a
            if 0 < er_hp <= 35:
                a = self._open_near(mask, lg_slot, 15, 14)
                if a is not None:
                    return a

        # Collect visible enemy troops/buildings
        e = s.entity
        hide = s.flags["hidden"] | s.flags["invisible"] | s.flags["underground"]
        enemies = []
        for er in s.entities(obs):
            if (int(er[e["kind"]]) == s.kinds["character"]
                    and int(er[e["side"]]) == 1
                    and (int(er[e["flags"]]) & s.flags["alive"])
                    and not (int(er[e["flags"]]) & hide)):
                enemies.append((int(er[e["row"]]), int(er[e["x"]]), int(er[e["y"]])))

        # 2. High-value Fireball on clusters (2+ units within 2.5 tiles, or priority target + tower/unit)
        if self.fb_id in hand and elix >= 4.0 and len(enemies) >= 1:
            fb_slot = hand.index(self.fb_id)
            best_score = 0.0
            best_rc = None
            for rid, x, y in enemies:
                score = 0.0
                for rid2, x2, y2 in enemies:
                    if (x - x2) ** 2 + (y - y2) ** 2 <= 2500 ** 2:
                        score += 1.25 if rid2 in self.priority_ids else 0.75
                # Bonus if clipping an alive enemy Princess Tower!
                if el_hp > 0 and (x - 3500) ** 2 + (y - 25500) ** 2 <= 2800 ** 2:
                    score += 1.0
                if er_hp > 0 and (x - 14500) ** 2 + (y - 25500) ** 2 <= 2800 ** 2:
                    score += 1.0
                if score > best_score:
                    best_score = score
                    best_rc = (max(0, min(ROWS - 1, y // 1000)), max(0, min(COLS - 1, x // 1000)))
            if best_score >= 2.0 and best_rc is not None:
                a = self._open_near(mask, fb_slot, best_rc[0], best_rc[1])
                if a is not None:
                    return a

        # 3. Hog Rider bridge attack (fixes ScriptedBot picking Ice Golem over Hog Rider!)
        enemy_deep = any(y < 14500 for _, _, y in enemies)
        if self.hog_id in hand and elix >= 7.0 and not enemy_deep:
            hog_slot = hand.index(self.hog_id)
            # Attack weaker enemy princess lane (or random tiebreak)
            if el_hp > 0 and er_hp > 0:
                left = (el_hp < er_hp) if el_hp != er_hp else bool(rng.random() < 0.5)
            elif el_hp > 0:
                left = True
            elif er_hp > 0:
                left = False
            else:
                left = bool(rng.random() < 0.5)
            col = 3 if left else 14
            a = self._open_near(mask, hog_slot, 14, col)
            if a is not None:
                return a

        # 4. Otherwise fall back to ScriptedBot defense/support
        return int(self.base_bot(obs, mask, rng))


def main() -> None:
    p = argparse.ArgumentParser(description="Unlock Hog Rider + Fireball + Lethal Spells with KL anchoring.")
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--install", default="crforge/env/build/install/env")
    p.add_argument("--tables", default="/home/bench/.crforge/tables/16.635.8")
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--chunks", type=int, default=20)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--kl-coef", type=float, default=0.35)
    p.add_argument("--eval-groups", type=int, default=4)
    p.add_argument("--seed", type=int, default=777)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model, catalog, base_ckpt = load_checkpoint(args.base)
    anchor = copy.deepcopy(model)
    anchor.eval()
    for param in anchor.parameters():
        param.requires_grad_(False)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    N, T, B = args.envs, args.steps, 16
    py_rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed + 1)
    deck_names = list(ALL_TRAIN_DECKS.keys())
    env_idx = np.arange(N)

    ch_b = torch.empty((T, N, C_BOARD, ROWS, COLS), dtype=torch.float32)
    ch_e = torch.empty((T, N, N_ENT, F_ENT), dtype=torch.float32)
    ch_eid = torch.empty((T, N, N_ENT), dtype=torch.long)
    ch_em = torch.empty((T, N, N_ENT), dtype=torch.bool)
    ch_hf = torch.empty((T, N, 5, F_HAND), dtype=torch.float32)
    ch_hid = torch.empty((T, N, 5), dtype=torch.long)
    ch_g = torch.empty((T, N, F_GLOBAL), dtype=torch.float32)
    ch_sm = torch.empty((T, N, 5), dtype=torch.bool)
    ch_tm = torch.empty((T, N, 4, TILES), dtype=torch.bool)
    ch_d = torch.empty((T, N), dtype=torch.bool)
    ch_ca = torch.empty((T, N), dtype=torch.long)
    ch_ta = torch.empty((T, N), dtype=torch.long)
    ch_is_target = torch.empty((T, N), dtype=torch.bool)  # True when teacher played HogRider or Fireball or lethal Log!

    t_start = time.perf_counter()
    seed_cnt = args.seed * 1000 + 1

    with VectorBattle(
        N, args.threads, install=args.install, tables=args.tables,
        config=LadderConfig(decision_ticks=10, level=11, tower_level=11, mask_version=2),
    ) as arena:
        arena.set_autoreset(False)
        ext = CRForgeExtractor(arena, catalog, decision_ticks=10)
        styled_bots = build_styled_bots(arena)
        teacher = Hog26Teacher(arena)
        s = arena.schema

        for chunk in range(1, args.chunks + 1):
            seeds, d0s, d1s = [], [], []
            seats = np.zeros(N, dtype=np.int32)
            opp_styles = []
            mirror = np.array([py_rng.random() < 0.5 for _ in range(N)], dtype=bool)
            for i in range(N):
                seed_cnt += 1
                seats[i] = py_rng.randint(0, 1)
                own_d = list(HOG_26)
                opp_d = sample_random_deck(py_rng) if py_rng.random() < 0.08 else list(ALL_TRAIN_DECKS[py_rng.choice(deck_names)])
                r = random.Random(seed_cnt)
                r.shuffle(own_d); r.shuffle(opp_d)
                seeds.append(seed_cnt)
                d0s.append(opp_d if seats[i] == 1 else own_d)
                d1s.append(own_d if seats[i] == 1 else opp_d)
                opp_styles.append(str(np_rng.choice(STYLE_NAMES, p=STYLE_WEIGHTS)))

            arena.reset(seeds, d0s, d1s)
            rng0 = [np.random.default_rng(sd + 11) for sd in seeds]
            rng1 = [np.random.default_rng(sd + 29) for sd in seeds]

            # Half the time roll out with anchor model so states match anchor's state distribution,
            # half the time roll out with teacher!
            warmup = py_rng.choice([0, 30, 90, 160, 240])
            for _ in range(warmup):
                arena.actions.fill(0)
                for i in range(N):
                    if arena.dones[i]:
                        seed_cnt += 1
                        arena.reset_env(i, seed_cnt)
                    si = int(seats[i])
                    arena.actions[i, si] = teacher(arena.observations[i, si], arena.masks[i, si], rng0[i])
                    arena.actions[i, 1 - si] = styled_bots[opp_styles[i]](arena.observations[i, 1 - si], arena.masks[i, 1 - si], rng1[i])
                arena.step()

            prev_done = np.ones(N, dtype=bool)
            h_anc = anchor.initial_state(N)
            for t in range(T):
                for i in range(N):
                    if arena.dones[i]:
                        seed_cnt += 1
                        arena.reset_env(i, seed_cnt)
                        prev_done[i] = True
                        h_anc[i].zero_()
                own_obs = arena.observations[env_idx, seats]
                own_msk = arena.masks[env_idx, seats]
                f = ext.extract(own_obs, own_msk, compute_priv=False, compute_potentials=False)

                arena.actions.fill(0)
                ca = np.zeros(N, dtype=np.int64)
                ta = np.zeros(N, dtype=np.int64)
                is_tgt = np.zeros(N, dtype=bool)
                for i in range(N):
                    si = int(seats[i])
                    obs_i = arena.observations[i, si]
                    act = int(teacher(obs_i, arena.masks[i, si], rng0[i]))
                    arena.actions[i, si] = act
                    if 1 <= act <= 4 * TILES:
                        idx = act - 1
                        slot = idx // TILES
                        ca[i] = slot + 1
                        ta[i] = idx % TILES
                        cid = int(s.field(obs_i, "hand_card")[slot])
                        if cid in (teacher.hog_id, teacher.fb_id, teacher.log_id):
                            is_tgt[i] = True
                    arena.actions[i, 1 - si] = styled_bots[opp_styles[i]](
                        arena.observations[i, 1 - si], arena.masks[i, 1 - si], rng1[i]
                    )

                bt = torch.from_numpy(f["board"]); et = torch.from_numpy(f["entities"])
                emt = torch.from_numpy(f["entity_mask"]); gt = torch.from_numpy(f["globals"])
                tmt = torch.from_numpy(f["tile_masks"]); tat = torch.from_numpy(ta)
                if mirror.any():
                    mi = torch.from_numpy(np.flatnonzero(mirror))
                    bm, emm, gm, tmm, tam = mirror_tensors_inplace(bt[mi], et[mi], emt[mi], gt[mi], tmt[mi], tat[mi])
                    bt[mi] = bm; et[mi] = emm; gt[mi] = gm; tmt[mi] = tmm; tat[mi] = tam

                ch_b[t].copy_(bt); ch_e[t].copy_(et); ch_eid[t].copy_(torch.from_numpy(f["entity_ids"]))
                ch_em[t].copy_(emt); ch_hf[t].copy_(torch.from_numpy(f["hand_feats"]))
                ch_hid[t].copy_(torch.from_numpy(f["hand_ids"])); ch_g[t].copy_(gt)
                ch_sm[t].copy_(torch.from_numpy(f["slot_mask"])); ch_tm[t].copy_(tmt)
                ch_d[t].copy_(torch.from_numpy(prev_done))
                ch_ca[t].copy_(torch.from_numpy(ca)); ch_ta[t].copy_(tat)
                ch_is_target[t].copy_(torch.from_numpy(is_tgt))

                arena.step()
                prev_done = np.asarray(arena.dones, dtype=bool).copy()

            # Train with targeted Fireball/Hog supervision + KL anchor to best.pt!
            model.train()
            losses_c, losses_t, losses_kl = [], [], []
            perm = torch.randperm(N)
            for st in range(0, N, B):
                idx = perm[st : st + B]
                b_n = len(idx)
                TB = T * b_n
                mb_b = ch_b[:, idx]; mb_e = ch_e[:, idx]; mb_eid = ch_eid[:, idx]; mb_em = ch_em[:, idx]
                mb_hf = ch_hf[:, idx]; mb_hid = ch_hid[:, idx]; mb_g = ch_g[:, idx]
                mb_sm = ch_sm[:, idx]; mb_tm = ch_tm[:, idx]; mb_d = ch_d[:, idx]
                mb_ca = ch_ca[:, idx]; mb_ta = ch_ta[:, idx]; mb_tgt = ch_is_target[:, idx]
                h0 = model.initial_state(b_n)

                # Anchor card logits (preserve learned defense/Cannon/Musketeer/IceGolem!)
                with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    sf_a, ss_a = anchor.spatial(mb_b.reshape(TB, C_BOARD, ROWS, COLS))
                    eh_a = anchor.ent_self_attn(
                        anchor.ent_proj(torch.cat((mb_e.reshape(TB, N_ENT, F_ENT), anchor._embed_ids(mb_eid.reshape(TB, N_ENT))), -1)),
                        anchor.ent_proj(torch.cat((mb_e.reshape(TB, N_ENT, F_ENT), anchor._embed_ids(mb_eid.reshape(TB, N_ENT))), -1)),
                        mb_em.reshape(TB, N_ENT),
                    )
                    hh_a = anchor.hand_ent_attn(
                        anchor.hand_proj(torch.cat((mb_hf.reshape(TB, 5, F_HAND), anchor._embed_ids(mb_hid.reshape(TB, 5))), -1)),
                        eh_a, mb_em.reshape(TB, N_ENT),
                    )
                    ma = mb_em.reshape(TB, N_ENT, 1).to(eh_a.dtype)
                    em_a = (eh_a * ma).sum(1) / ma.sum(1).clamp_min(1.0)
                    ex_a = eh_a.masked_fill(~mb_em.reshape(TB, N_ENT, 1), -1e4).amax(1) * mb_em.reshape(TB, N_ENT).any(1, keepdim=True).to(eh_a.dtype)
                    fu_a = anchor.fuse(torch.cat((ss_a, F.silu(anchor.ent_pool_proj(torch.cat((em_a, ex_a), -1))), anchor.global_enc(mb_g.reshape(TB, F_GLOBAL)), hh_a.mean(1)), -1))
                    with torch.amp.autocast("cpu", enabled=False):
                        ha = h0.float(); fa_s = fu_a.float().view(T, b_n, -1); rm = (1.0 - mb_d.float()).unsqueeze(-1)
                        ca_list = []
                        for t_i in range(T):
                            ha = anchor.gru(fa_s[t_i], ha * rm[t_i]); ca_list.append(fa_s[t_i] + ha)
                        core_a = torch.stack(ca_list, 0).reshape(TB, -1)
                    anc_card_logits, _ = anchor._card_logits(core_a, hh_a, mb_sm.reshape(TB, 5))
                    anc_p = F.softmax(anc_card_logits, dim=-1)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    sf, ss = model.spatial(mb_b.reshape(TB, C_BOARD, ROWS, COLS))
                    eh = model.ent_proj(torch.cat((mb_e.reshape(TB, N_ENT, F_ENT), model._embed_ids(mb_eid.reshape(TB, N_ENT))), -1))
                    eh = model.ent_self_attn(eh, eh, mb_em.reshape(TB, N_ENT))
                    hh = model.hand_proj(torch.cat((mb_hf.reshape(TB, 5, F_HAND), model._embed_ids(mb_hid.reshape(TB, 5))), -1))
                    hh = model.hand_ent_attn(hh, eh, mb_em.reshape(TB, N_ENT))
                    m = mb_em.reshape(TB, N_ENT, 1).to(eh.dtype)
                    em_v = (eh * m).sum(1) / m.sum(1).clamp_min(1.0)
                    ex_v = eh.masked_fill(~mb_em.reshape(TB, N_ENT, 1), -1e4).amax(1) * mb_em.reshape(TB, N_ENT).any(1, keepdim=True).to(eh.dtype)
                    fu = model.fuse(torch.cat((ss, F.silu(model.ent_pool_proj(torch.cat((em_v, ex_v), -1))), model.global_enc(mb_g.reshape(TB, F_GLOBAL)), hh.mean(1)), -1))
                    with torch.amp.autocast("cpu", enabled=False):
                        h = h0.float(); f_s = fu.float().view(T, b_n, -1); rm = (1.0 - mb_d.float()).unsqueeze(-1)
                        c_list = []
                        for t_i in range(T):
                            h = model.gru(f_s[t_i], h * rm[t_i]); c_list.append(f_s[t_i] + h)
                        core_f = torch.stack(c_list, 0).reshape(TB, -1)

                    sm_f = mb_sm.reshape(TB, 5); ca_f = mb_ca.reshape(TB); ta_f = mb_ta.reshape(TB)
                    tgt_f = mb_tgt.reshape(TB)
                    card_logits, s_ctx = model._card_logits(core_f, hh, sm_f)
                    lp_c = F.log_softmax(card_logits, dim=-1)

                    # Supervised loss specifically on HogRider/Fireball/Log plays + gentle wait balance
                    active = sm_f[:, 1:].any(dim=-1)
                    non_tgt = active & (~tgt_f)
                    kl_loss = (-(anc_p[non_tgt] * lp_c[non_tgt].clamp_min(-50)).sum(-1)).mean() if non_tgt.any() else card_logits.sum() * 0.0

                    if tgt_f.any():
                        sm_t = sm_f[tgt_f]
                        n_leg = sm_t.float().sum(-1, keepdim=True).clamp_min(1.0)
                        target_c = 0.92 * F.one_hot(ca_f[tgt_f], 5).float() + 0.08 * (sm_t.float() / n_leg)
                        c_loss = -(target_c * lp_c[tgt_f]).sum(-1).mean()

                        pidx = tgt_f.nonzero(as_tuple=False).squeeze(-1)
                        slot_p = ca_f[pidx] - 1
                        sf_p = sf[pidx]; sk_p = model.spatial_key(sf_p)
                        t_logits = model._tile_logits_for_slot(sf_p, sk_p, s_ctx[pidx, slot_p]).float()
                        t_mask = mb_tm.reshape(TB, 4, TILES)[pidx, slot_p]
                        t_logits = t_logits.masked_fill(~t_mask, -1e9)
                        target_t = make_gaussian_tile_targets(ta_f[pidx], t_mask, sigma=1.1)
                        t_loss = -(target_t * F.log_softmax(t_logits, dim=-1)).sum(-1).mean()
                    else:
                        c_loss = card_logits.sum() * 0.0
                        t_loss = card_logits.sum() * 0.0

                    loss = c_loss + t_loss + args.kl_coef * kl_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses_c.append(c_loss.item()); losses_t.append(t_loss.item()); losses_kl.append(kl_loss.item())

            if chunk % 5 == 0 or chunk == args.chunks:
                print(
                    f"unlock chunk={chunk:2d}/{args.chunks} ({time.perf_counter()-t_start:4.1f}s) | "
                    f"c_loss={np.mean(losses_c):.3f} t_loss={np.mean(losses_t):.3f} kl_anc={np.mean(losses_kl):.3f}",
                    flush=True,
                )

        res16 = evaluate_suite(
            model, arena, ext, BENCHMARK_16_DECKS,
            groups=args.eval_groups, start_seed=17_493_000,
            opponent_bot=styled_bots["standard"], use_bf16=True,
        )
        res8 = evaluate_suite(
            model, arena, ext, HOLDOUT_8_DECKS,
            groups=args.eval_groups, start_seed=18_493_000,
            opponent_bot=styled_bots["standard"], use_bf16=True,
        )
        print(
            f"\n>>> UNLOCK EVAL | BENCH16={res16['wins']}/{res16['games']} ({res16['win_rate']*100:.1f}%, draws={res16['draws']}) | "
            f"HOLDOUT8={res8['wins']}/{res8['games']} ({res8['win_rate']*100:.1f}%, draws={res8['draws']})",
            flush=True,
        )
        print("    Plays:", res16["card_plays"], flush=True)
        for d, r in res16["decks"].items():
            print(f"    {d:20s}: {r['wins']}/{r['games']} (weakP={r['weakest_princess']:.0f})", flush=True)

        meta = dict(base_ckpt.get("meta", {}))
        meta.update({
            "stage": "unlocked",
            "bench16_wr": res16["win_rate"],
            "holdout8_wr": res8["win_rate"],
            "best_bench16": 0.65 * res16["win_rate"] + 0.35 * res8["win_rate"],
        })
        save_checkpoint(args.out, model, optimizer, catalog, meta)
        print(f"Saved unlocked checkpoint -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
