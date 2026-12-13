"""Symmetric Lane-Equivariant + Fireball/Lethal Distillation from a strong base checkpoint.

Transfers u830's elite right-lane mastery symmetrically to BOTH left and right lanes
by distilling from `dominant_lane_flip(anchor)` on BOTH original and horizontally
mirrored trajectories simultaneously — while sharpening lead-compensated Fireball
targeting, exact lethal finishes, and gentle Fireball exploration unblock (`alpha=0.18`).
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
from crforge_env import LadderConfig, VectorBattle

from .calibrate_fireball import UniversalSpellOracle
from .decks import ALL_TRAIN_DECKS, BENCHMARK_16_DECKS, HOG_26, HOLDOUT_8_DECKS, sample_random_deck
from .eval_suite import evaluate_suite, load_checkpoint
from .model import mirror_tensors_inplace
from .obs_extractor import C_BOARD, COLS, CRForgeExtractor, F_ENT, F_GLOBAL, F_HAND, N_ENT, ROWS, TILES
from .opponents import STYLE_NAMES, STYLE_WEIGHTS, build_styled_bots
from .train import save_checkpoint
from .warmstart import make_gaussian_tile_targets


@torch.no_grad()
def _forward_anchor_seq(
    anchor,
    mb_b, mb_e, mb_eid, mb_em, mb_hf, mb_hid, mb_g, mb_sm, mb_tm, mb_d, h0,
):
    T, b_n = mb_b.shape[0], mb_b.shape[1]
    TB = T * b_n
    sm_f = mb_sm.reshape(TB, 5)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        sf, ss = anchor.spatial(mb_b.reshape(TB, C_BOARD, ROWS, COLS))
        eh = anchor.ent_proj(torch.cat((mb_e.reshape(TB, N_ENT, F_ENT), anchor._embed_ids(mb_eid.reshape(TB, N_ENT))), -1))
        eh = anchor.ent_self_attn(eh, eh, mb_em.reshape(TB, N_ENT))
        hh = anchor.hand_proj(torch.cat((mb_hf.reshape(TB, 5, F_HAND), anchor._embed_ids(mb_hid.reshape(TB, 5))), -1))
        hh = anchor.hand_ent_attn(hh, eh, mb_em.reshape(TB, N_ENT))
        m = mb_em.reshape(TB, N_ENT, 1).to(eh.dtype)
        em_v = (eh * m).sum(1) / m.sum(1).clamp_min(1.0)
        ex_v = eh.masked_fill(~mb_em.reshape(TB, N_ENT, 1), -1e4).amax(1) * mb_em.reshape(TB, N_ENT).any(1, keepdim=True).to(eh.dtype)
        fu = anchor.fuse(torch.cat((ss, F.silu(anchor.ent_pool_proj(torch.cat((em_v, ex_v), -1))), anchor.global_enc(mb_g.reshape(TB, F_GLOBAL)), hh.mean(1)), -1))
        with torch.amp.autocast("cpu", enabled=False):
            h = h0.float()
            f_s = fu.float().view(T, b_n, -1)
            rm = (1.0 - mb_d.float()).unsqueeze(-1)
            c_list = []
            for t_i in range(T):
                h = anchor.gru(f_s[t_i], h * rm[t_i])
                c_list.append(f_s[t_i] + h)
            core = torch.stack(c_list, 0).reshape(TB, -1)
        card_logits, s_ctx = anchor._card_logits(core, hh, sm_f)
        v_fair, _ = anchor.value(core, None)
    return sf, s_ctx, card_logits, v_fair


def _forward_learner_seq(
    model,
    mb_b, mb_e, mb_eid, mb_em, mb_hf, mb_hid, mb_g, mb_sm, mb_d, h0,
):
    T, b_n = mb_b.shape[0], mb_b.shape[1]
    TB = T * b_n
    sm_f = mb_sm.reshape(TB, 5)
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
        h = h0.float()
        f_s = fu.float().view(T, b_n, -1)
        rm = (1.0 - mb_d.float()).unsqueeze(-1)
        c_list = []
        for t_i in range(T):
            h = model.gru(f_s[t_i], h * rm[t_i])
            c_list.append(f_s[t_i] + h)
        core = torch.stack(c_list, 0).reshape(TB, -1)
    card_logits, s_ctx = model._card_logits(core, hh, sm_f)
    v_fair, _ = model.value(core, None)
    return sf, s_ctx, card_logits, v_fair


def _dominant_lane_flip_mask(g: torch.Tensor) -> torch.Tensor:
    """True when primary enemy threat (or weaker target tower) is on the LEFT lane."""
    left_threat = g[:, 36] > (g[:, 37] + 0.04)
    no_threat = (g[:, 36] <= 0.02) & (g[:, 37] <= 0.02)
    left_weaker_tower = (g[:, 26] > 0.0) & ((g[:, 29] <= 0.0) | (g[:, 26] < g[:, 29] - 0.04))
    return left_threat | (no_threat & left_weaker_tower)


def main() -> None:
    p = argparse.ArgumentParser(description="Symmetric Lane-Equivariant + Fireball Distillation.")
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--install", default="crforge/env/build/install/env")
    p.add_argument("--tables", default="/home/bench/.crforge/tables/16.635.8")
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--chunks", type=int, default=24)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--fb-alpha", type=float, default=0.18)
    p.add_argument("--eval-groups", type=int, default=4)
    p.add_argument("--seed", type=int, default=4049)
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
    all_deck_names = list(ALL_TRAIN_DECKS.keys())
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
    ch_kind = torch.empty((T, N), dtype=torch.long)
    ch_ca = torch.empty((T, N), dtype=torch.long)
    ch_ta = torch.empty((T, N), dtype=torch.long)
    ch_fb_slot = torch.empty((T, N), dtype=torch.long)
    ch_fb_tile = torch.empty((T, N), dtype=torch.long)

    t_start = time.perf_counter()
    seed_cnt = args.seed * 1000 + 1

    with VectorBattle(
        N, args.threads, install=args.install, tables=args.tables,
        config=LadderConfig(decision_ticks=10, level=11, tower_level=11, mask_version=2),
    ) as arena:
        arena.set_autoreset(False)
        ext = CRForgeExtractor(arena, catalog, decision_ticks=10)
        styled_bots = build_styled_bots(arena)
        oracle = UniversalSpellOracle(arena, ext)

        for chunk in range(1, args.chunks + 1):
            seeds, d0s, d1s = [], [], []
            seats = np.zeros(N, dtype=np.int32)
            opp_styles = []
            for i in range(N):
                seed_cnt += 1
                seats[i] = py_rng.randint(0, 1)
                own_d = list(HOG_26)
                opp_d = sample_random_deck(py_rng) if py_rng.random() < 0.08 else list(ALL_TRAIN_DECKS[py_rng.choice(all_deck_names)])
                r = random.Random(seed_cnt)
                r.shuffle(own_d)
                r.shuffle(opp_d)
                seeds.append(seed_cnt)
                d0s.append(opp_d if seats[i] == 1 else own_d)
                d1s.append(own_d if seats[i] == 1 else opp_d)
                opp_styles.append(py_rng.choice(["split_lane", "split_lane", "standard", "aggro_rush", "patient_beatdown", "noisy_ladder"]))

            arena.reset(seeds, d0s, d1s)
            rng_opp = [np.random.default_rng(sd + 29) for sd in seeds]
            h1 = anchor.initial_state(N)
            h2 = anchor.initial_state(N)

            warmup = py_rng.choice([0, 40, 110, 190, 270])
            with torch.no_grad():
                for _ in range(warmup):
                    for i in range(N):
                        if arena.dones[i]:
                            seed_cnt += 1
                            arena.reset_env(i, seed_cnt)
                            h1[i].zero_()
                            h2[i].zero_()
                    own_obs = arena.observations[env_idx, seats]
                    own_msk = arena.masks[env_idx, seats]
                    f = ext.extract(own_obs, own_msk, compute_priv=False, compute_potentials=False)
                    b = torch.from_numpy(f["board"]); e = torch.from_numpy(f["entities"])
                    eid = torch.from_numpy(f["entity_ids"]); em = torch.from_numpy(f["entity_mask"])
                    hf = torch.from_numpy(f["hand_feats"]); hid = torch.from_numpy(f["hand_ids"])
                    g = torch.from_numpy(f["globals"]); sm = torch.from_numpy(f["slot_mask"]); tm = torch.from_numpy(f["tile_masks"])
                    bm, emm, gm, tmm, _ = mirror_tensors_inplace(b, e, em, g, tm)
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                        ea1, _, _, _, _, h1 = anchor.act(b, e, eid, em, hf, hid, g, sm, tm, h1, deterministic=False)
                        ea2, cc2, tc2, _, _, h2 = anchor.act(bm, emm, eid, em, hf, hid, gm, sm, tmm, h2, deterministic=False)
                    r2 = tc2 // COLS
                    c2 = COLS - 1 - (tc2 % COLS)
                    ea2_u = torch.where(cc2 > 0, 1 + (cc2 - 1) * TILES + r2 * COLS + c2, torch.zeros_like(cc2))
                    ea = torch.where(_dominant_lane_flip_mask(g), ea2_u, ea1).numpy()
                    arena.actions.fill(0)
                    for i in range(N):
                        si = int(seats[i])
                        arena.actions[i, si] = int(ea[i])
                        arena.actions[i, 1 - si] = styled_bots[opp_styles[i]](
                            arena.observations[i, 1 - si], arena.masks[i, 1 - si], rng_opp[i]
                        )
                    arena.step()

            prev_done = np.ones(N, dtype=bool)
            h1.zero_(); h2.zero_()
            with torch.no_grad():
                for t in range(T):
                    for i in range(N):
                        if arena.dones[i]:
                            seed_cnt += 1
                            arena.reset_env(i, seed_cnt)
                            prev_done[i] = True
                            h1[i].zero_()
                            h2[i].zero_()
                    own_obs = arena.observations[env_idx, seats]
                    own_msk = arena.masks[env_idx, seats]
                    f = ext.extract(own_obs, own_msk, compute_priv=False, compute_potentials=False)
                    b = torch.from_numpy(f["board"]); e = torch.from_numpy(f["entities"])
                    eid = torch.from_numpy(f["entity_ids"]); em = torch.from_numpy(f["entity_mask"])
                    hf = torch.from_numpy(f["hand_feats"]); hid = torch.from_numpy(f["hand_ids"])
                    g = torch.from_numpy(f["globals"]); sm = torch.from_numpy(f["slot_mask"]); tm = torch.from_numpy(f["tile_masks"])
                    bm, emm, gm, tmm, _ = mirror_tensors_inplace(b, e, em, g, tm)
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                        ea1, _, _, _, _, h1 = anchor.act(b, e, eid, em, hf, hid, g, sm, tm, h1, deterministic=False)
                        ea2, cc2, tc2, _, _, h2 = anchor.act(bm, emm, eid, em, hf, hid, gm, sm, tmm, h2, deterministic=False)
                    r2 = tc2 // COLS
                    c2 = COLS - 1 - (tc2 % COLS)
                    ea2_u = torch.where(cc2 > 0, 1 + (cc2 - 1) * TILES + r2 * COLS + c2, torch.zeros_like(cc2))
                    ea = torch.where(_dominant_lane_flip_mask(g), ea2_u, ea1).numpy()

                    kd = np.zeros(N, dtype=np.int64)
                    ca = np.zeros(N, dtype=np.int64)
                    ta = np.zeros(N, dtype=np.int64)
                    fb_sl = np.full(N, -1, dtype=np.int64)
                    fb_tl = np.zeros(N, dtype=np.int64)
                    arena.actions.fill(0)
                    for i in range(N):
                        si = int(seats[i])
                        k_i, c_i, t_i, f_sl, f_tl = oracle.evaluate_state(own_obs[i], own_msk[i])
                        if f_sl is not None and f_tl is not None:
                            fb_sl[i] = f_sl
                            fb_tl[i] = f_tl
                        if k_i > 0:
                            kd[i] = k_i; ca[i] = c_i; ta[i] = t_i
                        if k_i == 2 or (k_i == 1 and py_rng.random() < 0.20):
                            arena.actions[i, si] = 1 + (c_i - 1) * TILES + t_i
                        else:
                            arena.actions[i, si] = int(ea[i])
                        arena.actions[i, 1 - si] = styled_bots[opp_styles[i]](
                            arena.observations[i, 1 - si], arena.masks[i, 1 - si], rng_opp[i]
                        )

                    ch_b[t].copy_(b); ch_e[t].copy_(e); ch_eid[t].copy_(eid); ch_em[t].copy_(em)
                    ch_hf[t].copy_(hf); ch_hid[t].copy_(hid); ch_g[t].copy_(g)
                    ch_sm[t].copy_(sm); ch_tm[t].copy_(tm); ch_d[t].copy_(torch.from_numpy(prev_done))
                    ch_kind[t].copy_(torch.from_numpy(kd)); ch_ca[t].copy_(torch.from_numpy(ca))
                    ch_ta[t].copy_(torch.from_numpy(ta))
                    ch_fb_slot[t].copy_(torch.from_numpy(fb_sl)); ch_fb_tile[t].copy_(torch.from_numpy(fb_tl))
                    arena.step()
                    prev_done = np.asarray(arena.dones, dtype=bool).copy()

            model.train()
            l_card_list, l_tile_list, l_fb_list = [], [], []
            perm = torch.randperm(N)
            for st in range(0, N, B):
                idx = perm[st : st + B]
                b_n = len(idx)
                TB = T * b_n
                mb_b = ch_b[:, idx]; mb_e = ch_e[:, idx]; mb_eid = ch_eid[:, idx]; mb_em = ch_em[:, idx]
                mb_hf = ch_hf[:, idx]; mb_hid = ch_hid[:, idx]; mb_g = ch_g[:, idx]
                mb_sm = ch_sm[:, idx]; mb_tm = ch_tm[:, idx]; mb_d = ch_d[:, idx]
                mb_kd = ch_kind[:, idx]; mb_ca = ch_ca[:, idx]; mb_ta = ch_ta[:, idx]
                mb_fsl = ch_fb_slot[:, idx]; mb_ftl = ch_fb_tile[:, idx]
                h0 = model.initial_state(b_n)

                mb_bm, mb_em_f, mb_gm, mb_tmm, mb_tam = mirror_tensors_inplace(mb_b, mb_e, mb_em, mb_g, mb_tm, mb_ta)
                r_fb = mb_ftl // COLS
                c_fb = mb_ftl % COLS
                mb_ftlm = r_fb * COLS + (COLS - 1 - c_fb)

                sf_a1, sc_a1, cl_a1, v_a1 = _forward_anchor_seq(anchor, mb_b, mb_e, mb_eid, mb_em, mb_hf, mb_hid, mb_g, mb_sm, mb_tm, mb_d, h0)
                sf_a2, sc_a2, cl_a2, v_a2 = _forward_anchor_seq(anchor, mb_bm, mb_em_f, mb_eid, mb_em, mb_hf, mb_hid, mb_gm, mb_sm, mb_tmm, mb_d, h0)

                g_flat = mb_g.reshape(TB, F_GLOBAL)
                sm_f = mb_sm.reshape(TB, 5)
                tm_f = mb_tm.reshape(TB, 4, TILES)
                tmm_f = mb_tmm.reshape(TB, 4, TILES)
                use_flip = _dominant_lane_flip_mask(g_flat)

                p_a1 = F.softmax(cl_a1, dim=-1)
                p_a2 = F.softmax(cl_a2, dim=-1)
                teach_p_orig = torch.where(use_flip.unsqueeze(-1), p_a2, p_a1)
                teach_v_orig = torch.where(use_flip, v_a2, v_a1)
                teach_act = teach_p_orig.argmax(dim=-1)

                kd_f = mb_kd.reshape(TB); ca_f = mb_ca.reshape(TB); ta_f = mb_ta.reshape(TB); tam_f = mb_tam.reshape(TB)
                fsl_f = mb_fsl.reshape(TB); ftl_f = mb_ftl.reshape(TB); ftlm_f = mb_ftlm.reshape(TB)
                play_m = (kd_f != 2) & (teach_act > 0) & ((teach_act - 1) != fsl_f)
                if play_m.any():
                    pidx = play_m.nonzero(as_tuple=False).squeeze(-1)
                    pslot = teach_act[pidx] - 1
                    uf_p = use_flip[pidx]
                    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
                        tl1 = anchor._tile_logits_for_slot(sf_a1[pidx], anchor.spatial_key(sf_a1[pidx]), sc_a1[pidx, pslot]).float()
                        tl2 = anchor._tile_logits_for_slot(sf_a2[pidx], anchor.spatial_key(sf_a2[pidx]), sc_a2[pidx, pslot]).float()
                        tl2_unflip = tl2.view(-1, ROWS, COLS).flip(-1).reshape(-1, TILES)
                        tl_t = torch.where(uf_p.unsqueeze(-1), tl2_unflip, tl1).masked_fill(~tm_f[pidx, pslot], -1e9)
                        teach_tp_orig = F.softmax(tl_t, dim=-1)
                        teach_tp_mirr = teach_tp_orig.view(-1, ROWS, COLS).flip(-1).reshape(-1, TILES)
                else:
                    pidx = None; pslot = None; teach_tp_orig = None; teach_tp_mirr = None

                optimizer.zero_grad(set_to_none=True)
                for is_mirr in (False, True):
                    cur_b, cur_e, cur_g, cur_tm, cur_ta, cur_ftl = (
                        (mb_bm, mb_em_f, mb_gm, tmm_f, tam_f, ftlm_f) if is_mirr
                        else (mb_b, mb_e, mb_g, tm_f, ta_f, ftl_f)
                    )
                    cur_tp = teach_tp_mirr if is_mirr else teach_tp_orig

                    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                        sf, sc, cl, mod_v = _forward_learner_seq(
                            model, cur_b, cur_e, mb_eid, mb_em, mb_hf, mb_hid, cur_g, mb_sm, mb_d, h0
                        )
                        lp_c = F.log_softmax(cl, dim=-1)
                        active = sm_f[:, 1:].any(dim=-1)
                        target_c = teach_p_orig.clone()
                        step_w = torch.ones(TB, dtype=torch.float32)

                        high_m = active & (kd_f == 1)
                        if high_m.any():
                            oh_h = F.one_hot(ca_f[high_m], 5).float()
                            target_c[high_m] = (1.0 - args.fb_alpha) * teach_p_orig[high_m] + args.fb_alpha * oh_h
                            step_w[high_m] = 3.5

                        leth_m = active & (kd_f == 2)
                        if leth_m.any():
                            oh_l = F.one_hot(ca_f[leth_m], 5).float()
                            target_c[leth_m] = 0.92 * oh_l + 0.08 * teach_p_orig[leth_m]
                            step_w[leth_m] = 10.0

                        per_kl = (target_c * (target_c.clamp_min(1e-8).log() - lp_c.clamp_min(-50))).sum(-1)
                        act_f = active.float()
                        c_loss = (per_kl * step_w * act_f).sum() / (step_w * act_f).sum().clamp_min(1.0)

                        if pidx is not None and len(pidx) > 0:
                            mtl = model._tile_logits_for_slot(sf[pidx], model.spatial_key(sf[pidx]), sc[pidx, pslot]).float()
                            mtl = mtl.masked_fill(~cur_tm[pidx, pslot], -1e9)
                            lp_t = F.log_softmax(mtl, dim=-1)
                            t_loss = (cur_tp * (cur_tp.clamp_min(1e-8).log() - lp_t.clamp_min(-50))).sum(-1).mean()
                        else:
                            t_loss = cl.sum() * 0.0

                        fb_m = (fsl_f >= 0) | (kd_f == 2)
                        if fb_m.any():
                            aidx = fb_m.nonzero(as_tuple=False).squeeze(-1)
                            is_l = (kd_f[aidx] == 2)
                            aslot = torch.where(is_l, ca_f[aidx] - 1, fsl_f[aidx])
                            atile = torch.where(is_l, cur_ta[aidx], cur_ftl[aidx])
                            atl = model._tile_logits_for_slot(sf[aidx], model.spatial_key(sf[aidx]), sc[aidx, aslot]).float()
                            atm = cur_tm[aidx, aslot]
                            atl = atl.masked_fill(~atm, -1e9)
                            fb_loss = -(make_gaussian_tile_targets(atile, atm, sigma=0.90) * F.log_softmax(atl, dim=-1)).sum(-1).mean()
                        else:
                            fb_loss = cl.sum() * 0.0

                        v_loss = 0.5 * F.mse_loss(mod_v, teach_v_orig)
                        branch_loss = 0.5 * (2.5 * c_loss + 2.5 * t_loss + 0.6 * fb_loss + 0.5 * v_loss)

                    branch_loss.backward()
                    l_card_list.append(c_loss.item())
                    l_tile_list.append(t_loss.item())
                    l_fb_list.append(fb_loss.item())

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            if chunk % 4 == 0 or chunk == args.chunks:
                print(
                    f"sym chunk={chunk:2d}/{args.chunks} ({time.perf_counter()-t_start:4.1f}s) | "
                    f"card={np.mean(l_card_list):.4f} tile={np.mean(l_tile_list):.4f} fb_aim={np.mean(l_fb_list):.3f}",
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
            f"\n>>> SYMMETRIC DISTILL EVAL | BENCH16={res16['wins']}/{res16['games']} ({res16['win_rate']*100:.1f}%, draws={res16['draws']}) | "
            f"HOLDOUT8={res8['wins']}/{res8['games']} ({res8['win_rate']*100:.1f}%, draws={res8['draws']})",
            flush=True,
        )
        print("    Plays:", res16["card_plays"], flush=True)
        for d, r in res16["decks"].items():
            print(f"    bench16 {d:20s}: {r['wins']}/{r['games']} (weakP={r['weakest_princess']:.0f})", flush=True)

        meta = dict(base_ckpt.get("meta", {}))
        meta.update({
            "stage": "stage4_sym_cal",
            "bench16_wr": res16["win_rate"],
            "holdout8_wr": res8["win_rate"],
            "best_bench16": 0.65 * res16["win_rate"] + 0.35 * res8["win_rate"],
        })
        save_checkpoint(args.out, model, optimizer, catalog, meta)
        print(f"Saved symmetric calibrated checkpoint -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
