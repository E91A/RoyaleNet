"""Fast, low-RAM streaming Gaussian-soft warm-start for RoyaleNet on CRForge.

Streams fresh 4,096-transition chunks (64 envs x 64 steps, ~260 MB RAM peak) from
StyledScriptedBots playing Hog 2.6 (80%) + diverse meta decks (20%) against all 36
training decks, training RoyaleNet online with:
  - Soft label-smoothed card/wait classification (keeps RL exploration alive)
  - 2D Gaussian-smoothed spatial placement targets (sigma=1.2 tiles) over legal tiles
  - Smooth tower + economy value proxy regression for both V_fair and CTDE V_priv
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from crforge_env import LadderConfig, VectorBattle

from .decks import ALL_TRAIN_DECKS, BENCHMARK_16_DECKS, HOG_26, HOLDOUT_8_DECKS, sample_random_deck
from .eval_suite import evaluate_suite
from .model import RoyaleNet, RoyaleNetConfig, mirror_tensors_inplace
from .obs_extractor import C_BOARD, COLS, CRForgeExtractor, F_ENT, F_GLOBAL, F_HAND, F_PRIV, N_ENT, ROWS, TILES
from .opponents import STYLE_NAMES, STYLE_WEIGHTS, build_styled_bots
from .stat_catalog import StatCatalog
from .train import save_checkpoint


def make_gaussian_tile_targets(tile_actions: torch.Tensor, tile_masks: torch.Tensor, sigma: float = 1.2) -> torch.Tensor:
    B = tile_actions.shape[0]
    device = tile_actions.device
    rows = torch.arange(ROWS, device=device, dtype=torch.float32).view(1, ROWS, 1)
    cols = torch.arange(COLS, device=device, dtype=torch.float32).view(1, 1, COLS)
    tr = (tile_actions // COLS).float().view(B, 1, 1)
    tc = (tile_actions % COLS).float().view(B, 1, 1)
    dist2 = (rows - tr).pow(2) + (cols - tc).pow(2)
    gauss = torch.exp(-0.5 * dist2 / (sigma * sigma)).reshape(B, TILES)
    masked = gauss * tile_masks.float()
    denom = masked.sum(dim=-1, keepdim=True)
    onehot = F.one_hot(tile_actions, num_classes=TILES).float()
    return torch.where(denom > 1e-8, masked / denom.clamp_min(1e-8), onehot)


def main() -> None:
    p = argparse.ArgumentParser(description="Streaming Gaussian-soft warm-start for RoyaleNet.")
    p.add_argument("--install", default="crforge/env/build/install/env")
    p.add_argument("--tables", default="/home/bench/.crforge/tables/16.635.8")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--chunks", type=int, default=45, help="45 x 4,096 = 184,320 fresh transitions")
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--epochs-per-chunk", type=int, default=2)
    p.add_argument("--batch-envs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--hog-ratio", type=float, default=0.80)
    p.add_argument("--sigma", type=float, default=1.2)
    p.add_argument("--eval-groups", type=int, default=4)
    p.add_argument("--seed", type=int, default=101)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    catalog = StatCatalog.from_tables(args.tables)
    cfg = RoyaleNetConfig(num_canonical_ids=catalog.num_canonical_ids, init_wait_bias=0.5)
    model = RoyaleNet(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.chunks, eta_min=2e-4)

    N, T, B = args.envs, args.steps, args.batch_envs
    py_rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed + 1)
    deck_names = list(ALL_TRAIN_DECKS.keys())
    env_idx = np.arange(N)

    # Single reusable chunk buffer (~260 MB total!)
    ch_b = torch.empty((T, N, C_BOARD, ROWS, COLS), dtype=torch.float32)
    ch_e = torch.empty((T, N, N_ENT, F_ENT), dtype=torch.float32)
    ch_eid = torch.empty((T, N, N_ENT), dtype=torch.long)
    ch_em = torch.empty((T, N, N_ENT), dtype=torch.bool)
    ch_hf = torch.empty((T, N, 5, F_HAND), dtype=torch.float32)
    ch_hid = torch.empty((T, N, 5), dtype=torch.long)
    ch_g = torch.empty((T, N, F_GLOBAL), dtype=torch.float32)
    ch_pr = torch.empty((T, N, F_PRIV), dtype=torch.float32)
    ch_sm = torch.empty((T, N, 5), dtype=torch.bool)
    ch_tm = torch.empty((T, N, 4, TILES), dtype=torch.bool)
    ch_d = torch.empty((T, N), dtype=torch.bool)
    ch_ca = torch.empty((T, N), dtype=torch.long)
    ch_ta = torch.empty((T, N), dtype=torch.long)
    ch_pot = torch.empty((T, N), dtype=torch.float32)

    t_start = time.perf_counter()
    seed_cnt = args.seed * 1000 + 1

    with VectorBattle(
        N, args.threads, install=args.install, tables=args.tables,
        config=LadderConfig(decision_ticks=10, level=11, tower_level=11, mask_version=2),
    ) as arena:
        arena.set_autoreset(False)
        ext = CRForgeExtractor(arena, catalog, decision_ticks=10)
        styled_bots = build_styled_bots(arena)

        for chunk in range(1, args.chunks + 1):
            # 1. Collect one fresh diverse chunk
            seeds, d0s, d1s = [], [], []
            seats = np.zeros(N, dtype=np.int32)
            own_styles, opp_styles = [], []
            mirror = np.array([py_rng.random() < 0.5 for _ in range(N)], dtype=bool)
            for i in range(N):
                seed_cnt += 1
                seats[i] = py_rng.randint(0, 1)
                own_d = list(HOG_26) if py_rng.random() < args.hog_ratio else list(ALL_TRAIN_DECKS[py_rng.choice(deck_names)])
                opp_d = sample_random_deck(py_rng) if py_rng.random() < 0.08 else list(ALL_TRAIN_DECKS[py_rng.choice(deck_names)])
                r = random.Random(seed_cnt)
                r.shuffle(own_d)
                r.shuffle(opp_d)
                seeds.append(seed_cnt)
                d0s.append(opp_d if seats[i] == 1 else own_d)
                d1s.append(own_d if seats[i] == 1 else opp_d)
                own_styles.append(py_rng.choice(["standard", "standard", "standard", "fast_cycle", "high_defense", "aggro_rush"]))
                opp_styles.append(str(np_rng.choice(STYLE_NAMES, p=STYLE_WEIGHTS)))

            arena.reset(seeds, d0s, d1s)
            rng0 = [np.random.default_rng(sd + 11) for sd in seeds]
            rng1 = [np.random.default_rng(sd + 29) for sd in seeds]

            warmup = py_rng.choice([0, 0, 40, 100, 180, 260])
            for _ in range(warmup):
                arena.actions.fill(0)
                for i in range(N):
                    if arena.dones[i]:
                        seed_cnt += 1
                        arena.reset_env(i, seed_cnt)
                    si = int(seats[i])
                    arena.actions[i, si] = styled_bots[own_styles[i]](arena.observations[i, si], arena.masks[i, si], rng0[i])
                    arena.actions[i, 1 - si] = styled_bots[opp_styles[i]](arena.observations[i, 1 - si], arena.masks[i, 1 - si], rng1[i])
                arena.step()

            prev_done = np.ones(N, dtype=bool)
            for t in range(T):
                for i in range(N):
                    if arena.dones[i]:
                        seed_cnt += 1
                        arena.reset_env(i, seed_cnt)
                        prev_done[i] = True
                own_obs = arena.observations[env_idx, seats]
                opp_obs = arena.observations[env_idx, 1 - seats]
                own_msk = arena.masks[env_idx, seats]
                f = ext.extract(own_obs, own_msk, opp_obs)

                arena.actions.fill(0)
                ca = np.zeros(N, dtype=np.int64)
                ta = np.zeros(N, dtype=np.int64)
                for i in range(N):
                    si = int(seats[i])
                    act = int(styled_bots[own_styles[i]](arena.observations[i, si], arena.masks[i, si], rng0[i]))
                    arena.actions[i, si] = act
                    if 1 <= act <= 4 * TILES:
                        idx = act - 1
                        ca[i] = (idx // TILES) + 1
                        ta[i] = idx % TILES
                    arena.actions[i, 1 - si] = styled_bots[opp_styles[i]](
                        arena.observations[i, 1 - si], arena.masks[i, 1 - si], rng1[i]
                    )

                bt = torch.from_numpy(f["board"])
                et = torch.from_numpy(f["entities"])
                emt = torch.from_numpy(f["entity_mask"])
                gt = torch.from_numpy(f["globals"])
                tmt = torch.from_numpy(f["tile_masks"])
                tat = torch.from_numpy(ta)
                if mirror.any():
                    mi = torch.from_numpy(np.flatnonzero(mirror))
                    bm, emm, gm, tmm, tam = mirror_tensors_inplace(bt[mi], et[mi], emt[mi], gt[mi], tmt[mi], tat[mi])
                    bt[mi] = bm; et[mi] = emm; gt[mi] = gm; tmt[mi] = tmm; tat[mi] = tam

                ch_b[t].copy_(bt); ch_e[t].copy_(et); ch_eid[t].copy_(torch.from_numpy(f["entity_ids"]))
                ch_em[t].copy_(emt); ch_hf[t].copy_(torch.from_numpy(f["hand_feats"]))
                ch_hid[t].copy_(torch.from_numpy(f["hand_ids"])); ch_g[t].copy_(gt)
                ch_pr[t].copy_(torch.from_numpy(f["critic_priv"]))
                ch_sm[t].copy_(torch.from_numpy(f["slot_mask"])); ch_tm[t].copy_(tmt)
                ch_d[t].copy_(torch.from_numpy(prev_done))
                ch_ca[t].copy_(torch.from_numpy(ca)); ch_ta[t].copy_(tat)
                ch_pot[t].copy_(torch.from_numpy(np.clip(0.8 * f["potentials"][:, 0] + 0.3 * f["potentials"][:, 1], -3.0, 3.0)))

                arena.step()
                prev_done = np.asarray(arena.dones, dtype=bool).copy()

            # 2. Train on this chunk immediately
            model.train()
            c_losses, t_losses, v_losses, c_accs, t_accs, c_ents, t_ents = [], [], [], [], [], [], []
            for _ in range(args.epochs_per_chunk):
                perm = torch.randperm(N)
                for st in range(0, N, B):
                    idx = perm[st : st + B]
                    b_n = len(idx)
                    TB = T * b_n
                    mb_b = ch_b[:, idx]; mb_e = ch_e[:, idx]; mb_eid = ch_eid[:, idx]; mb_em = ch_em[:, idx]
                    mb_hf = ch_hf[:, idx]; mb_hid = ch_hid[:, idx]; mb_g = ch_g[:, idx]; mb_pr = ch_pr[:, idx]
                    mb_sm = ch_sm[:, idx]; mb_tm = ch_tm[:, idx]; mb_d = ch_d[:, idx]
                    mb_ca = ch_ca[:, idx]; mb_ta = ch_ta[:, idx]; mb_vt = ch_pot[:, idx]
                    h0 = model.initial_state(b_n)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                        sf, ss = model.spatial(mb_b.reshape(TB, C_BOARD, ROWS, COLS))
                        ent_h = model.ent_proj(torch.cat((mb_e.reshape(TB, N_ENT, F_ENT), model._embed_ids(mb_eid.reshape(TB, N_ENT))), -1))
                        ent_h = model.ent_self_attn(ent_h, ent_h, mb_em.reshape(TB, N_ENT))
                        hand_h = model.hand_proj(torch.cat((mb_hf.reshape(TB, 5, F_HAND), model._embed_ids(mb_hid.reshape(TB, 5))), -1))
                        hand_h = model.hand_ent_attn(hand_h, ent_h, mb_em.reshape(TB, N_ENT))

                        m = mb_em.reshape(TB, N_ENT, 1).to(ent_h.dtype)
                        ent_mean = (ent_h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
                        ent_max = ent_h.masked_fill(~mb_em.reshape(TB, N_ENT, 1), -1e4).amax(dim=1)
                        ent_max = ent_max * mb_em.reshape(TB, N_ENT).any(dim=1, keepdim=True).to(ent_h.dtype)
                        ent_sum = F.silu(model.ent_pool_proj(torch.cat((ent_mean, ent_max), -1)))
                        glob_sum = model.global_enc(mb_g.reshape(TB, F_GLOBAL))
                        fused = model.fuse(torch.cat((ss, ent_sum, glob_sum, hand_h.mean(dim=1)), -1))

                        with torch.amp.autocast("cpu", enabled=False):
                            h = h0.float()
                            fseq = fused.float().view(T, b_n, -1)
                            rm = (1.0 - mb_d.float()).unsqueeze(-1)
                            cores = []
                            for t_i in range(T):
                                h = model.gru(fseq[t_i], h * rm[t_i])
                                cores.append(fseq[t_i] + h)
                            core_flat = torch.stack(cores, dim=0).reshape(TB, -1)

                        sm_flat = mb_sm.reshape(TB, 5)
                        ca_flat = mb_ca.reshape(TB)
                        ta_flat = mb_ta.reshape(TB)
                        card_logits, s_ctx = model._card_logits(core_flat, hand_h, sm_flat)

                        active = sm_flat[:, 1:].any(dim=-1)
                        if active.any():
                            cl_a = card_logits[active]
                            ca_a = ca_flat[active]
                            sm_a = sm_flat[active]
                            n_leg = sm_a.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
                            smooth = 0.08
                            target_c = (1.0 - smooth) * F.one_hot(ca_a, 5).float() + smooth * (sm_a.float() / n_leg)
                            w_step = torch.where(ca_a > 0, 2.5, 1.0)
                            lp_c = F.log_softmax(cl_a, dim=-1)
                            c_loss = (-(target_c * lp_c).sum(dim=-1) * w_step).sum() / w_step.sum()
                            with torch.no_grad():
                                c_accs.append((cl_a.argmax(dim=-1) == ca_a).float().mean().item())
                                p_c = lp_c.exp()
                                c_ents.append(-(p_c * lp_c.clamp_min(-50)).sum(dim=-1).mean().item())
                        else:
                            c_loss = card_logits.sum() * 0.0

                        is_play = ca_flat > 0
                        if is_play.any():
                            pidx = is_play.nonzero(as_tuple=False).squeeze(-1)
                            slot_p = ca_flat[pidx] - 1
                            sf_p = sf[pidx]
                            sk_p = model.spatial_key(sf_p)
                            t_logits = model._tile_logits_for_slot(sf_p, sk_p, s_ctx[pidx, slot_p]).float()
                            t_mask = mb_tm.reshape(TB, 4, TILES)[pidx, slot_p]
                            t_logits = t_logits.masked_fill(~t_mask, -1e9)
                            target_t = make_gaussian_tile_targets(ta_flat[pidx], t_mask, sigma=args.sigma)
                            lp_t = F.log_softmax(t_logits, dim=-1)
                            t_loss = -(target_t * lp_t).sum(dim=-1).mean()
                            with torch.no_grad():
                                pred_t = t_logits.argmax(dim=-1)
                                pr_r, pr_c = pred_t // COLS, pred_t % COLS
                                gt_r, gt_c = ta_flat[pidx] // COLS, ta_flat[pidx] % COLS
                                t_accs.append((((pr_r - gt_r).pow(2) + (pr_c - gt_c).pow(2)) <= 4).float().mean().item())
                                p_t = lp_t.exp()
                                t_ents.append(-(p_t * lp_t.clamp_min(-50)).sum(dim=-1).mean().item())
                        else:
                            t_loss = card_logits.sum() * 0.0

                        v_tot, v_fair = model.value(core_flat, mb_pr.reshape(TB, F_PRIV))
                        vt_flat = mb_vt.reshape(TB)
                        v_loss = 0.5 * ((v_tot - vt_flat).pow(2).mean() + (v_fair - vt_flat).pow(2).mean())
                        loss = c_loss + t_loss + 0.25 * v_loss

                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    c_losses.append(c_loss.item()); t_losses.append(t_loss.item()); v_losses.append(v_loss.item())

            scheduler.step()
            if chunk % 5 == 0 or chunk == args.chunks:
                print(
                    f"chunk={chunk:2d}/{args.chunks} ({time.perf_counter()-t_start:5.1f}s) | "
                    f"c_loss={np.mean(c_losses):.3f} c_acc={np.mean(c_accs)*100:4.1f}% ce={np.mean(c_ents):.2f} | "
                    f"t_loss={np.mean(t_losses):.3f} t_acc2={np.mean(t_accs)*100:4.1f}% te={np.mean(t_ents):.2f} | "
                    f"v_loss={np.mean(v_losses):.3f}",
                    flush=True,
                )

        # Evaluate warm-started RoyaleNet on BOTH bench16 and unseen holdout8!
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
            f"\n>>> WARMSTART EVAL | BENCH16={res16['wins']}/{res16['games']} ({res16['win_rate']*100:.1f}%, draws={res16['draws']}) | "
            f"HOLDOUT8={res8['wins']}/{res8['games']} ({res8['win_rate']*100:.1f}%, draws={res8['draws']})",
            flush=True,
        )
        print("    Plays:", res16["card_plays"], flush=True)
        for d, r in res16["decks"].items():
            print(f"    {d:20s}: {r['wins']}/{r['games']} (weakP={r['weakest_princess']:.0f})", flush=True)

        save_checkpoint(
            args.out, model, optimizer, catalog,
            {
                "update": 0, "decisions": 0, "stage": "warmstart",
                "bench16_wr": res16["win_rate"], "holdout8_wr": res8["win_rate"],
                "best_bench16": 0.65 * res16["win_rate"] + 0.35 * res8["win_rate"],
            },
        )
        print(f"Saved warmstart checkpoint -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
