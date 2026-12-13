"""End-to-end Recurrent PPO + Multi-Stage PFSP Self-Play League Trainer for ClashRoyaleAI.

Features:
- Troop-aware RoyaleNet (Spatial U-Net + Entity Self-Attention + Hand-Entity Cross-Attention + GRU)
- Hierarchical factored policy (5-way Wait/Slot -> Card-Conditioned 32x18 Spatial Tile)
  with decoupled, unbiased Wait-vs-Play entropy regularization
- Asymmetric CTDE Critic (Actor 100% FAIR; Critic leverages training-only enemy elixir/hand)
- Conservation-law potential reward shaping (Tower HP + Weakest Princess + Economy Conservation)
- Exact left-right horizontal mirror augmentation during PPO updates
- 3-Stage Curriculum:
  * Stage 1 (bootcamp): Diverse StyledScriptedBots across 36 meta decks + random decks
    (learner plays 85% Hog 2.6 + 15% meta decks to build universal card mastery)
  * Stage 2 (league): PFSP Historical Neural League (50%) + Live Self-Play (25%) +
    Diverse StyledScriptedBots (25%), prioritizing hardest matchups via PFSP
  * Stage 3 (polish): 100% Hog 2.6 specialist mastery against PFSP League + Self-Play +
    Diverse ScriptedBots with annealed shaping & cosine LR decay
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from crforge_env import LadderConfig, VectorBattle

from .decks import (
    ALL_TRAIN_DECKS,
    BENCHMARK_16_DECKS,
    HOG_26,
    HOLDOUT_8_DECKS,
    sample_random_deck,
)
from .eval_suite import evaluate_suite, load_checkpoint
from .model import RoyaleNet, RoyaleNetConfig, mirror_tensors_inplace
from .obs_extractor import C_BOARD, COLS, CRForgeExtractor, F_ENT, F_GLOBAL, F_HAND, F_PRIV, N_ENT, ROWS, TILES
from .opponents import BOT_STYLES, STYLE_NAMES, STYLE_WEIGHTS, build_styled_bots
from .stat_catalog import StatCatalog


class MatchupTracker:
    """Tracks exponential moving win rates per training deck for PFSP prioritization."""

    def __init__(self, deck_names: list[str], alpha: float = 0.08) -> None:
        self.deck_names = list(deck_names)
        self.alpha = alpha
        self.ema_wr: dict[str, float] = {d: 0.5 for d in deck_names}
        self.counts: dict[str, int] = {d: 0 for d in deck_names}

    def record(self, deck_name: str, win_score: float) -> None:
        if deck_name not in self.ema_wr:
            return
        self.counts[deck_name] += 1
        a = max(self.alpha, 1.0 / self.counts[deck_name])
        self.ema_wr[deck_name] = (1.0 - a) * self.ema_wr[deck_name] + a * win_score

    def sample_deck(self, rng: random.Random, *, use_pfsp: bool = True, p_power: float = 2.0) -> tuple[str, list[str]]:
        if rng.random() < 0.08:
            return "__random__", sample_random_deck(rng)
        if not use_pfsp:
            name = rng.choice(self.deck_names)
            return name, ALL_TRAIN_DECKS[name]
        weights = [
            ((max(0.05, 1.0 - self.ema_wr[d]) ** 1.5) * (max(0.18, self.ema_wr[d]) ** 0.5)) + 0.14
            for d in self.deck_names
        ]
        name = rng.choices(self.deck_names, weights=weights, k=1)[0]
        return name, ALL_TRAIN_DECKS[name]

    def hardest(self, k: int = 5) -> list[tuple[str, float]]:
        ranked = sorted(self.ema_wr.items(), key=lambda kv: kv[1])
        return [(d, round(w, 3)) for d, w in ranked[:k]]


class LeaguePool:
    """Maintains frozen historical snapshots of RoyaleNet for PFSP self-play."""

    def __init__(self, max_size: int = 12) -> None:
        self.max_size = max_size
        self.models: list[tuple[str, RoyaleNet, float]] = []  # (tag, model, ema_wr_against)

    def add_snapshot(self, tag: str, model: RoyaleNet) -> None:
        snap = copy.deepcopy(model).cpu()
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        self.models.append((tag, snap, 0.5))
        if len(self.models) > self.max_size:
            # Keep the very first snapshot + most recent (max_size - 1) snapshots
            self.models.pop(1)

    def sample_snapshot(self, rng: random.Random) -> tuple[int, RoyaleNet]:
        weights = [(max(0.08, 1.0 - wr) ** 1.5) + 0.15 for _, _, wr in self.models]
        idx = rng.choices(range(len(self.models)), weights=weights, k=1)[0]
        return idx, self.models[idx][1]

    def record(self, idx: int, win_score: float) -> None:
        if 0 <= idx < len(self.models):
            tag, m, wr = self.models[idx]
            self.models[idx] = (tag, m, 0.94 * wr + 0.06 * win_score)


def save_checkpoint(
    path: Path,
    model: RoyaleNet,
    optimizer: torch.optim.Optimizer,
    catalog: StatCatalog,
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_config": model.cfg.__dict__,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "stat_catalog": catalog.to_dict(),
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def train(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    catalog = StatCatalog.from_tables(args.tables)
    if args.resume is not None:
        model, _, prev_ckpt = load_checkpoint(args.resume)
        model.train()
        start_update = int(prev_ckpt.get("meta", {}).get("update", 0))
        total_decisions = int(prev_ckpt.get("meta", {}).get("decisions", 0))
        best_bench16 = float(prev_ckpt.get("meta", {}).get("best_bench16", 0.0))
        run_start_decisions = total_decisions
        print(f"Resumed from {args.resume} at update={start_update}, decisions={total_decisions}, best16={best_bench16:.3f}", flush=True)
    else:
        cfg = RoyaleNetConfig(num_canonical_ids=catalog.num_canonical_ids)
        model = RoyaleNet(cfg)
        start_update = 0
        total_decisions = 0
        run_start_decisions = 0
        best_bench16 = 0.0

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)
    if args.resume is not None and not args.reset_optimizer:
        prev_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "optimizer_state" in prev_ckpt:
            optimizer.load_state_dict(prev_ckpt["optimizer_state"])

    nparams = sum(p.numel() for p in model.parameters())
    print(f"RoyaleNet initialized: {nparams:,} params | stage={args.stage} | envs={args.envs} | steps={args.steps} | bf16={args.bf16}", flush=True)

    N = args.envs
    T = args.steps
    deck_names = list(ALL_TRAIN_DECKS.keys())
    tracker = MatchupTracker(deck_names)
    league = LeaguePool(max_size=12)
    if args.stage in ("league", "polish"):
        league.add_snapshot(f"init_u{start_update}", model)
        # Load any extra seed snapshots from --league-dir
        if args.league_dir is not None and args.league_dir.is_dir():
            for spath in sorted(args.league_dir.glob("*.pt"))[-6:]:
                try:
                    sm, _, _ = load_checkpoint(spath)
                    league.add_snapshot(spath.stem, sm)
                    print(f"  Loaded league opponent: {spath.name}", flush=True)
                except Exception as exc:
                    print(f"  Skip league {spath}: {exc}", flush=True)

    py_rng = random.Random(args.seed + 1337)
    np_rng = np.random.default_rng(args.seed + 2026)

    # Preallocate rollout buffers on CPU
    buf_board = torch.empty((T, N, C_BOARD, ROWS, COLS), dtype=torch.float32)
    buf_ent = torch.empty((T, N, N_ENT, F_ENT), dtype=torch.float32)
    buf_eid = torch.empty((T, N, N_ENT), dtype=torch.long)
    buf_em = torch.empty((T, N, N_ENT), dtype=torch.bool)
    buf_hf = torch.empty((T, N, 5, F_HAND), dtype=torch.float32)
    buf_hid = torch.empty((T, N, 5), dtype=torch.long)
    buf_glob = torch.empty((T, N, F_GLOBAL), dtype=torch.float32)
    buf_priv = torch.empty((T, N, F_PRIV), dtype=torch.float32)
    buf_sm = torch.empty((T, N, 5), dtype=torch.bool)
    buf_tm = torch.empty((T, N, 4, TILES), dtype=torch.bool)
    buf_dones = torch.empty((T, N), dtype=torch.bool)
    buf_valid = torch.empty((T, N), dtype=torch.bool)
    buf_card_act = torch.empty((T, N), dtype=torch.long)
    buf_tile_act = torch.empty((T, N), dtype=torch.long)
    buf_logp = torch.empty((T, N), dtype=torch.float32)
    buf_val = torch.empty((T, N), dtype=torch.float32)
    buf_rew = torch.empty((T, N), dtype=torch.float32)

    csv_path = out_dir / "metrics.csv"
    write_header = not csv_path.exists()

    with (
        VectorBattle(
            N, args.threads, install=args.install, tables=args.tables,
            config=LadderConfig(decision_ticks=10, level=11, tower_level=11, mask_version=2),
        ) as arena,
        csv_path.open("a", newline="", encoding="utf-8") as csv_file,
    ):
        writer = csv.writer(csv_file)
        if write_header:
            writer.writerow([
                "update", "decisions", "elapsed_s", "dps", "stage", "lr",
                "ep_count", "train_wr", "hog_wr", "avg_ep_sec", "play_rate",
                "pg_loss", "vf_loss", "vfair_loss", "c_ent", "t_ent", "kl",
                "bench16_wr", "holdout8_wr",
            ])

        ext = CRForgeExtractor(arena, catalog, decision_ticks=10)
        styled_bots = build_styled_bots(arena)
        s = arena.schema

        # Per-env state
        # opp_mode: 0 = styled_scripted, 1 = self_play (live model), 2 = league_snapshot
        arena.set_autoreset(False)
        env_seat = np.array([i % 2 for i in range(N)], dtype=np.int32)
        env_opp_mode = np.zeros(N, dtype=np.int32)
        env_bot_style = ["standard"] * N
        env_league_idx = np.full(N, -1, dtype=np.int32)
        env_opp_deck_name = [""] * N
        env_own_is_hog = np.ones(N, dtype=bool)
        env_mirror = np.zeros(N, dtype=bool)
        env_bot_rngs = [np.random.default_rng(args.seed + 10000 + i) for i in range(N)]
        env_seed_counter = args.seed * 100_000 + 1

        def assign_env_mode(i: int) -> None:
            env_mirror[i] = bool(args.mirror_aug and (py_rng.random() < 0.5))
            if args.stage == "bootcamp":
                env_opp_mode[i] = 0
                env_own_is_hog[i] = py_rng.random() < args.hog_ratio
            elif args.stage == "league":
                # 75% diverse full-strength StyledScriptedBots (all 36+ decks, PFSP hardest-first)
                # + 15% PFSP historical neural Hog 2.6 snapshots + 10% live Hog 2.6 self-play!
                env_own_is_hog[i] = py_rng.random() < args.hog_ratio
                r = py_rng.random()
                if r < 0.15 and len(league.models) > 0:
                    env_opp_mode[i] = 2
                elif r < 0.25:
                    env_opp_mode[i] = 1
                else:
                    env_opp_mode[i] = 0
            else:  # polish: 100% Hog 2.6! 70% PFSP StyledBots + 20% Neural Hog 2.6 League + 10% Live Self-Play
                env_own_is_hog[i] = True
                r = py_rng.random()
                if r < 0.20 and len(league.models) > 0:
                    env_opp_mode[i] = 2
                elif r < 0.30:
                    env_opp_mode[i] = 1
                else:
                    env_opp_mode[i] = 0

        def sample_match_decks(i: int) -> tuple[int, list[str], list[str]]:
            nonlocal env_seed_counter
            env_seed_counter += 1
            seed = env_seed_counter
            assign_env_mode(i)
            env_seat[i] = py_rng.randint(0, 1)
            use_pfsp = (args.stage != "bootcamp") or (total_decisions > 400_000)
            if env_opp_mode[i] in (1, 2):
                # Neural league opponents play Hog 2.6 / Hog Cycle (decks they actually master!)
                if py_rng.random() < 0.75:
                    opp_name, opp_deck = "hog-26-mirror", HOG_26
                else:
                    opp_name, opp_deck = "hog-cycle", ALL_TRAIN_DECKS["hog-cycle"]
            else:
                opp_name, opp_deck = tracker.sample_deck(py_rng, use_pfsp=use_pfsp, p_power=args.pfsp_power)
            env_opp_deck_name[i] = opp_name

            if env_own_is_hog[i]:
                own_deck = list(HOG_26)
            else:
                _, own_deck = tracker.sample_deck(py_rng, use_pfsp=False)
                own_deck = list(own_deck)

            opp_deck = list(opp_deck)
            r = random.Random(seed)
            r.shuffle(own_deck)
            r.shuffle(opp_deck)

            if env_opp_mode[i] == 0:
                if args.easy_ratio > 0.0 and py_rng.random() < args.easy_ratio:
                    env_bot_style[i] = "curriculum_easy"
                else:
                    env_bot_style[i] = str(np_rng.choice(STYLE_NAMES, p=STYLE_WEIGHTS))
                env_league_idx[i] = -1
            elif env_opp_mode[i] == 2 and len(league.models) > 0:
                lidx, _ = league.sample_snapshot(py_rng)
                env_league_idx[i] = lidx
            else:
                env_league_idx[i] = -1

            d0 = opp_deck if env_seat[i] == 1 else own_deck
            d1 = own_deck if env_seat[i] == 1 else opp_deck
            return seed, d0, d1

        def reset_all_envs() -> None:
            init_seeds, init_d0, init_d1 = [], [], []
            for i in range(N):
                sd, d0, d1 = sample_match_decks(i)
                init_seeds.append(sd)
                init_d0.append(d0)
                init_d1.append(d1)
            arena.reset(init_seeds, init_d0, init_d1)
            h_own.zero_()
            h_opp.zero_()
            prev_done[:] = True
            need_reset[:] = False

        # Hidden states for own seat & neural opponents
        h_own = model.initial_state(N)
        h_opp = model.initial_state(N)
        prev_done = np.ones(N, dtype=bool)
        need_reset = np.zeros(N, dtype=bool)
        env_idx = np.arange(N)

        reset_all_envs()
        own_obs_cur = arena.observations[env_idx, env_seat]
        opp_obs_cur = arena.observations[env_idx, 1 - env_seat]
        own_msk_cur = arena.masks[env_idx, env_seat]
        feats_cur = ext.extract(own_obs_cur, own_msk_cur, opp_obs_cur)
        prev_pot = feats_cur["potentials"].copy()

        # Rolling episode stats
        recent_wr = deque(maxlen=256)
        recent_hog_wr = deque(maxlen=256)
        recent_ep_sec = deque(maxlen=256)
        train_start = time.time()
        deadline = train_start + args.minutes * 60.0

        update = start_update
        while update < start_update + args.updates and time.time() < deadline:
            update += 1
            frac = min(1.0, (update - start_update) / max(1, args.lr_decay_updates))
            cur_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            eps_end = args.card_eps if args.card_eps_end < 0.0 else args.card_eps_end
            cur_card_eps = eps_end + 0.5 * (args.card_eps - eps_end) * (1.0 + math.cos(math.pi * frac))
            ec_end = args.ent_card if args.ent_card_end < 0.0 else args.ent_card_end
            cur_ent_card = ec_end + 0.5 * (args.ent_card - ec_end) * (1.0 + math.cos(math.pi * frac))
            et_end = args.ent_tile if args.ent_tile_end < 0.0 else args.ent_tile_end
            cur_ent_tile = et_end + 0.5 * (args.ent_tile - et_end) * (1.0 + math.cos(math.pi * frac))

            # Anneal auxiliary shaping weights gently as training progresses
            econ_w = args.econ_shaping * (1.0 - 0.5 * frac) if args.stage != "polish" else args.econ_shaping
            leak_pen = args.leak_penalty * (1.0 - 0.5 * frac) if args.stage != "polish" else args.leak_penalty

            # Periodically rotate decks, hand orders, seats, and PFSP matchups across all N envs
            if update > start_update + 1 and (update % args.rotate_every == 0) and (update % args.eval_every != 0):
                reset_all_envs()
                own_obs_cur = arena.observations[env_idx, env_seat]
                opp_obs_cur = arena.observations[env_idx, 1 - env_seat]
                own_msk_cur = arena.masks[env_idx, env_seat]
                feats_cur = ext.extract(own_obs_cur, own_msk_cur, opp_obs_cur)
                prev_pot = feats_cur["potentials"].copy()

            h_rollout_init = h_own.clone()
            model.eval()
            ep_completed = 0
            plays_in_rollout = 0
            valid_in_rollout = 0

            # -------- 1. COLLECT T-STEP VECTORIZED ROLLOUT --------
            with torch.no_grad():
                for t in range(T):
                    # Reset any environments that finished on the previous step!
                    if need_reset.any():
                        r_indices = np.flatnonzero(need_reset)
                        for i in r_indices:
                            env_seed_counter += 1
                            arena.reset_env(int(i), env_seed_counter)
                            env_mirror[i] = bool(args.mirror_aug and (py_rng.random() < 0.5))
                            if env_opp_mode[i] == 0:
                                if args.easy_ratio > 0.0 and py_rng.random() < args.easy_ratio:
                                    env_bot_style[i] = "curriculum_easy"
                                else:
                                    env_bot_style[i] = str(np_rng.choice(STYLE_NAMES, p=STYLE_WEIGHTS))
                            elif env_opp_mode[i] == 2 and len(league.models) > 0:
                                lidx, _ = league.sample_snapshot(py_rng)
                                env_league_idx[i] = lidx
                            h_own[i].zero_()
                            h_opp[i].zero_()
                            prev_done[i] = True
                            need_reset[i] = False
                        # Refresh features for reset envs
                        own_obs_cur = arena.observations[env_idx, env_seat]
                        opp_obs_cur = arena.observations[env_idx, 1 - env_seat]
                        own_msk_cur = arena.masks[env_idx, env_seat]
                        feats_cur = ext.extract(own_obs_cur, own_msk_cur, opp_obs_cur)
                        prev_pot[r_indices] = feats_cur["potentials"][r_indices]

                    b_t = torch.from_numpy(feats_cur["board"])
                    e_t = torch.from_numpy(feats_cur["entities"])
                    eid_t = torch.from_numpy(feats_cur["entity_ids"])
                    em_t = torch.from_numpy(feats_cur["entity_mask"])
                    hf_t = torch.from_numpy(feats_cur["hand_feats"])
                    hid_t = torch.from_numpy(feats_cur["hand_ids"])
                    g_t = torch.from_numpy(feats_cur["globals"])
                    pr_t = torch.from_numpy(feats_cur["critic_priv"])
                    sm_t = torch.from_numpy(feats_cur["slot_mask"])
                    tm_t = torch.from_numpy(feats_cur["tile_masks"])

                    # Exact episode-level horizontal mirroring (100% on-policy & GRU-consistent!)
                    if env_mirror.any():
                        mi = torch.from_numpy(np.flatnonzero(env_mirror))
                        bm, emm, gm, tmm, _ = mirror_tensors_inplace(
                            b_t[mi], e_t[mi], em_t[mi], g_t[mi], tm_t[mi]
                        )
                        b_t = b_t.clone(); b_t[mi] = bm
                        e_t = e_t.clone(); e_t[mi] = emm
                        g_t = g_t.clone(); g_t[mi] = gm
                        tm_t = tm_t.clone(); tm_t[mi] = tmm

                    # Store current step inputs
                    buf_board[t].copy_(b_t)
                    buf_ent[t].copy_(e_t)
                    buf_eid[t].copy_(eid_t)
                    buf_em[t].copy_(em_t)
                    buf_hf[t].copy_(hf_t)
                    buf_hid[t].copy_(hid_t)
                    buf_glob[t].copy_(g_t)
                    buf_priv[t].copy_(pr_t)
                    buf_sm[t].copy_(sm_t)
                    buf_tm[t].copy_(tm_t)
                    buf_dones[t].copy_(torch.from_numpy(prev_done))

                    # Learner seat forward pass
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
                        env_act, card_ch, tile_ch, logp, val, next_h = model.act(
                            b_t, e_t, eid_t, em_t, hf_t, hid_t, g_t, sm_t, tm_t, h_own, pr_t,
                            deterministic=False, card_eps=cur_card_eps,
                        )
                    h_own = next_h
                    buf_card_act[t].copy_(card_ch)
                    buf_tile_act[t].copy_(tile_ch)
                    buf_logp[t].copy_(logp)
                    buf_val[t].copy_(val)
                    plays_in_rollout += int((card_ch > 0).sum().item())

                    arena.actions.fill(0)
                    own_act_np = env_act.numpy().copy()
                    # Unflip chosen tile column for mirrored episodes before sending to CRForge!
                    if env_mirror.any():
                        c_np = card_ch.numpy()
                        t_np = tile_ch.numpy()
                        for i in np.flatnonzero(env_mirror):
                            if c_np[i] > 0:
                                r_i = int(t_np[i]) // COLS
                                col_i = COLS - 1 - (int(t_np[i]) % COLS)
                                own_act_np[i] = 1 + (int(c_np[i]) - 1) * TILES + r_i * COLS + col_i
                    arena.actions[env_idx, env_seat] = own_act_np

                    # Opponent actions (batched by mode for speed!)
                    opp_msk_cur = arena.masks[env_idx, 1 - env_seat]

                    # Mode 0: Diverse StyledScriptedBots
                    m0 = np.flatnonzero(env_opp_mode == 0)
                    for i in m0:
                        os_i = 1 - int(env_seat[i])
                        arena.actions[i, os_i] = styled_bots[env_bot_style[i]](
                            arena.observations[i, os_i], arena.masks[i, os_i], env_bot_rngs[i]
                        )

                    # Mode 1: Current model self-play (batched!)
                    m1 = np.flatnonzero(env_opp_mode == 1)
                    if len(m1) > 0:
                        of1 = ext.extract(opp_obs_cur[m1], opp_msk_cur[m1], compute_priv=False, compute_potentials=False)
                        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
                            oa1, _, _, _, _, nho1 = model.act(
                                torch.from_numpy(of1["board"]),
                                torch.from_numpy(of1["entities"]),
                                torch.from_numpy(of1["entity_ids"]),
                                torch.from_numpy(of1["entity_mask"]),
                                torch.from_numpy(of1["hand_feats"]),
                                torch.from_numpy(of1["hand_ids"]),
                                torch.from_numpy(of1["globals"]),
                                torch.from_numpy(of1["slot_mask"]),
                                torch.from_numpy(of1["tile_masks"]),
                                h_opp[m1],
                                deterministic=False,
                            )
                        h_opp[m1] = nho1
                        arena.actions[m1, 1 - env_seat[m1]] = oa1.numpy()

                    # Mode 2: League snapshots (grouped by snapshot index!)
                    m2 = np.flatnonzero(env_opp_mode == 2)
                    if len(m2) > 0:
                        for lidx in np.unique(env_league_idx[m2]):
                            if lidx < 0 or lidx >= len(league.models):
                                continue
                            sub = m2[env_league_idx[m2] == lidx]
                            snap_model = league.models[int(lidx)][1]
                            ofs = ext.extract(opp_obs_cur[sub], opp_msk_cur[sub], compute_priv=False, compute_potentials=False)
                            with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
                                oas, _, _, _, _, nhos = snap_model.act(
                                    torch.from_numpy(ofs["board"]),
                                    torch.from_numpy(ofs["entities"]),
                                    torch.from_numpy(ofs["entity_ids"]),
                                    torch.from_numpy(ofs["entity_mask"]),
                                    torch.from_numpy(ofs["hand_feats"]),
                                    torch.from_numpy(ofs["hand_ids"]),
                                    torch.from_numpy(ofs["globals"]),
                                    torch.from_numpy(ofs["slot_mask"]),
                                    torch.from_numpy(ofs["tile_masks"]),
                                    h_opp[sub],
                                    deterministic=False,
                                    temperature=0.9,
                                )
                            h_opp[sub] = nhos
                            arena.actions[sub, 1 - env_seat[sub]] = oas.numpy()

                    # Step all N battles in parallel JVM!
                    arena.step()
                    total_decisions += N

                    # Read next observations & compute rewards
                    own_obs_next = arena.observations[env_idx, env_seat]
                    opp_obs_next = arena.observations[env_idx, 1 - env_seat]
                    own_msk_next = arena.masks[env_idx, env_seat]
                    feats_next = ext.extract(own_obs_next, own_msk_next, opp_obs_next)
                    cur_pot = feats_next["potentials"]

                    # Potential-based step rewards: gamma * Phi(s') - Phi(s)
                    rew = (
                        args.tower_shaping * (args.gamma * cur_pot[:, 0] - prev_pot[:, 0])
                        + econ_w * (args.gamma * cur_pot[:, 1] - prev_pot[:, 1])
                        - leak_pen * cur_pot[:, 2]
                    )
                    valid = np.ones(N, dtype=bool)
                    dones_now = np.asarray(arena.dones, dtype=bool).copy()

                    for i in np.flatnonzero(dones_now):
                        info = arena.info(int(i))
                        need_reset[i] = True
                        if info["fault"] or info["illegal_0"] or info["illegal_1"] or info["truncated"]:
                            # Fault/truncated episode: exclude corrupted terminal signal
                            rew[i] = 0.0
                            valid[i] = False
                            continue
                        ep_completed += 1
                        seat = int(env_seat[i])
                        view = own_obs_next[i]
                        tick = int(s.field(view, "tick"))
                        own_cr = int(s.field(view, "crowns"))
                        ene_cr = int(s.field(view, "crowns_enemy"))
                        rem_frac = max(0.0, (6000.0 - tick) / 6000.0)

                        # Terminal potential = 0 at absorbing state, plus dominant match result reward
                        if info["winner"] == seat:
                            term_r = 3.0 + 0.25 * (own_cr - ene_cr) + 0.25 * rem_frac
                            wscore = 1.0
                        elif info["winner"] == s.winner_draw:
                            term_r = -0.40
                            wscore = 0.5
                        else:
                            term_r = -3.0 - 0.25 * (ene_cr - own_cr)
                            wscore = 0.0
                        rew[i] = (
                            term_r
                            - args.tower_shaping * prev_pot[i, 0]
                            - econ_w * prev_pot[i, 1]
                        )

                        recent_wr.append(wscore)
                        recent_ep_sec.append(tick / 20.0)
                        if env_own_is_hog[i]:
                            recent_hog_wr.append(wscore)
                            tracker.record(env_opp_deck_name[i], wscore)
                        if env_opp_mode[i] == 2 and env_league_idx[i] >= 0:
                            league.record(int(env_league_idx[i]), wscore)

                    buf_rew[t].copy_(torch.from_numpy(rew.astype(np.float32)))
                    buf_valid[t].copy_(torch.from_numpy(valid))
                    valid_in_rollout += int(valid.sum())

                    prev_done = dones_now
                    prev_pot = cur_pot.copy()
                    feats_cur = feats_next
                    own_obs_cur = own_obs_next
                    opp_obs_cur = opp_obs_next

                # Bootstrap final value for GAE (matching mirrored frame!)
                b_end = torch.from_numpy(feats_cur["board"])
                e_end = torch.from_numpy(feats_cur["entities"])
                em_end = torch.from_numpy(feats_cur["entity_mask"])
                g_end = torch.from_numpy(feats_cur["globals"])
                tm_end = torch.from_numpy(feats_cur["tile_masks"])
                if env_mirror.any():
                    mi = torch.from_numpy(np.flatnonzero(env_mirror))
                    bm, emm, gm, tmm, _ = mirror_tensors_inplace(
                        b_end[mi], e_end[mi], em_end[mi], g_end[mi], tm_end[mi]
                    )
                    b_end = b_end.clone(); b_end[mi] = bm
                    e_end = e_end.clone(); e_end[mi] = emm
                    g_end = g_end.clone(); g_end[mi] = gm
                    tm_end = tm_end.clone(); tm_end[mi] = tmm
                with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
                    _, _, _, _, next_val, _ = model.act(
                        b_end,
                        e_end,
                        torch.from_numpy(feats_cur["entity_ids"]),
                        em_end,
                        torch.from_numpy(feats_cur["hand_feats"]),
                        torch.from_numpy(feats_cur["hand_ids"]),
                        g_end,
                        torch.from_numpy(feats_cur["slot_mask"]),
                        tm_end,
                        h_own,
                        torch.from_numpy(feats_cur["critic_priv"]),
                        deterministic=True,
                    )

            # -------- 2. GAE ADVANTAGE COMPUTATION --------
            advantages = torch.zeros((T, N), dtype=torch.float32)
            last_gae = torch.zeros(N, dtype=torch.float32)
            next_nonterm = torch.from_numpy((~np.asarray(prev_done, dtype=bool)).astype(np.float32))
            for t in reversed(range(T)):
                if t == T - 1:
                    nt = next_nonterm
                    nv = next_val
                else:
                    nt = (~buf_dones[t + 1]).float()
                    nv = buf_val[t + 1]
                delta = buf_rew[t] + args.gamma * nv * nt - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * nt * last_gae
                advantages[t] = last_gae
            returns = advantages + buf_val

            # Normalize advantages over valid steps
            v_mask = buf_valid
            adv_valid = advantages[v_mask]
            adv_mean = adv_valid.mean()
            adv_std = adv_valid.std().clamp_min(1e-6)
            norm_adv = (advantages - adv_mean) / adv_std

            # -------- 3. RECURRENT PPO MINIBATCH UPDATES (WITH MIRROR AUGMENTATION) --------
            model.train()
            mb_envs = max(1, N // args.minibatches)
            pg_losses, vf_losses, vfair_losses, c_ents, t_ents, kls = [], [], [], [], [], []
            stop_early = False

            for epoch in range(args.epochs):
                if stop_early:
                    break
                perm = torch.randperm(N)
                for start_i in range(0, N, mb_envs):
                    idx = perm[start_i : start_i + mb_envs]
                    mb_b = buf_board[:, idx]
                    mb_e = buf_ent[:, idx]
                    mb_eid = buf_eid[:, idx]
                    mb_em = buf_em[:, idx]
                    mb_hf = buf_hf[:, idx]
                    mb_hid = buf_hid[:, idx]
                    mb_g = buf_glob[:, idx]
                    mb_pr = buf_priv[:, idx]
                    mb_sm = buf_sm[:, idx]
                    mb_tm = buf_tm[:, idx]
                    mb_d = buf_dones[:, idx]
                    mb_h0 = h_rollout_init[idx]
                    mb_ca = buf_card_act[:, idx]
                    mb_ta = buf_tile_act[:, idx]
                    mb_old_lp = buf_logp[:, idx]
                    mb_adv = norm_adv[:, idx]
                    mb_ret = returns[:, idx]
                    mb_old_v = buf_val[:, idx]
                    mb_val_m = buf_valid[:, idx]

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
                        new_lp, c_ent, t_ent, v_tot, v_fair = model.evaluate_sequence(
                            mb_b, mb_e, mb_eid, mb_em, mb_hf, mb_hid, mb_g,
                            mb_sm, mb_tm, mb_d, mb_h0, mb_ca, mb_ta, mb_pr,
                            card_eps=cur_card_eps,
                        )
                        vm = mb_val_m.float()
                        denom = vm.sum().clamp_min(1.0)

                        log_ratio = (new_lp - mb_old_lp).clamp(-10.0, 10.0)
                        ratio = log_ratio.exp()
                        surr1 = ratio * mb_adv
                        surr2 = ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * mb_adv
                        pg_loss = -(torch.minimum(surr1, surr2) * vm).sum() / denom

                        # Clipped value loss (both privileged CTDE critic & FAIR auxiliary critic)
                        v_clip = mb_old_v + (v_tot - mb_old_v).clamp(-args.v_clip, args.v_clip)
                        vf_loss1 = (v_tot - mb_ret).pow(2)
                        vf_loss2 = (v_clip - mb_ret).pow(2)
                        vf_loss = 0.5 * (torch.maximum(vf_loss1, vf_loss2) * vm).sum() / denom
                        vfair_loss = 0.5 * ((v_fair - mb_ret).pow(2) * vm).sum() / denom

                        # Decoupled unbiased entropy:
                        # Card/wait entropy ONLY on active steps where >=1 card is legal!
                        active_m = (mb_sm[:, :, 1:].any(dim=-1) & mb_val_m).float()
                        mean_c_ent = (c_ent * active_m).sum() / active_m.sum().clamp_min(1.0)
                        play_m = ((mb_ca > 0) & mb_val_m).float()
                        mean_t_ent = (t_ent * play_m).sum() / play_m.sum().clamp_min(1.0)

                        loss = (
                            pg_loss
                            + args.vf_coef * vf_loss
                            + 0.25 * args.vf_coef * vfair_loss
                            - cur_ent_card * mean_c_ent
                            - cur_ent_tile * mean_t_ent
                        )

                    if args.sym_kl > 0.0 and mb_b.shape[1] >= 2:
                        with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
                            sb, se, seid, sem = mb_b[:, :2], mb_e[:, :2], mb_eid[:, :2], mb_em[:, :2]
                            shf, shid, sg = mb_hf[:, :2], mb_hid[:, :2], mb_g[:, :2]
                            ssm, stm, sd, sh0 = mb_sm[:, :2], mb_tm[:, :2], mb_d[:, :2], mb_h0[:2]
                            sca, sta = mb_ca[:, :2], mb_ta[:, :2]
                            sbm, sem_f, sgm, stmm, stam = mirror_tensors_inplace(sb, se, sem, sg, stm, sta)
                            lp_m, _, _, _, _ = model.evaluate_sequence(
                                sbm, sem_f, seid, sem, shf, shid, sgm,
                                ssm, stmm, sd, sh0, sca, stam, None, card_eps=cur_card_eps,
                            )
                            sym_vm = mb_val_m[:, :2].float()
                            sym_loss = 0.5 * ((lp_m - new_lp[:, :2].detach()).pow(2) * sym_vm).sum() / sym_vm.sum().clamp_min(1.0)
                            loss = loss + args.sym_kl * sym_loss
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()

                    with torch.no_grad():
                        approx_kl = (((ratio - 1.0) - log_ratio) * vm).sum() / denom
                    pg_losses.append(pg_loss.item())
                    vf_losses.append(vf_loss.item())
                    vfair_losses.append(vfair_loss.item())
                    c_ents.append(mean_c_ent.item())
                    t_ents.append(mean_t_ent.item())
                    kls.append(approx_kl.item())
                    if args.target_kl > 0.0 and approx_kl.item() > args.target_kl:
                        stop_early = True
                        break

            elapsed = time.time() - train_start
            dps = (total_decisions - run_start_decisions) / max(1e-3, elapsed)
            tr_wr = float(np.mean(recent_wr)) if recent_wr else 0.0
            hg_wr = float(np.mean(recent_hog_wr)) if recent_hog_wr else 0.0
            ep_s = float(np.mean(recent_ep_sec)) if recent_ep_sec else 0.0
            play_r = plays_in_rollout / max(1, valid_in_rollout)

            # Periodic League Snapshot
            if args.stage in ("league", "polish") and update % args.snapshot_every == 0:
                league.add_snapshot(f"u{update}", model)
                print(f"  [League] Added snapshot u{update} (pool={len(league.models)})", flush=True)

            # Periodic Evaluation on 16-Deck Benchmark + 8-Deck Unseen Holdout
            b16_wr = float("nan")
            h8_wr = float("nan")
            if update % args.eval_every == 0 or update == start_update + args.updates:
                res16 = evaluate_suite(
                    model, arena, ext, BENCHMARK_16_DECKS,
                    groups=args.eval_groups, start_seed=17_493_000,
                    opponent_bot=styled_bots["standard"], use_bf16=args.bf16,
                )
                res8 = evaluate_suite(
                    model, arena, ext, HOLDOUT_8_DECKS,
                    groups=args.eval_groups, start_seed=18_493_000,
                    opponent_bot=styled_bots["standard"], use_bf16=args.bf16,
                )
                b16_wr = res16["win_rate"]
                h8_wr = res8["win_rate"]
                print(
                    f"\n>>> EVAL u={update} dec={total_decisions:,} | "
                    f"BENCH16={res16['wins']}/{res16['games']} ({b16_wr*100:.1f}%, draws={res16['draws']}) | "
                    f"HOLDOUT8={res8['wins']}/{res8['games']} ({h8_wr*100:.1f}%, draws={res8['draws']}) | "
                    f"plays={res16['card_plays']}",
                    flush=True,
                )
                # Print weakest 5 decks on bench16
                weak5 = sorted(res16["decks"].items(), key=lambda kv: kv[1]["win_rate"])[:6]
                print("    Weakest bench16:", [(k, f"{v['wins']}/{v['games']}") for k, v in weak5], flush=True)
                print("    Hardest PFSP   :", tracker.hardest(5), flush=True)

                combined = 0.65 * b16_wr + 0.35 * h8_wr
                meta = {
                    "update": update, "decisions": total_decisions, "stage": args.stage,
                    "bench16_wr": b16_wr, "holdout8_wr": h8_wr, "combined_wr": combined,
                    "best_bench16": max(best_bench16, combined),
                }
                save_checkpoint(ckpt_dir / "latest.pt", model, optimizer, catalog, meta)
                save_checkpoint(ckpt_dir / f"u{update:05d}.pt", model, optimizer, catalog, meta)
                if combined >= best_bench16:
                    best_bench16 = combined
                    meta["best_bench16"] = best_bench16
                    save_checkpoint(ckpt_dir / "best.pt", model, optimizer, catalog, meta)
                    print(f"    *** NEW BEST CHECKPOINT: bench16={b16_wr*100:.1f}% holdout8={h8_wr*100:.1f}% (comb={combined*100:.1f}%) ***\n", flush=True)

                # Reset training envs cleanly after evaluation reused the arena
                reset_all_envs()
                own_obs_cur = arena.observations[env_idx, env_seat]
                opp_obs_cur = arena.observations[env_idx, 1 - env_seat]
                own_msk_cur = arena.masks[env_idx, env_seat]
                feats_cur = ext.extract(own_obs_cur, own_msk_cur, opp_obs_cur)
                prev_pot = feats_cur["potentials"].copy()

            if update % args.log_every == 0 or not math.isnan(b16_wr):
                print(
                    f"u={update:4d} dec={total_decisions:8d} {dps:5.0f}/s lr={cur_lr:.1e} "
                    f"ep={ep_completed:2d} wr={tr_wr*100:4.1f}% hog={hg_wr*100:4.1f}% "
                    f"len={ep_s:5.1f}s play={play_r*100:4.1f}% "
                    f"pg={np.mean(pg_losses):+.3f} vf={np.mean(vf_losses):.3f} "
                    f"ce={np.mean(c_ents):.2f} te={np.mean(t_ents):.2f} kl={np.mean(kls):.4f}",
                    flush=True,
                )
                writer.writerow([
                    update, total_decisions, round(elapsed, 1), round(dps, 1), args.stage, f"{cur_lr:.6g}",
                    ep_completed, round(tr_wr, 4), round(hg_wr, 4), round(ep_s, 1), round(play_r, 4),
                    round(float(np.mean(pg_losses)), 5), round(float(np.mean(vf_losses)), 5),
                    round(float(np.mean(vfair_losses)), 5), round(float(np.mean(c_ents)), 4),
                    round(float(np.mean(t_ents)), 4), round(float(np.mean(kls)), 5),
                    "" if math.isnan(b16_wr) else round(b16_wr, 4),
                    "" if math.isnan(h8_wr) else round(h8_wr, 4),
                ])
                csv_file.flush()

        # Always save final latest checkpoint
        save_checkpoint(
            ckpt_dir / "latest.pt", model, optimizer, catalog,
            {"update": update, "decisions": total_decisions, "stage": args.stage, "best_bench16": best_bench16},
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train RoyaleNet Clash Royale AI from scratch on CRForge.")
    p.add_argument("--install", default="crforge/env/build/install/env")
    p.add_argument("--tables", default="/home/bench/.crforge/tables/16.635.8")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--stage", choices=("bootcamp", "league", "polish"), default="bootcamp")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--reset-optimizer", action="store_true")
    p.add_argument("--league-dir", type=Path, default=None)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--updates", type=int, default=100_000)
    p.add_argument("--minutes", type=float, default=60.0)
    p.add_argument("--hog-ratio", type=float, default=0.85)
    p.add_argument("--easy-ratio", type=float, default=0.0, help="Fraction of scripted envs using slower curriculum_easy bot")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-min", type=float, default=5e-5)
    p.add_argument("--lr-decay-updates", type=int, default=1000)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--v-clip", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-card", type=float, default=0.018)
    p.add_argument("--ent-card-end", type=float, default=-1.0)
    p.add_argument("--ent-tile", type=float, default=0.006)
    p.add_argument("--ent-tile-end", type=float, default=-1.0)
    p.add_argument("--sym-kl", type=float, default=0.0, help="Horizontal mirror symmetry regularizer weight")
    p.add_argument("--card-eps", type=float, default=0.0, help="Uniform legal-slot exploration floor during training")
    p.add_argument("--card-eps-end", type=float, default=-1.0, help="Final annealed card_eps (<0 keeps constant --card-eps)")
    p.add_argument("--pfsp-power", type=float, default=2.5, help="PFSP hardness exponent for opponent deck sampling")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--tower-shaping", type=float, default=0.80)
    p.add_argument("--econ-shaping", type=float, default=0.12)
    p.add_argument("--leak-penalty", type=float, default=0.012)
    p.add_argument("--mirror-aug", action="store_true", default=True)
    p.add_argument("--no-mirror-aug", dest="mirror_aug", action="store_false")
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-groups", type=int, default=4, help="4 groups x 2 seats = 8 games/deck (128 bench16 games)")
    p.add_argument("--rotate-every", type=int, default=12, help="Rotate decks/PFSP matchups across all envs every K updates")
    p.add_argument("--snapshot-every", type=int, default=60)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
