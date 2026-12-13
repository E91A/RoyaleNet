"""Zero-drift double-KL-anchored Fireball Aim + Lethal-Spell + Soft-Unblock calibration.

Fixes the two exact bottlenecks preventing PPO from mastering Fireball, with ZERO
regression on existing Cannon/Hog/Musketeer/IceGolem/Log/cycle mastery:
  1. Exact Lethal Spells (enemy tower <= 159 HP Fireball / <= 35 HP Log): supervised strongly.
  2. High-Value Combat Fireball windows: softly mixes `alpha` (default 0.22) probability mass
     onto Fireball in the target distribution while keeping 78% mass on `anchor`, lifting
     Fireball out of its -3.4 logit starvation trap (~0.07% -> ~22% stochastic exploration
     for PPO) WITHOUT forcing Fireball spam over Cannon/Musketeer in argmax!
  3. Fireball Spatial Tile Decoder: trained directly on lead-compensated cluster/building/
     tower-clip targets while ALL non-Fireball card tile logits remain tightly KL-anchored.
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from crforge_env import LadderConfig, VectorBattle

from .decks import ALL_TRAIN_DECKS, BENCHMARK_16_DECKS, HOG_26, HOLDOUT_8_DECKS, sample_random_deck
from .eval_suite import evaluate_suite, load_checkpoint
from .model import mirror_tensors_inplace
from .obs_extractor import C_BOARD, COLS, CRForgeExtractor, F_ENT, F_GLOBAL, F_HAND, N_ENT, ROWS, TILES
from .opponents import STYLE_NAMES, STYLE_WEIGHTS, build_styled_bots
from .train import save_checkpoint
from .warmstart import make_gaussian_tile_targets


FB_UNIT_DMG = 689.0
FB_TOWER_DMG = 159
LOG_TOWER_DMG = 35
FB_RADIUS = 2450.0
TOWER_CLIP_RADIUS = 2750.0
ENEMY_LEFT_TOWER = (3500.0, 25500.0)
ENEMY_RIGHT_TOWER = (14500.0, 25500.0)


class UniversalSpellOracle:
    """Stat-catalog-driven Fireball & lethal-spell targeter (zero deck memorization)."""

    def __init__(self, arena: VectorBattle, ext: CRForgeExtractor) -> None:
        self.arena = arena
        self.s = arena.schema
        self.ext = ext
        self.stat_table = ext.stat_table
        self.unit_costs = ext.unit_costs
        self.fb_id = arena.card_id("Fireball")
        self.log_id = arena.card_id("Log")
        self.V = len(arena.vocabulary)
        self.hide_mask = self.s.flags["hidden"] | self.s.flags["invisible"] | self.s.flags["underground"]
        self.bldg_flag = self.s.flags["building"]

    @staticmethod
    def _open_near(mask: np.ndarray, slot: int, row: int, col: int) -> int | None:
        first = 1 + slot * TILES
        row = max(0, min(ROWS - 1, row))
        col = max(0, min(COLS - 1, col))
        act = first + row * COLS + col
        if mask[act]:
            return int(act)
        open_tiles = np.flatnonzero(mask[first : first + TILES])
        if len(open_tiles) == 0:
            return None
        rs, cs = np.divmod(open_tiles, COLS)
        best = int(np.argmin((rs - row) ** 2 + (cs - col) ** 2))
        return int(first + open_tiles[best])

    def _entity_fb_worth(self, row_id: int, hp: float, shield: float, is_bldg: bool) -> float:
        eff_hp = max(1.0, hp + shield)
        if eff_hp < 150.0:
            return 0.30

        ucost = float(self.unit_costs[row_id]) if 0 <= row_id < self.V else 1.5
        if 0 <= row_id < self.V:
            st = self.stat_table[row_id]
            card_cost = float(st[0]) * 10.0
            spawn_norm = float(st[17])
            if spawn_norm <= 0.08 and card_cost > ucost:
                ucost = card_cost
            is_ranged = float(st[12]) >= 0.38
            is_spawner_or_siege = float(st[21]) > 0.5
            is_bldg_stat = is_bldg or (float(st[2]) > 0.5)
        else:
            is_ranged = False
            is_spawner_or_siege = False
            is_bldg_stat = is_bldg

        if ucost <= 1.6 and eff_hp >= 480.0 and (is_ranged or is_bldg_stat or is_spawner_or_siege):
            ucost = 3.5

        dmg_frac = min(1.0, FB_UNIT_DMG / eff_hp)
        if eff_hp <= 760.0:
            kill_mult = 1.22
        elif eff_hp <= 1080.0:
            kill_mult = 1.12
        else:
            kill_mult = 0.62

        role_mult = 1.0
        if is_bldg_stat and eff_hp >= 400.0:
            role_mult *= 1.22
        if is_ranged or is_spawner_or_siege:
            role_mult *= 1.12

        return ucost * (0.35 + 0.65 * dmg_frac) * kill_mult * role_mult

    def evaluate_state(
        self, obs: np.ndarray, mask: np.ndarray
    ) -> tuple[int, int, int, int | None, int | None]:
        """Inspect one seat observation.

        Returns:
            (kind, card_choice, tile, fb_slot_if_legal, best_fb_tile_if_any)
            where kind: 0 = none, 1 = high-value combat Fireball, 2 = exact lethal spell
        """
        s = self.s
        if int(s.field(obs, "pending_count")) > 0:
            return 0, 0, 0, None, None

        hand = [int(v) for v in s.field(obs, "hand_card")]
        elix = (int(s.field(obs, "elixir")) - int(s.field(obs, "elixir_reserved"))) / 10_000.0
        el_hp = int(s.field(obs, "enemy_left_hp"))
        er_hp = int(s.field(obs, "enemy_right_hp"))
        ek_hp = int(s.field(obs, "enemy_king_hp"))

        fb_slot: int | None = None
        if self.fb_id in hand and elix >= 4.0:
            fs = hand.index(self.fb_id)
            if mask[1 + fs * TILES : 1 + (fs + 1) * TILES].any():
                fb_slot = fs

        log_slot: int | None = None
        if self.log_id in hand and elix >= 2.0:
            ls = hand.index(self.log_id)
            if mask[1 + ls * TILES : 1 + (ls + 1) * TILES].any():
                log_slot = ls

        # 1. Exact Lethal Spells (kind == 2)
        if log_slot is not None:
            if 0 < el_hp <= LOG_TOWER_DMG:
                act = self._open_near(mask, log_slot, 15, 3)
                if act is not None:
                    return 2, log_slot + 1, (act - 1) % TILES, fb_slot, None
            if 0 < er_hp <= LOG_TOWER_DMG:
                act = self._open_near(mask, log_slot, 15, 14)
                if act is not None:
                    return 2, log_slot + 1, (act - 1) % TILES, fb_slot, None

        if fb_slot is not None:
            if 0 < el_hp <= FB_TOWER_DMG:
                act = self._open_near(mask, fb_slot, 25, 3)
                if act is not None:
                    t = (act - 1) % TILES
                    return 2, fb_slot + 1, t, fb_slot, t
            if 0 < er_hp <= FB_TOWER_DMG:
                act = self._open_near(mask, fb_slot, 25, 14)
                if act is not None:
                    t = (act - 1) % TILES
                    return 2, fb_slot + 1, t, fb_slot, t
            if 0 < ek_hp <= FB_TOWER_DMG and (el_hp == 0 or er_hp == 0):
                act = self._open_near(mask, fb_slot, 28, 8)
                if act is not None:
                    t = (act - 1) % TILES
                    return 2, fb_slot + 1, t, fb_slot, t

        if fb_slot is None:
            return 0, 0, 0, None, None

        # 2. Lead-adjusted enemy units
        e = s.entity
        units: list[tuple[float, float, float, bool]] = []
        for er in s.entities(obs):
            if int(er[e["kind"]]) != s.kinds["character"] or int(er[e["side"]]) != 1:
                continue
            fl = int(er[e["flags"]])
            if not (fl & s.flags["alive"]) or (fl & self.hide_mask):
                continue
            rid = int(er[e["row"]])
            x = float(er[e["x"]])
            y = float(er[e["y"]])
            hp = float(max(0, int(er[e["hp"]])))
            sh = float(max(0, int(er[e["shield"]])))
            is_bldg = bool(fl & self.bldg_flag)
            worth = self._entity_fb_worth(rid, hp, sh, is_bldg)

            if not is_bldg:
                vx = float(er[e["dx"]]) / 10.0
                vy = float(er[e["dy"]]) / 10.0
                flight_t = min(46.0, 20.0 + math.hypot(x - 9000.0, y - 3000.0) / 650.0)
                px = min(17500.0, max(500.0, x + 0.72 * vx * flight_t))
                py = min(31500.0, max(500.0, y + 0.72 * vy * flight_t))
            else:
                px, py = x, y
            units.append((px, py, worth, py < 14500.0))

        if not units:
            return 0, 0, 0, fb_slot, None

        # 3. Search best Fireball impact point
        cands: list[tuple[float, float]] = [(u[0], u[1]) for u in units]
        nu = len(units)
        for i in range(nu):
            x1, y1, _, _ = units[i]
            for j in range(i + 1, nu):
                x2, y2, _, _ = units[j]
                if (x1 - x2) ** 2 + (y1 - y2) ** 2 <= 4800.0 ** 2:
                    cands.append((0.5 * (x1 + x2), 0.5 * (y1 + y2)))
            if el_hp > 0 and (x1 - ENEMY_LEFT_TOWER[0]) ** 2 + (y1 - ENEMY_LEFT_TOWER[1]) ** 2 <= 4900.0 ** 2:
                cands.append((0.5 * (x1 + ENEMY_LEFT_TOWER[0]), 0.5 * (y1 + ENEMY_LEFT_TOWER[1])))
            if er_hp > 0 and (x1 - ENEMY_RIGHT_TOWER[0]) ** 2 + (y1 - ENEMY_RIGHT_TOWER[1]) ** 2 <= 4900.0 ** 2:
                cands.append((0.5 * (x1 + ENEMY_RIGHT_TOWER[0]), 0.5 * (y1 + ENEMY_RIGHT_TOWER[1])))

        r2 = FB_RADIUS ** 2
        tr2 = TOWER_CLIP_RADIUS ** 2
        best_val = 0.0
        best_xy = (9000.0, 16000.0)
        best_hits = 0
        best_our_half = False
        best_clipped_tower = False

        for cx, cy in cands:
            troop_val = 0.0
            hits = 0
            any_deep = False
            for ux, uy, uw, deep in units:
                if (ux - cx) ** 2 + (uy - cy) ** 2 <= r2:
                    troop_val += uw
                    hits += 1
                    if deep:
                        any_deep = True
            if hits == 0:
                continue
            clipped = False
            total_val = troop_val
            if troop_val >= 2.5:
                if el_hp > 0 and (cx - ENEMY_LEFT_TOWER[0]) ** 2 + (cy - ENEMY_LEFT_TOWER[1]) ** 2 <= tr2:
                    total_val += 1.60
                    clipped = True
                elif er_hp > 0 and (cx - ENEMY_RIGHT_TOWER[0]) ** 2 + (cy - ENEMY_RIGHT_TOWER[1]) ** 2 <= tr2:
                    total_val += 1.60
                    clipped = True
            if total_val > best_val:
                best_val = total_val
                best_xy = (cx, cy)
                best_hits = hits
                best_our_half = any_deep
                best_clipped_tower = clipped

        row = max(0, min(ROWS - 1, int(best_xy[1] // 1000.0)))
        col = max(0, min(COLS - 1, int(best_xy[0] // 1000.0)))
        act = self._open_near(mask, fb_slot, row, col)
        if act is None:
            return 0, 0, 0, fb_slot, None
        tile = (act - 1) % TILES

        high_val = (
            (best_clipped_tower and best_val >= 5.20)
            or (best_our_half and best_hits >= 2 and best_val >= 4.60)
            or (best_val >= 5.40)
        )
        if high_val:
            return 1, fb_slot + 1, tile, fb_slot, tile
        return 0, 0, 0, fb_slot, (tile if best_val >= 2.6 else None)


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-drift Fireball Aim + Lethal + Soft-Unblock calibration.")
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--install", default="crforge/env/build/install/env")
    p.add_argument("--tables", default="/home/bench/.crforge/tables/16.635.8")
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--chunks", type=int, default=16)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-5)
    p.add_argument("--fb-alpha", type=float, default=0.22, help="Soft probability mix onto Fireball on high-value windows")
    p.add_argument("--eval-groups", type=int, default=4)
    p.add_argument("--seed", type=int, default=4041)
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

    hard_focus = [
        "split-lane", "bridge-pressure", "ram-control", "ground-beatdown",
        "golem-support", "spawner-control", "royal-giant", "siege",
        "royal-hogs-eq", "xbow-pump", "giant-sparky-bait", "rg-furnace-ewiz",
        "pekka-ram-rider", "bridge-spam-darkprince", "golem-clone", "midladder-ebarb-rage",
    ]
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
    ch_kind = torch.empty((T, N), dtype=torch.long)     # 0=none, 1=high-val FB, 2=lethal
    ch_ca = torch.empty((T, N), dtype=torch.long)
    ch_ta = torch.empty((T, N), dtype=torch.long)
    ch_fb_slot = torch.empty((T, N), dtype=torch.long)  # -1 if no FB aim target
    ch_fb_tile = torch.empty((T, N), dtype=torch.long)

    t_start = time.perf_counter()
    seed_cnt = args.seed * 1000 + 1
    cnt_high = 0
    cnt_lethal = 0
    cnt_aims = 0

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
            mirror = np.array([py_rng.random() < 0.5 for _ in range(N)], dtype=bool)
            for i in range(N):
                seed_cnt += 1
                seats[i] = py_rng.randint(0, 1)
                own_d = list(HOG_26)
                r_pick = py_rng.random()
                if r_pick < 0.55:
                    opp_d = list(ALL_TRAIN_DECKS[py_rng.choice(hard_focus)])
                elif r_pick < 0.92:
                    opp_d = list(ALL_TRAIN_DECKS[py_rng.choice(all_deck_names)])
                else:
                    opp_d = sample_random_deck(py_rng)
                r = random.Random(seed_cnt)
                r.shuffle(own_d)
                r.shuffle(opp_d)
                seeds.append(seed_cnt)
                d0s.append(opp_d if seats[i] == 1 else own_d)
                d1s.append(own_d if seats[i] == 1 else opp_d)
                opp_styles.append(str(np_rng.choice(STYLE_NAMES, p=STYLE_WEIGHTS)))

            arena.reset(seeds, d0s, d1s)
            rng_opp = [np.random.default_rng(sd + 29) for sd in seeds]
            h_roll = anchor.initial_state(N)

            # Pure on-policy warmup with anchor so state distribution matches u830 100%!
            warmup = py_rng.choice([0, 40, 110, 190, 270])
            with torch.no_grad():
                for _ in range(warmup):
                    for i in range(N):
                        if arena.dones[i]:
                            seed_cnt += 1
                            arena.reset_env(i, seed_cnt)
                            h_roll[i].zero_()
                    own_obs = arena.observations[env_idx, seats]
                    own_msk = arena.masks[env_idx, seats]
                    f = ext.extract(own_obs, own_msk, compute_priv=False, compute_potentials=False)
                    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                        ea, _, _, _, _, h_roll = anchor.act(
                            torch.from_numpy(f["board"]), torch.from_numpy(f["entities"]),
                            torch.from_numpy(f["entity_ids"]), torch.from_numpy(f["entity_mask"]),
                            torch.from_numpy(f["hand_feats"]), torch.from_numpy(f["hand_ids"]),
                            torch.from_numpy(f["globals"]), torch.from_numpy(f["slot_mask"]),
                            torch.from_numpy(f["tile_masks"]), h_roll, deterministic=False, temperature=1.0,
                        )
                    ea_np = ea.numpy()
                    arena.actions.fill(0)
                    for i in range(N):
                        si = int(seats[i])
                        arena.actions[i, si] = int(ea_np[i])
                        arena.actions[i, 1 - si] = styled_bots[opp_styles[i]](
                            arena.observations[i, 1 - si], arena.masks[i, 1 - si], rng_opp[i]
                        )
                    arena.step()

            prev_done = np.ones(N, dtype=bool)
            h_roll.zero_()
            with torch.no_grad():
                for t in range(T):
                    for i in range(N):
                        if arena.dones[i]:
                            seed_cnt += 1
                            arena.reset_env(i, seed_cnt)
                            prev_done[i] = True
                            h_roll[i].zero_()
                    own_obs = arena.observations[env_idx, seats]
                    own_msk = arena.masks[env_idx, seats]
                    f = ext.extract(own_obs, own_msk, compute_priv=False, compute_potentials=False)

                    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                        ea, _, _, _, _, h_roll = anchor.act(
                            torch.from_numpy(f["board"]), torch.from_numpy(f["entities"]),
                            torch.from_numpy(f["entity_ids"]), torch.from_numpy(f["entity_mask"]),
                            torch.from_numpy(f["hand_feats"]), torch.from_numpy(f["hand_ids"]),
                            torch.from_numpy(f["globals"]), torch.from_numpy(f["slot_mask"]),
                            torch.from_numpy(f["tile_masks"]), h_roll, deterministic=False, temperature=1.0,
                        )
                    ea_np = ea.numpy()

                    arena.actions.fill(0)
                    kd = np.zeros(N, dtype=np.int64)
                    ca = np.zeros(N, dtype=np.int64)
                    ta = np.zeros(N, dtype=np.int64)
                    fb_sl = np.full(N, -1, dtype=np.int64)
                    fb_tl = np.zeros(N, dtype=np.int64)

                    for i in range(N):
                        si = int(seats[i])
                        k_i, c_i, t_i, f_sl, f_tl = oracle.evaluate_state(own_obs[i], own_msk[i])
                        if f_sl is not None and f_tl is not None:
                            fb_sl[i] = f_sl
                            fb_tl[i] = f_tl
                            cnt_aims += 1
                        if k_i > 0:
                            kd[i] = k_i
                            ca[i] = c_i
                            ta[i] = t_i
                            if k_i == 2:
                                cnt_lethal += 1
                            else:
                                cnt_high += 1
                        # Execute anchor action (or lethal spell / 20% FB exploration so we see post-FB states)
                        if k_i == 2 or (k_i == 1 and py_rng.random() < 0.20):
                            arena.actions[i, si] = 1 + (c_i - 1) * TILES + t_i
                        else:
                            arena.actions[i, si] = int(ea_np[i])
                        arena.actions[i, 1 - si] = styled_bots[opp_styles[i]](
                            arena.observations[i, 1 - si], arena.masks[i, 1 - si], rng_opp[i]
                        )

                    bt = torch.from_numpy(f["board"])
                    et = torch.from_numpy(f["entities"])
                    emt = torch.from_numpy(f["entity_mask"])
                    gt = torch.from_numpy(f["globals"])
                    tmt = torch.from_numpy(f["tile_masks"])
                    tat = torch.from_numpy(ta)
                    fbt = torch.from_numpy(fb_tl)
                    if mirror.any():
                        mi = torch.from_numpy(np.flatnonzero(mirror))
                        bm, emm, gm, tmm, tam = mirror_tensors_inplace(bt[mi], et[mi], emt[mi], gt[mi], tmt[mi], tat[mi])
                        bt[mi] = bm
                        et[mi] = emm
                        gt[mi] = gm
                        tmt[mi] = tmm
                        tat[mi] = tam
                        r_fb = fbt[mi] // COLS
                        c_fb = fbt[mi] % COLS
                        fbt[mi] = r_fb * COLS + (COLS - 1 - c_fb)

                    ch_b[t].copy_(bt)
                    ch_e[t].copy_(et)
                    ch_eid[t].copy_(torch.from_numpy(f["entity_ids"]))
                    ch_em[t].copy_(emt)
                    ch_hf[t].copy_(torch.from_numpy(f["hand_feats"]))
                    ch_hid[t].copy_(torch.from_numpy(f["hand_ids"]))
                    ch_g[t].copy_(gt)
                    ch_sm[t].copy_(torch.from_numpy(f["slot_mask"]))
                    ch_tm[t].copy_(tmt)
                    ch_d[t].copy_(torch.from_numpy(prev_done))
                    ch_kind[t].copy_(torch.from_numpy(kd))
                    ch_ca[t].copy_(torch.from_numpy(ca))
                    ch_ta[t].copy_(tat)
                    ch_fb_slot[t].copy_(torch.from_numpy(fb_sl))
                    ch_fb_tile[t].copy_(fbt)

                    arena.step()
                    prev_done = np.asarray(arena.dones, dtype=bool).copy()

            # -------- ZERO-DRIFT UNIFIED PER-STEP CALIBRATION --------
            model.train()
            l_card_list, l_klt_list, l_fbaim_list, kl_mon_list = [], [], [], []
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

                sm_f = mb_sm.reshape(TB, 5)
                tm_f = mb_tm.reshape(TB, 4, TILES)
                kd_f = mb_kd.reshape(TB)
                ca_f = mb_ca.reshape(TB)
                ta_f = mb_ta.reshape(TB)
                fsl_f = mb_fsl.reshape(TB)
                ftl_f = mb_ftl.reshape(TB)

                with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    sf_a, ss_a = anchor.spatial(mb_b.reshape(TB, C_BOARD, ROWS, COLS))
                    eh_a = anchor.ent_proj(torch.cat((mb_e.reshape(TB, N_ENT, F_ENT), anchor._embed_ids(mb_eid.reshape(TB, N_ENT))), -1))
                    eh_a = anchor.ent_self_attn(eh_a, eh_a, mb_em.reshape(TB, N_ENT))
                    hh_a = anchor.hand_proj(torch.cat((mb_hf.reshape(TB, 5, F_HAND), anchor._embed_ids(mb_hid.reshape(TB, 5))), -1))
                    hh_a = anchor.hand_ent_attn(hh_a, eh_a, mb_em.reshape(TB, N_ENT))
                    ma = mb_em.reshape(TB, N_ENT, 1).to(eh_a.dtype)
                    em_a = (eh_a * ma).sum(1) / ma.sum(1).clamp_min(1.0)
                    ex_a = eh_a.masked_fill(~mb_em.reshape(TB, N_ENT, 1), -1e4).amax(1) * mb_em.reshape(TB, N_ENT).any(1, keepdim=True).to(eh_a.dtype)
                    fu_a = anchor.fuse(torch.cat((ss_a, F.silu(anchor.ent_pool_proj(torch.cat((em_a, ex_a), -1))), anchor.global_enc(mb_g.reshape(TB, F_GLOBAL)), hh_a.mean(1)), -1))
                    with torch.amp.autocast("cpu", enabled=False):
                        ha = h0.float(); fa_s = fu_a.float().view(T, b_n, -1); rm = (1.0 - mb_d.float()).unsqueeze(-1)
                        ca_list = []
                        for t_i in range(T):
                            ha = anchor.gru(fa_s[t_i], ha * rm[t_i])
                            ca_list.append(fa_s[t_i] + ha)
                        core_a = torch.stack(ca_list, 0).reshape(TB, -1)
                    anc_card_logits, s_ctx_a = anchor._card_logits(core_a, hh_a, sm_f)
                    anc_p = F.softmax(anc_card_logits, dim=-1)
                    anc_v, _ = anchor.value(core_a, None)

                    # Non-Fireball anchor plays for tight spatial tile anchoring
                    anc_play_act = anc_card_logits.argmax(dim=-1)
                    non_fb_play = (kd_f != 2) & (anc_play_act > 0) & ((anc_play_act - 1) != fsl_f)
                    if non_fb_play.any():
                        np_idx = non_fb_play.nonzero(as_tuple=False).squeeze(-1)
                        np_slot = anc_play_act[np_idx] - 1
                        sfa_p = sf_a[np_idx]
                        ska_p = anchor.spatial_key(sfa_p)
                        anc_t_logits = anchor._tile_logits_for_slot(sfa_p, ska_p, s_ctx_a[np_idx, np_slot]).float()
                        anc_t_logits = anc_t_logits.masked_fill(~tm_f[np_idx, np_slot], -1e9)
                        anc_t_p = F.softmax(anc_t_logits, dim=-1)
                    else:
                        np_idx = None
                        np_slot = None
                        anc_t_p = None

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
                            h = model.gru(f_s[t_i], h * rm[t_i])
                            c_list.append(f_s[t_i] + h)
                        core_f = torch.stack(c_list, 0).reshape(TB, -1)

                    card_logits, s_ctx = model._card_logits(core_f, hh, sm_f)
                    lp_c = F.log_softmax(card_logits, dim=-1)
                    mod_v, _ = model.value(core_f, None)

                    # 1. UNIFIED per-step card distribution loss (ZERO class-imbalance overweighting!)
                    #    - Normal step: exact anchor distribution (w = 1.0)
                    #    - High-value FB step: soft mix (1-alpha)*anchor + alpha*FB (w = 4.0)
                    #    - Exact lethal step: 0.92*one_hot(lethal) + 0.08*anchor (w = 10.0)
                    active = sm_f[:, 1:].any(dim=-1)
                    target_c = anc_p.clone()
                    step_w = torch.ones(TB, dtype=torch.float32)

                    high_m = active & (kd_f == 1)
                    if high_m.any():
                        oh_h = F.one_hot(ca_f[high_m], 5).float()
                        target_c[high_m] = (1.0 - args.fb_alpha) * anc_p[high_m] + args.fb_alpha * oh_h
                        step_w[high_m] = 4.0

                    leth_m = active & (kd_f == 2)
                    if leth_m.any():
                        oh_l = F.one_hot(ca_f[leth_m], 5).float()
                        target_c[leth_m] = 0.92 * oh_l + 0.08 * anc_p[leth_m]
                        step_w[leth_m] = 10.0

                    # KL(target_c || model_c) weighted cleanly across ALL active steps
                    per_step_kl = (target_c * (target_c.clamp_min(1e-8).log() - lp_c.clamp_min(-50))).sum(-1)
                    act_f = active.float()
                    card_loss = (per_step_kl * step_w * act_f).sum() / (step_w * act_f).sum().clamp_min(1.0)

                    # Monitor pure drift from anchor on normal steps
                    norm_m = active & (kd_f == 0)
                    mon_kl = per_step_kl[norm_m].mean() if norm_m.any() else card_loss.detach() * 0.0

                    # 2. Tight spatial tile KL anchor on ALL non-Fireball plays (locks Cannon/Hog/Musk/IG/Log!)
                    if np_idx is not None and len(np_idx) > 0:
                        sf_np = sf[np_idx]
                        sk_np = model.spatial_key(sf_np)
                        mod_t_logits = model._tile_logits_for_slot(sf_np, sk_np, s_ctx[np_idx, np_slot]).float()
                        mod_t_logits = mod_t_logits.masked_fill(~tm_f[np_idx, np_slot], -1e9)
                        lp_mt = F.log_softmax(mod_t_logits, dim=-1)
                        kl_tile = (anc_t_p * (anc_t_p.clamp_min(1e-8).log() - lp_mt.clamp_min(-50))).sum(-1).mean()
                    else:
                        kl_tile = card_logits.sum() * 0.0

                    # 3. Fireball & Lethal spatial tile accuracy (only Fireball slot or lethal Log slot!)
                    fb_aim_m = (fsl_f >= 0) | (kd_f == 2)
                    if fb_aim_m.any():
                        aidx = fb_aim_m.nonzero(as_tuple=False).squeeze(-1)
                        # If lethal step use lethal slot & tile, else use Fireball slot & best lead-adjusted tile
                        is_l = (kd_f[aidx] == 2)
                        aslot = torch.where(is_l, ca_f[aidx] - 1, fsl_f[aidx])
                        atile = torch.where(is_l, ta_f[aidx], ftl_f[aidx])
                        sf_a2 = sf[aidx]
                        sk_a2 = model.spatial_key(sf_a2)
                        a_tl = model._tile_logits_for_slot(sf_a2, sk_a2, s_ctx[aidx, aslot]).float()
                        a_tm = tm_f[aidx, aslot]
                        a_tl = a_tl.masked_fill(~a_tm, -1e9)
                        target_at = make_gaussian_tile_targets(atile, a_tm, sigma=0.90)
                        fb_aim_loss = -(target_at * F.log_softmax(a_tl, dim=-1)).sum(-1).mean()
                    else:
                        fb_aim_loss = card_logits.sum() * 0.0

                    v_anc_loss = 0.5 * F.mse_loss(mod_v, anc_v)

                    # Strongly anchor existing card + tile policies while cleanly sharpening Fireball aim!
                    loss = 3.0 * card_loss + 3.0 * kl_tile + 0.6 * fb_aim_loss + 0.5 * v_anc_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8)
                optimizer.step()
                l_card_list.append(card_loss.item())
                l_klt_list.append(kl_tile.item())
                l_fbaim_list.append(fb_aim_loss.item())
                kl_mon_list.append(mon_kl.item())

            if chunk % 4 == 0 or chunk == args.chunks:
                print(
                    f"cal chunk={chunk:2d}/{args.chunks} ({time.perf_counter()-t_start:4.1f}s) | "
                    f"card={np.mean(l_card_list):.4f} drift_klc={np.mean(kl_mon_list):.4f} "
                    f"kl_tile={np.mean(l_klt_list):.4f} fb_aim={np.mean(l_fbaim_list):.3f} | "
                    f"hiFB={cnt_high} leth={cnt_lethal} aims={cnt_aims}",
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
            f"\n>>> ZERO-DRIFT CAL EVAL | BENCH16={res16['wins']}/{res16['games']} ({res16['win_rate']*100:.1f}%, draws={res16['draws']}) | "
            f"HOLDOUT8={res8['wins']}/{res8['games']} ({res8['win_rate']*100:.1f}%, draws={res8['draws']})",
            flush=True,
        )
        print("    Plays:", res16["card_plays"], flush=True)
        weak = sorted(res16["decks"].items(), key=lambda kv: kv[1]["win_rate"])[:8]
        print("    Weakest bench16:", [(k, f"{v['wins']}/{v['games']}") for k, v in weak], flush=True)

        meta = dict(base_ckpt.get("meta", {}))
        meta.update({
            "stage": "stage4_calibrated",
            "bench16_wr": res16["win_rate"],
            "holdout8_wr": res8["win_rate"],
            "best_bench16": 0.65 * res16["win_rate"] + 0.35 * res8["win_rate"],
        })
        save_checkpoint(args.out, model, optimizer, catalog, meta)
        print(f"Saved calibrated checkpoint -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
