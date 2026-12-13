"""FAIR observation extraction: compiled C fast path for CRForge + exact-parity Python path for NullsAI."""

from __future__ import annotations

import ctypes
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .stat_catalog import STAT_DIM, StatCatalog

ROWS = 32
COLS = 18
TILES = ROWS * COLS
C_BOARD = 28
N_ENT = 32
F_ENT = 40
F_HAND = 30
F_GLOBAL = 64
F_PRIV = 32


class SchemaOffsets(ctypes.Structure):
    _fields_ = [
        ("seat_ints", ctypes.c_int32),
        ("header_ints", ctypes.c_int32),
        ("entity_ints", ctypes.c_int32),
        ("max_entities", ctypes.c_int32),
        ("mask_ints", ctypes.c_int32),
        ("decision_ticks", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("h_tick", ctypes.c_int32),
        ("h_elixir", ctypes.c_int32),
        ("h_elixir_reserved", ctypes.c_int32),
        ("h_enemy_elixir", ctypes.c_int32),
        ("h_crowns", ctypes.c_int32),
        ("h_crowns_enemy", ctypes.c_int32),
        ("h_hand_card", ctypes.c_int32),
        ("h_hand_cost", ctypes.c_int32),
        ("h_hand_pending", ctypes.c_int32),
        ("h_next_card", ctypes.c_int32),
        ("h_enemy_seen", ctypes.c_int32),
        ("h_enemy_seen_len", ctypes.c_int32),
        ("h_own_king_hp", ctypes.c_int32),
        ("h_own_king_max_hp", ctypes.c_int32),
        ("h_own_left_hp", ctypes.c_int32),
        ("h_own_left_max_hp", ctypes.c_int32),
        ("h_own_right_hp", ctypes.c_int32),
        ("h_own_right_max_hp", ctypes.c_int32),
        ("h_enemy_king_hp", ctypes.c_int32),
        ("h_enemy_king_max_hp", ctypes.c_int32),
        ("h_enemy_left_hp", ctypes.c_int32),
        ("h_enemy_left_max_hp", ctypes.c_int32),
        ("h_enemy_right_hp", ctypes.c_int32),
        ("h_enemy_right_max_hp", ctypes.c_int32),
        ("h_entity_count", ctypes.c_int32),
        ("h_pending_count", ctypes.c_int32),
        ("h_pending_card", ctypes.c_int32),
        ("h_pending_x", ctypes.c_int32),
        ("h_pending_y", ctypes.c_int32),
        ("h_pending_rows", ctypes.c_int32),
        ("e_kind", ctypes.c_int32),
        ("e_side", ctypes.c_int32),
        ("e_row", ctypes.c_int32),
        ("e_x", ctypes.c_int32),
        ("e_y", ctypes.c_int32),
        ("e_hp", ctypes.c_int32),
        ("e_max_hp", ctypes.c_int32),
        ("e_shield", ctypes.c_int32),
        ("e_flags", ctypes.c_int32),
        ("e_dx", ctypes.c_int32),
        ("e_dy", ctypes.c_int32),
        ("kind_character", ctypes.c_int32),
        ("kind_tower", ctypes.c_int32),
        ("kind_projectile", ctypes.c_int32),
        ("kind_area", ctypes.c_int32),
        ("flag_alive", ctypes.c_int32),
        ("flag_hidden", ctypes.c_int32),
        ("flag_invisible", ctypes.c_int32),
        ("flag_underground", ctypes.c_int32),
        ("flag_air", ctypes.c_int32),
        ("flag_building", ctypes.c_int32),
    ]


def _load_fast_lib() -> ctypes.CDLL:
    here = Path(__file__).resolve().parent
    c_src = here / "fast_obs.c"
    so_path = here / "libfast_obs.so"
    if not so_path.exists() or c_src.stat().st_mtime > so_path.stat().st_mtime:
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_src), "-o", str(so_path), "-lm"],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    lib.extract_batch.argtypes = [
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(SchemaOffsets),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.extract_batch.restype = None
    return lib


class CRForgeExtractor:
    """Zero-overhead C-accelerated feature extractor for CRForge VectorBattle."""

    def __init__(self, arena: Any, catalog: StatCatalog, decision_ticks: int = 10) -> None:
        self.lib = _load_fast_lib()
        self.schema = arena.schema
        self.catalog = catalog
        self.stat_table, self.canon_ids, self.unit_costs, self.spell_tdmg = catalog.build_crforge_lookup(
            list(arena.vocabulary)
        )
        self.stat_table = np.ascontiguousarray(self.stat_table, dtype=np.float32)
        self.canon_ids = np.ascontiguousarray(self.canon_ids, dtype=np.int32)
        self.unit_costs = np.ascontiguousarray(self.unit_costs, dtype=np.float32)
        self.spell_tdmg = np.ascontiguousarray(self.spell_tdmg, dtype=np.float32)

        s = arena.schema
        h = s.header
        e = s.entity
        self.offsets = SchemaOffsets(
            seat_ints=s.seat_ints,
            header_ints=s.header_ints,
            entity_ints=s.entity_ints,
            max_entities=s.max_entities,
            mask_ints=s.actions,
            decision_ticks=decision_ticks,
            vocab_size=len(arena.vocabulary),
            h_tick=h["tick"][0],
            h_elixir=h["elixir"][0],
            h_elixir_reserved=h["elixir_reserved"][0],
            h_enemy_elixir=h["enemy_elixir"][0],
            h_crowns=h["crowns"][0],
            h_crowns_enemy=h["crowns_enemy"][0],
            h_hand_card=h["hand_card"][0],
            h_hand_cost=h["hand_cost"][0],
            h_hand_pending=h["hand_pending"][0],
            h_next_card=h["next_card"][0],
            h_enemy_seen=h["enemy_seen"][0],
            h_enemy_seen_len=len(h["enemy_seen"]),
            h_own_king_hp=h["own_king_hp"][0],
            h_own_king_max_hp=h["own_king_max_hp"][0],
            h_own_left_hp=h["own_left_hp"][0],
            h_own_left_max_hp=h["own_left_max_hp"][0],
            h_own_right_hp=h["own_right_hp"][0],
            h_own_right_max_hp=h["own_right_max_hp"][0],
            h_enemy_king_hp=h["enemy_king_hp"][0],
            h_enemy_king_max_hp=h["enemy_king_max_hp"][0],
            h_enemy_left_hp=h["enemy_left_hp"][0],
            h_enemy_left_max_hp=h["enemy_left_max_hp"][0],
            h_enemy_right_hp=h["enemy_right_hp"][0],
            h_enemy_right_max_hp=h["enemy_right_max_hp"][0],
            h_entity_count=h["entity_count"][0],
            h_pending_count=h["pending_count"][0],
            h_pending_card=h["pending_card"][0],
            h_pending_x=h["pending_x"][0],
            h_pending_y=h["pending_y"][0],
            h_pending_rows=s.pending_rows,
            e_kind=e["kind"],
            e_side=e["side"],
            e_row=e["row"],
            e_x=e["x"],
            e_y=e["y"],
            e_hp=e["hp"],
            e_max_hp=e["max_hp"],
            e_shield=e["shield"],
            e_flags=e["flags"],
            e_dx=e["dx"],
            e_dy=e["dy"],
            kind_character=s.kinds["character"],
            kind_tower=s.kinds["tower"],
            kind_projectile=s.kinds["projectile"],
            kind_area=s.kinds["area"],
            flag_alive=s.flags["alive"],
            flag_hidden=s.flags["hidden"],
            flag_invisible=s.flags["invisible"],
            flag_underground=s.flags["underground"],
            flag_air=s.flags["air"],
            flag_building=s.flags["building"],
        )

    def extract(
        self,
        obs_batch: np.ndarray,
        mask_batch: np.ndarray,
        opp_obs_batch: np.ndarray | None = None,
        *,
        compute_priv: bool = True,
        compute_potentials: bool = True,
    ) -> dict[str, np.ndarray]:
        obs_c = np.ascontiguousarray(obs_batch, dtype=np.int32)
        mask_c = np.ascontiguousarray(mask_batch, dtype=np.uint8)
        opp_c = np.ascontiguousarray(opp_obs_batch, dtype=np.int32) if opp_obs_batch is not None else None
        N = obs_c.shape[0]

        board = np.empty((N, C_BOARD, ROWS, COLS), dtype=np.float32)
        entities = np.empty((N, N_ENT, F_ENT), dtype=np.float32)
        entity_ids = np.empty((N, N_ENT), dtype=np.int64)
        entity_mask = np.empty((N, N_ENT), dtype=np.uint8)
        hand_feats = np.empty((N, 5, F_HAND), dtype=np.float32)
        hand_ids = np.empty((N, 5), dtype=np.int64)
        globals_ = np.empty((N, F_GLOBAL), dtype=np.float32)
        slot_mask = np.empty((N, 5), dtype=np.uint8)
        critic_priv = np.empty((N, F_PRIV), dtype=np.float32) if compute_priv else None
        potentials = np.empty((N, 3), dtype=np.float32) if compute_potentials else None

        self.lib.extract_batch(
            N,
            obs_c.ctypes.data,
            opp_c.ctypes.data if opp_c is not None else 0,
            mask_c.ctypes.data,
            ctypes.byref(self.offsets),
            self.stat_table.ctypes.data,
            self.canon_ids.ctypes.data,
            self.unit_costs.ctypes.data,
            self.spell_tdmg.ctypes.data,
            board.ctypes.data,
            entities.ctypes.data,
            entity_ids.ctypes.data,
            entity_mask.ctypes.data,
            hand_feats.ctypes.data,
            hand_ids.ctypes.data,
            globals_.ctypes.data,
            critic_priv.ctypes.data if critic_priv is not None else 0,
            potentials.ctypes.data if potentials is not None else 0,
            slot_mask.ctypes.data,
        )

        # Extract (N, 4, 576) legal tile mask slice directly
        tile_masks = np.ascontiguousarray(mask_c[:, 1 : 1 + 4 * TILES].reshape(N, 4, TILES), dtype=bool)
        result: dict[str, np.ndarray] = {
            "board": board,
            "entities": entities,
            "entity_ids": entity_ids,
            "entity_mask": entity_mask.astype(bool),
            "hand_feats": hand_feats,
            "hand_ids": hand_ids,
            "globals": globals_,
            "slot_mask": slot_mask.astype(bool),
            "tile_masks": tile_masks,
        }
        if critic_priv is not None:
            result["critic_priv"] = critic_priv
        if potentials is not None:
            result["potentials"] = potentials
        return result


def extract_from_nullsai(
    obs: Any,
    bundle: Any,
    catalog: StatCatalog,
    *,
    est_enemy_elixir: float,
    elixir_cap: float | None = None,
) -> dict[str, np.ndarray]:
    """Exact-parity pure-Python FAIR feature extractor for NullsAI live ObservationV1."""
    board = np.zeros((1, C_BOARD, ROWS, COLS), dtype=np.float32)
    entities = np.zeros((1, N_ENT, F_ENT), dtype=np.float32)
    entity_ids = np.zeros((1, N_ENT), dtype=np.int64)
    entity_mask = np.zeros((1, N_ENT), dtype=bool)
    hand_feats = np.zeros((1, 5, F_HAND), dtype=np.float32)
    hand_ids = np.zeros((1, 5), dtype=np.int64)
    glob = np.zeros((1, F_GLOBAL), dtype=np.float32)
    slot_mask = np.zeros((1, 5), dtype=bool)
    tile_masks = np.zeros((1, 4, TILES), dtype=bool)

    b = board[0]
    g = glob[0]
    tick = int(obs.tick)
    own = obs.players[0]
    opp = obs.players[1]

    raw_elixir = float(own.elixir_exact)
    eff_elixir = float(obs.action_mask.reasons.get("effective_elixir", raw_elixir))
    if elixir_cap is not None:
        eff_elixir = min(eff_elixir, float(elixir_cap))
    eff_elixir = max(0.0, eff_elixir)

    # 1. Towers (order: own_king, own_left, own_right, enemy_king, enemy_left, enemy_right)
    tower_map = {(t.owner, t.tower_kind): t for t in obs.towers}
    order = [
        (0, "king"), (0, "princess_left"), (0, "princess_right"),
        (1, "king"), (1, "princess_left"), (1, "princess_right"),
    ]
    defaults = [4824.0, 3052.0, 3052.0, 4824.0, 3052.0, 3052.0]
    t_hp = [0.0] * 6
    t_rat = [0.0] * 6
    for k, key in enumerate(order):
        t = tower_map.get(key)
        if t is not None:
            hp = max(0.0, float(t.hitpoints))
            mhp = max(1.0, float(t.max_hitpoints))
            t_hp[k] = hp
            t_rat[k] = min(1.0, max(0.0, hp / mhp))
        else:
            t_hp[k] = 0.0
            t_rat[k] = 0.0

    if t_hp[0] > 0:
        b[20, 1:5, 7:11] = t_rat[0]
    if t_hp[1] > 0:
        b[20, 5:8, 2:5] = t_rat[1]
    if t_hp[2] > 0:
        b[20, 5:8, 13:16] = t_rat[2]
    if t_hp[3] > 0:
        b[21, 27:31, 7:11] = t_rat[3]
    if t_hp[4] > 0:
        b[21, 24:27, 2:5] = t_rat[4]
    if t_hp[5] > 0:
        b[21, 24:27, 13:16] = t_rat[5]

    # Pending plays
    pend_cards: set[int] = set()
    for pa in obs.pending_actions:
        act = pa.action
        if act.card_id is not None:
            pend_cards.add(int(act.card_id))
        if getattr(act, "target_grid", None) is not None:
            col, row = act.target_grid
            b[22, max(0, min(31, int(row))), max(0, min(17, int(col)))] = 1.0

    # Static geometry channels 25, 26, 27
    rows_grid = np.arange(ROWS, dtype=np.float32)[:, None] / 31.0
    cols_grid = np.abs(np.arange(COLS, dtype=np.float32)[None, :] - 8.5) / 8.5
    b[25, :, :] = rows_grid
    b[26, :, :] = cols_grid
    b[27, :15, :] = 1.0
    if t_hp[4] <= 0.0:
        b[27, 15:20, :9] = 1.0
    if t_hp[5] <= 0.0:
        b[27, 15:20, 9:] = 1.0

    # 2. Hand & Next Card + Masks
    def card_name(cid: int | None) -> str:
        if cid is None:
            return ""
        sp = bundle.card_specs.get(int(cid))
        return sp.name if sp is not None else ""

    slot_mask[0, 0] = True
    max_spell_tdmg = 0.0
    for s, cid in enumerate(own.hand[:4]):
        cname = card_name(cid)
        sp = bundle.card_specs.get(int(cid))
        cost = float(sp.elixir_cost) if (sp and sp.elixir_cost is not None) else catalog.cost_by_name.get(cname, 3.0)
        is_pend = int(cid) in pend_cards
        pm = obs.action_mask.placement_masks.get(str(s))
        if pm is not None and obs.action_mask.hand_slots[s] and eff_elixir >= cost and not is_pend:
            arr = np.asarray(pm["row_major"], dtype=bool).reshape(TILES)
            tile_masks[0, s] = arr
            has_legal = bool(arr.any())
        else:
            has_legal = False
        slot_mask[0, 1 + s] = has_legal

        st = catalog.get_stats(cname)
        hand_feats[0, s, :STAT_DIM] = st
        hand_ids[0, s] = catalog.get_canonical_id(cname)
        if has_legal and eff_elixir >= cost:
            max_spell_tdmg = max(max_spell_tdmg, catalog.get_spell_tower_dmg(cname))
        hand_feats[0, s, 24] = min(1.0, max(0.0, cost * 0.1))
        hand_feats[0, s, 25] = 1.0 if (eff_elixir >= cost and not is_pend) else 0.0
        hand_feats[0, s, 26] = 1.0 if is_pend else 0.0
        hand_feats[0, s, 27] = 1.0 if has_legal else 0.0
        hand_feats[0, s, 28] = 0.0
        hand_feats[0, s, 29] = min(1.0, max(-1.0, (eff_elixir - cost) * 0.1))

    if own.next_card is not None:
        ncname = card_name(own.next_card)
        st = catalog.get_stats(ncname)
        hand_feats[0, 4, :STAT_DIM] = st
        hand_ids[0, 4] = catalog.get_canonical_id(ncname)
        hand_feats[0, 4, 24] = st[0]
        hand_feats[0, 4, 28] = 1.0

    # 3. Entities
    cat = bundle.entity_archetype_catalog
    tile_cnt = np.zeros((2, ROWS, COLS), dtype=np.float32)
    cands: list[tuple[float, dict[str, Any]]] = []
    enemy_own_l_hp = enemy_own_r_hp = enemy_own_l_air = enemy_own_r_air = 0.0
    any_enemy_own_half = 0.0

    for e in obs.entities:
        if not e.visible or e.owner not in (0, 1):
            continue
        side = int(e.owner)
        is_pa = e.entity_kind in ("projectile", "area", "effect")
        is_char = e.entity_kind in ("troop", "building")
        if not is_char and not is_pa:
            continue
        if is_char and e.hitpoints is not None and e.hitpoints <= 0:
            continue
        x, y = float(e.position[0]), float(e.position[1])
        if x < 0 or y < 0 or x >= 18000 or y >= 32000:
            continue

        # Resolve canonical unit name matching CRForge row name
        uname = ""
        if getattr(e, "native_data_global_id", None) is not None:
            vid = cat.runtime_global_vocab_id(e.native_data_global_id)
            meta = cat.metadata_for_vocab_id(vid)
            raw_key = meta.archetype_key.split(":")[-1]
            if raw_key in catalog.stats_by_name:
                uname = raw_key
        if not uname and e.card_id is not None:
            cname = card_name(e.card_id)
            uname = catalog.card_unit_by_name.get(cname, cname)

        st = catalog.get_stats(uname)
        col = max(0, min(COLS - 1, int(x // 1000)))
        row = max(0, min(ROWS - 1, int(y // 1000)))

        if is_pa:
            ch = 23 if side == 1 else 24
            b[ch, row, col] = min(3.0, b[ch, row, col] + 1.0)
            vx, vy = e.velocity if e.velocity is not None else (0.0, 0.0)
            pr = (85000.0 - y) if (side == 1 and y < 16000.0) else 10000.0
            cands.append((pr, dict(side=side, x=x, y=y, vx=vx, vy=vy, hp=0.0, hp_rat=0.0,
                                   shield=0.0, is_pa=True, is_air=False, st=st, uname=uname)))
            continue

        max_hp = float(e.max_hitpoints) if (e.max_hitpoints is not None and e.max_hitpoints > 0) else max(1.0, math.expm1(st[8] * 9.0))
        hp = float(e.hitpoints) if (e.hitpoints is not None and e.hitpoints >= 0) else max_hp
        shield = float(getattr(e, "shield_hitpoints", 0.0) or 0.0)
        total_hp = hp + shield
        hp_rat = min(1.0, max(0.0, hp / max_hp))
        is_air = bool(st[4] > 0.5)
        is_bldg = (e.entity_kind == "building") or bool(st[2] > 0.5)
        dps = math.expm1(st[9] * 7.0)
        vx, vy = e.velocity if e.velocity is not None else (0.0, 0.0)

        base_ch = side * 10
        tile_cnt[side, row, col] += 1.0
        b[base_ch + 1, row, col] += total_hp / 3000.0
        b[base_ch + 2, row, col] += hp_rat
        if not is_air and st[6] > 0.5:
            b[base_ch + 3, row, col] += dps / 400.0
        if is_air:
            b[base_ch + 4, row, col] += total_hp / 2000.0
        if is_bldg:
            b[base_ch + 5, row, col] += total_hp / 2000.0
        if st[5] > 0.5:
            b[base_ch + 6, row, col] += total_hp / 3000.0
        if st[15] > 0.5:
            b[base_ch + 7, row, col] += dps / 300.0
        if st[7] > 0.5:
            b[base_ch + 8, row, col] += dps / 400.0
        if st[12] >= (2.5 / 12.0):
            b[base_ch + 9, row, col] += dps / 400.0

        if side == 1 and y < 16500.0:
            any_enemy_own_half = 1.0
            if x < 9000.0:
                enemy_own_l_hp += total_hp
                if is_air:
                    enemy_own_l_air += total_hp
            else:
                enemy_own_r_hp += total_hp
                if is_air:
                    enemy_own_r_air += total_hp

        pr = ((100000.0 - y) if y < 16000.0 else (60000.0 - y)) if side == 1 else (30000.0 + y)
        cands.append((pr, dict(side=side, x=x, y=y, vx=vx, vy=vy, hp=hp, hp_rat=hp_rat,
                               shield=shield, is_pa=False, is_air=is_air, st=st, uname=uname)))

    for side in (0, 1):
        base_ch = side * 10
        nz = tile_cnt[side] > 0
        if nz.any():
            c = tile_cnt[side][nz]
            b[base_ch + 0][nz] = np.log1p(c) * 0.5
            b[base_ch + 1][nz] = np.clip(b[base_ch + 1][nz], 0.0, 3.0)
            b[base_ch + 2][nz] = b[base_ch + 2][nz] / c
            for ch in range(3, 10):
                b[base_ch + ch][nz] = np.clip(b[base_ch + ch][nz], 0.0, 3.0)

    cands.sort(key=lambda item: item[0], reverse=True)
    for k, (_, item) in enumerate(cands[:N_ENT]):
        ef = entities[0, k]
        x, y = item["x"], item["y"]
        ef[0] = float(item["side"])
        ef[1] = x / 18000.0
        ef[2] = y / 32000.0
        ef[3] = abs(x - 9000.0) / 9000.0
        ef[4] = min(2.0, max(-2.0, item["vx"] / 120.0))
        ef[5] = min(2.0, max(-2.0, item["vy"] / 120.0))
        ef[6] = min(3.0, max(0.0, (item["hp"] + item["shield"]) / 4000.0))
        ef[7] = item["hp_rat"]
        ef[8] = min(2.0, max(0.0, item["shield"] / 1000.0))
        ef[9] = math.hypot(x - 3500.0, y - 6500.0) / 32000.0
        ef[10] = math.hypot(x - 14500.0, y - 6500.0) / 32000.0
        ef[11] = math.hypot(x - 3500.0, y - 25500.0) / 32000.0
        ef[12] = math.hypot(x - 14500.0, y - 25500.0) / 32000.0
        ef[13] = 1.0 if y < 16000.0 else 0.0
        ef[14] = 1.0 if item["is_pa"] else 0.0
        ef[15] = 1.0 if (not item["is_pa"] and item["is_air"]) else 0.0
        if not item["is_pa"]:
            ef[16:40] = item["st"]
            entity_ids[0, k] = catalog.get_canonical_id(item["uname"])
        else:
            entity_ids[0, k] = 0
        entity_mask[0, k] = True

    # 4. Globals
    elixir_mult = 1.0 if tick < 2400 else (2.0 if tick < 4800 else 3.0)
    g[0] = min(1.0, max(0.0, raw_elixir * 0.1))
    g[1] = min(1.0, max(0.0, eff_elixir * 0.1))
    g[2] = min(1.0, max(0.0, est_enemy_elixir * 0.1))
    g[3] = min(1.0, max(-1.0, (eff_elixir - est_enemy_elixir) * 0.1))
    g[4] = min(1.0, len(obs.pending_actions) * 0.25)
    g[5] = min(1.5, tick / 6000.0)
    g[6] = max(0.0, (3600.0 - tick) / 3600.0)
    g[7] = 1.0 if tick >= 3600 else 0.0
    g[8] = elixir_mult / 3.0
    g[9] = 1.0 if tick >= 2400 else 0.0
    g[10] = 1.0 if tick >= 4800 else 0.0
    g[11] = float(own.crowns) / 3.0
    g[12] = float(opp.crowns) / 3.0
    g[13] = float(own.crowns - opp.crowns) / 3.0
    for k in range(6):
        g[14 + k * 3 + 0] = t_rat[k]
        g[14 + k * 3 + 1] = 1.0 if t_hp[k] > 0.0 else 0.0
        g[14 + k * 3 + 2] = math.log1p(t_hp[k]) / 9.0
    g[32] = 1.0 if (t_hp[4] > 0.0 and t_hp[4] <= max_spell_tdmg) else 0.0
    g[33] = 1.0 if (t_hp[5] > 0.0 and t_hp[5] <= max_spell_tdmg) else 0.0
    g[34] = 1.0 if (t_hp[3] > 0.0 and t_hp[3] <= max_spell_tdmg) else 0.0
    g[35] = any_enemy_own_half
    g[36] = min(3.0, enemy_own_l_hp / 4000.0)
    g[37] = min(3.0, enemy_own_r_hp / 4000.0)
    g[38] = min(3.0, enemy_own_l_air / 2000.0)
    g[39] = min(3.0, enemy_own_r_air / 2000.0)

    seen_names = [card_name(cid) for cid in opp.revealed_cards if card_name(cid)]
    if seen_names:
        g[40:64] = np.mean([catalog.get_stats(n) for n in seen_names], axis=0)

    return {
        "board": board,
        "entities": entities,
        "entity_ids": entity_ids,
        "entity_mask": entity_mask,
        "hand_feats": hand_feats,
        "hand_ids": hand_ids,
        "globals": glob,
        "slot_mask": slot_mask,
        "tile_masks": tile_masks,
    }
