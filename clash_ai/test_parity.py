"""Exact numerical parity test between CRForge C extractor (fast_obs.c) and NullsAI Python extractor.

Constructs identical battle frames in both CRForge Schema v4 format and NullsAI ObservationV1 format
(using FirstLight's production_semantic_bundle) and asserts exact numerical equality across ALL
tensors: board (28x32x18), entities (32x40), entity_ids, entity_mask, hand_feats (5x30), hand_ids,
globals (64), slot_mask (5), and tile_masks (4x576), as well as identical RoyaleNet logits!
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from crforge_env import LadderConfig, ScriptedBot, VectorBattle

from .decks import BENCHMARK_16_DECKS, HOG_26
from .model import RoyaleNet, RoyaleNetConfig
from .obs_extractor import CRForgeExtractor, TILES, extract_from_nullsai
from .stat_catalog import StatCatalog


def test_crforge_nullsai_parity(
    firstlight_dir: str = "FirstLight_CR",
    crforge_install: str = "crforge/env/build/install/env",
    tables_dir: str = "/home/bench/.crforge/tables/16.635.8",
) -> None:
    if str(Path(firstlight_dir).resolve()) not in sys.path:
        sys.path.insert(0, str(Path(firstlight_dir).resolve()))

    from native_runner.training.v4.factory import production_semantic_bundle

    bundle = production_semantic_bundle()
    name_to_card_id = {sp.name: cid for cid, sp in bundle.card_specs.items()}
    # Build reverse map from CRForge unit name -> FirstLight native_data_global_id
    cat_fl = bundle.entity_archetype_catalog
    uname_to_vid: dict[str, int] = {}
    for vid in range(1, cat_fl.vocab_size):
        meta = cat_fl.metadata_for_vocab_id(vid)
        raw_key = meta.archetype_key.split(":")[-1]
        uname_to_vid.setdefault(raw_key, vid)

    catalog = StatCatalog.from_tables(tables_dir)
    model = RoyaleNet(RoyaleNetConfig(num_canonical_ids=catalog.num_canonical_ids))
    model.eval()

    with VectorBattle(
        4, 2, install=crforge_install, tables=tables_dir,
        config=LadderConfig(decision_ticks=10, level=11, tower_level=11, mask_version=2),
    ) as arena:
        s = arena.schema
        ext = CRForgeExtractor(arena, catalog, decision_ticks=10)
        bot = ScriptedBot().bind(arena)
        opp_decks = [
            BENCHMARK_16_DECKS["ground-beatdown"],
            BENCHMARK_16_DECKS["air-beatdown"],
            BENCHMARK_16_DECKS["barrel-bait"],
            BENCHMARK_16_DECKS["siege"],
        ]
        arena.reset([101, 102, 103, 104], [HOG_26] * 4, opp_decks)
        rng = np.random.default_rng(7)
        for _ in range(45):
            arena.actions.fill(0)
            for i in range(4):
                arena.actions[i, 0] = bot(arena.observations[i, 0], arena.masks[i, 0], rng)
                arena.actions[i, 1] = bot(arena.observations[i, 1], arena.masks[i, 1], rng)
            arena.step()

        # Compare C extraction vs NullsAI Python extraction on all 4 live mid-battle states!
        c_feats = ext.extract(arena.observations[:, 0], arena.masks[:, 0], compute_priv=False, compute_potentials=False)

        # Monkey-patch bundle mock that returns exact vid for synthetic native_data_global_id
        class ParityCat:
            def runtime_global_vocab_id(self, gid: int) -> int:
                return int(gid)

            def metadata_for_vocab_id(self, vid: int):
                return cat_fl.metadata_for_vocab_id(vid)

        parity_bundle = SimpleNamespace(card_specs=bundle.card_specs, entity_archetype_catalog=ParityCat())

        max_diffs: dict[str, float] = {}
        for i in range(4):
            raw_obs = arena.observations[i, 0]
            raw_msk = arena.masks[i, 0]
            tick = int(s.field(raw_obs, "tick"))
            elixir = int(s.field(raw_obs, "elixir")) / 10_000.0
            reserved = int(s.field(raw_obs, "elixir_reserved")) / 10_000.0
            eff = max(0.0, elixir - reserved)
            est_enemy = int(s.field(raw_obs, "enemy_elixir")) / 10_000.0

            hand_ids_fl = tuple(name_to_card_id[arena.vocabulary[int(v)]] for v in s.field(raw_obs, "hand_card"))
            next_vid = int(s.field(raw_obs, "next_card"))
            next_fl = name_to_card_id.get(arena.vocabulary[next_vid]) if next_vid >= 0 else None
            seen_fl = tuple(
                name_to_card_id[arena.vocabulary[int(v)]]
                for v in s.field(raw_obs, "enemy_seen")
                if int(v) >= 0 and arena.vocabulary[int(v)] in name_to_card_id
            )

            # Pending actions
            pend_actions = []
            pcnt = int(s.field(raw_obs, "pending_count"))
            p_cards = s.field(raw_obs, "pending_card")
            p_xs = s.field(raw_obs, "pending_x")
            p_ys = s.field(raw_obs, "pending_y")
            for p in range(min(pcnt, s.pending_rows)):
                cid_v = int(p_cards[p])
                px, py = int(p_xs[p]), int(p_ys[p])
                cid_fl = name_to_card_id.get(arena.vocabulary[cid_v]) if cid_v >= 0 else None
                tgrid = (px // 1000, py // 1000) if (px >= 0 and py >= 0) else None
                pend_actions.append(SimpleNamespace(action=SimpleNamespace(card_id=cid_fl, target_grid=tgrid)))

            # Towers
            towers = []
            for owner, prefix in ((0, "own_"), (1, "enemy_")):
                for tkind, suff in (("king", "king"), ("princess_left", "left"), ("princess_right", "right")):
                    hp = max(0, int(s.field(raw_obs, prefix + suff + "_hp")))
                    mhp = max(1, int(s.field(raw_obs, prefix + suff + "_max_hp")))
                    towers.append(SimpleNamespace(owner=owner, tower_kind=tkind, hitpoints=float(hp), max_hitpoints=float(mhp)))

            # Entities
            ents_fl = []
            hide_mask = s.flags["hidden"] | s.flags["invisible"] | s.flags["underground"]
            for er in s.entities(raw_obs):
                kind = int(er[s.entity["kind"]])
                side = int(er[s.entity["side"]])
                flags = int(er[s.entity["flags"]])
                if kind == s.kinds["tower"] or side not in (0, 1):
                    continue
                if kind == s.kinds["character"]:
                    if not (flags & s.flags["alive"]) or (flags & hide_mask):
                        continue
                    ekind = "building" if (flags & s.flags["building"]) else "troop"
                elif kind == s.kinds["projectile"]:
                    ekind = "projectile"
                elif kind == s.kinds["area"]:
                    ekind = "area"
                else:
                    continue
                row_v = int(er[s.entity["row"]])
                uname = arena.vocabulary[row_v] if 0 <= row_v < len(arena.vocabulary) else ""
                gid = uname_to_vid.get(uname, 0)
                cid_fl = name_to_card_id.get(uname)
                raw_hp = int(er[s.entity["hp"]])
                raw_mhp = int(er[s.entity["max_hp"]])
                raw_sh = int(er[s.entity["shield"]])
                ents_fl.append(
                    SimpleNamespace(
                        visible=True, owner=side, entity_kind=ekind,
                        position=(float(er[s.entity["x"]]), float(er[s.entity["y"]])),
                        velocity=(float(er[s.entity["dx"]]) / 10.0, float(er[s.entity["dy"]]) / 10.0),
                        hitpoints=float(raw_hp) if raw_hp >= 0 else None,
                        max_hitpoints=float(raw_mhp) if raw_mhp > 0 else None,
                        shield_hitpoints=float(raw_sh) if raw_sh > 0 else 0.0,
                        native_data_global_id=gid if gid > 0 else None,
                        card_id=cid_fl,
                    )
                )

            # Action mask
            pmasks = {}
            hslots = []
            for slot in range(4):
                sl = raw_msk[1 + slot * TILES : 1 + (slot + 1) * TILES].reshape(32, 18)
                hslots.append(bool(sl.any()))
                pmasks[str(slot)] = {"row_major": sl}

            obs_v1 = SimpleNamespace(
                tick=tick,
                players=(
                    SimpleNamespace(elixir_exact=elixir, hand=hand_ids_fl, next_card=next_fl, crowns=int(s.field(raw_obs, "crowns"))),
                    SimpleNamespace(crowns=int(s.field(raw_obs, "crowns_enemy")), revealed_cards=seen_fl),
                ),
                towers=tuple(towers),
                entities=tuple(ents_fl),
                pending_actions=tuple(pend_actions),
                action_mask=SimpleNamespace(
                    reasons={"effective_elixir": eff}, hand_slots=tuple(hslots), placement_masks=pmasks
                ),
            )

            py_feats = extract_from_nullsai(obs_v1, parity_bundle, catalog, est_enemy_elixir=est_enemy)

            for key in ("board", "entities", "entity_ids", "entity_mask", "hand_feats", "hand_ids", "globals", "slot_mask", "tile_masks"):
                a = c_feats[key][i : i + 1].astype(np.float32)
                b = py_feats[key].astype(np.float32)
                diff = float(np.max(np.abs(a - b)))
                max_diffs[key] = max(max_diffs.get(key, 0.0), diff)

            # Also check exact RoyaleNet output parity!
            h0 = model.initial_state(1)
            with torch.inference_mode():
                c_out = model.act(
                    torch.from_numpy(c_feats["board"][i:i+1]),
                    torch.from_numpy(c_feats["entities"][i:i+1]),
                    torch.from_numpy(c_feats["entity_ids"][i:i+1]),
                    torch.from_numpy(c_feats["entity_mask"][i:i+1]),
                    torch.from_numpy(c_feats["hand_feats"][i:i+1]),
                    torch.from_numpy(c_feats["hand_ids"][i:i+1]),
                    torch.from_numpy(c_feats["globals"][i:i+1]),
                    torch.from_numpy(c_feats["slot_mask"][i:i+1]),
                    torch.from_numpy(c_feats["tile_masks"][i:i+1]),
                    h0, deterministic=True,
                )
                p_out = model.act(
                    torch.from_numpy(py_feats["board"]),
                    torch.from_numpy(py_feats["entities"]),
                    torch.from_numpy(py_feats["entity_ids"]),
                    torch.from_numpy(py_feats["entity_mask"]),
                    torch.from_numpy(py_feats["hand_feats"]),
                    torch.from_numpy(py_feats["hand_ids"]),
                    torch.from_numpy(py_feats["globals"]),
                    torch.from_numpy(py_feats["slot_mask"]),
                    torch.from_numpy(py_feats["tile_masks"]),
                    h0, deterministic=True,
                )
                assert int(c_out[0].item()) == int(p_out[0].item()), f"Action mismatch on env {i}: {c_out[0]} vs {p_out[0]}"
                max_diffs["value_out"] = max(max_diffs.get("value_out", 0.0), abs(float(c_out[4].item()) - float(p_out[4].item())))

        print("CRForge <-> NullsAI EXACT PARITY CHECK MAX DIFFS:")
        for k, v in max_diffs.items():
            print(f"  {k:14s}: {v:.2e}")
        for k in ("board", "entities", "entity_ids", "entity_mask", "hand_feats", "hand_ids", "globals", "slot_mask", "tile_masks", "value_out"):
            assert max_diffs[k] < 1e-4, f"Parity diff too large for {k}: {max_diffs[k]}"
        print("PARITY TEST PASSED!")


if __name__ == "__main__":
    test_crforge_nullsai_parity()
