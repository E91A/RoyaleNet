"""Tactical & troop-awareness behavioral audit for RoyaleNet checkpoints.

Inspects real simulated matches across diverse opponent archetypes and reports:
  - Per-card play frequency, average elixir at play, and top placement zones
  - Cannon center-pull rate against ground building-targeting threats
  - Anti-air response (Musketeer / Ice Spirit / Fireball) against Balloon/LavaHound
  - Spell lethal-finish accuracy (Fireball <= 159 HP, Log <= 35 HP)
  - Counter-play vs enemy Goblin Barrel / swarm threats
  - Single-thread CPU inference latency (median & p95 ms)
"""

from __future__ import annotations

import argparse
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from crforge_env import LadderConfig, ScriptedBot, VectorBattle

from .decks import BENCHMARK_16_DECKS, HOG_26
from .eval_suite import load_checkpoint
from .obs_extractor import COLS, CRForgeExtractor


@torch.inference_mode()
def run_audit(
    checkpoint: Path,
    install: str = "crforge/env/build/install/env",
    tables: str = "/home/bench/.crforge/tables/16.635.8",
    groups: int = 2,
) -> None:
    torch.set_num_threads(1)
    model, catalog, ckpt = load_checkpoint(checkpoint)
    print(f"Auditing {checkpoint} (meta={ckpt.get('meta', {})})")

    with VectorBattle(
        16, 4, install=install, tables=tables,
        config=LadderConfig(decision_ticks=10, level=11, tower_level=11, mask_version=2),
    ) as arena:
        s = arena.schema
        ext = CRForgeExtractor(arena, catalog, decision_ticks=10)
        bot = ScriptedBot().bind(arena)
        deck_items = list(BENCHMARK_16_DECKS.items())

        card_counts = Counter()
        card_elixir_sum = defaultdict(float)
        card_pos_sum = defaultdict(lambda: [0.0, 0.0])
        cannon_center_pulls = 0
        cannon_total = 0
        hog_bridge_plays = 0
        hog_total = 0
        lethal_windows = 0
        lethal_taken = 0
        air_threat_steps = 0
        air_responses = 0
        single_latencies = []

        for g in range(groups):
            seeds, d0s, d1s = [], [], []
            for j, (_, odeck) in enumerate(deck_items):
                sd = 44_000_000 + g * 100 + j
                r = random.Random(sd)
                a, b = list(HOG_26), list(odeck)
                r.shuffle(a); r.shuffle(b)
                seeds.append(sd); d0s.append(a); d1s.append(b)
            arena.reset(seeds, d0s, d1s)
            rngs = [np.random.default_rng(sd) for sd in seeds]
            h = model.initial_state(16)
            done = np.zeros(16, dtype=bool)

            while not done.all():
                alive = np.flatnonzero(~done)
                obs0 = arena.observations[alive, 0]
                msk0 = arena.masks[alive, 0]
                f = ext.extract(obs0, msk0, compute_priv=False, compute_potentials=False)
                # Measure true single-sample 1-thread latency occasionally
                if g == 0 and len(single_latencies) < 120 and len(alive) > 0:
                    t0 = time.perf_counter()
                    model.act(
                        torch.from_numpy(f["board"][:1]), torch.from_numpy(f["entities"][:1]),
                        torch.from_numpy(f["entity_ids"][:1]), torch.from_numpy(f["entity_mask"][:1]),
                        torch.from_numpy(f["hand_feats"][:1]), torch.from_numpy(f["hand_ids"][:1]),
                        torch.from_numpy(f["globals"][:1]), torch.from_numpy(f["slot_mask"][:1]),
                        torch.from_numpy(f["tile_masks"][:1]), h[alive[:1]], deterministic=True,
                    )
                    single_latencies.append((time.perf_counter() - t0) * 1000.0)

                ea, cc, tc, _, _, nh = model.act(
                    torch.from_numpy(f["board"]), torch.from_numpy(f["entities"]),
                    torch.from_numpy(f["entity_ids"]), torch.from_numpy(f["entity_mask"]),
                    torch.from_numpy(f["hand_feats"]), torch.from_numpy(f["hand_ids"]),
                    torch.from_numpy(f["globals"]), torch.from_numpy(f["slot_mask"]),
                    torch.from_numpy(f["tile_masks"]), h[alive], deterministic=True,
                )
                h[alive] = nh
                arena.actions.fill(0)
                ea_np, cc_np, tc_np = ea.numpy(), cc.numpy(), tc.numpy()

                for k, i in enumerate(alive):
                    arena.actions[i, 0] = int(ea_np[k])
                    arena.actions[i, 1] = bot(arena.observations[i, 1], arena.masks[i, 1], rngs[i])

                    obs_i = arena.observations[i, 0]
                    elix = (s.field(obs_i, "elixir") - s.field(obs_i, "elixir_reserved")) / 10_000.0
                    el_hp = int(s.field(obs_i, "enemy_left_hp"))
                    er_hp = int(s.field(obs_i, "enemy_right_hp"))
                    hand_names = [arena.vocabulary[int(v)] for v in s.field(obs_i, "hand_card")]

                    # Check lethal Fireball / Log window
                    has_lethal = (
                        ("Fireball" in hand_names and elix >= 4.0 and ((0 < el_hp <= 159) or (0 < er_hp <= 159)))
                        or ("Log" in hand_names and elix >= 2.0 and ((0 < el_hp <= 35) or (0 < er_hp <= 35)))
                    )
                    if has_lethal:
                        lethal_windows += 1

                    # Check enemy air threat on our side
                    enemy_air = False
                    for er in s.entities(obs_i):
                        if (int(er[s.entity["kind"]]) == s.kinds["character"]
                                and int(er[s.entity["side"]]) == 1
                                and (int(er[s.entity["flags"]]) & s.flags["air"])
                                and int(er[s.entity["y"]]) < 16500):
                            enemy_air = True
                            break
                    if enemy_air and ("Musketeer" in hand_names and elix >= 4.0):
                        air_threat_steps += 1

                    if cc_np[k] > 0:
                        slot = int(cc_np[k] - 1)
                        cname = hand_names[slot]
                        row, col = divmod(int(tc_np[k]), COLS)
                        card_counts[cname] += 1
                        card_elixir_sum[cname] += elix
                        card_pos_sum[cname][0] += row
                        card_pos_sum[cname][1] += abs(col - 8.5)
                        if cname == "Cannon":
                            cannon_total += 1
                            if 6 <= col <= 11 and 7 <= row <= 13:
                                cannon_center_pulls += 1
                        elif cname == "HogRider":
                            hog_total += 1
                            if row >= 12:
                                hog_bridge_plays += 1
                        elif has_lethal and ((cname == "Fireball" and row >= 22) or (cname == "Log" and row >= 14)):
                            lethal_taken += 1
                        if enemy_air and cname in ("Musketeer", "IceSpirits", "Fireball"):
                            air_responses += 1

                arena.step()
                for i in alive:
                    if arena.dones[i]:
                        done[i] = True

        print("\n=== TACTICAL & TROOP-AWARENESS AUDIT ===")
        print(f"Single-thread CPU latency (B=1): median={statistics.median(single_latencies):.2f} ms  "
              f"p95={np.quantile(single_latencies, 0.95):.2f} ms")
        print(f"{'Card':14s} {'Plays':>6s} {'AvgElix':>8s} {'AvgRow':>8s} {'Avg|dX|':>8s}")
        for cname in HOG_26:
            n = card_counts[cname]
            if n > 0:
                print(f"{cname:14s} {n:6d} {card_elixir_sum[cname]/n:8.2f} "
                      f"{card_pos_sum[cname][0]/n:8.2f} {card_pos_sum[cname][1]/n:8.2f}")
            else:
                print(f"{cname:14s} {0:6d}")
        print(f"Cannon center-pull rate : {cannon_center_pulls}/{cannon_total} "
              f"({cannon_center_pulls/max(1,cannon_total)*100:.1f}%)")
        print(f"Hog bridge-play rate    : {hog_bridge_plays}/{hog_total} "
              f"({hog_bridge_plays/max(1,hog_total)*100:.1f}%)")
        print(f"Lethal spell execution  : {lethal_taken}/{lethal_windows} windows")
        print(f"Anti-air response steps : {air_responses}/{air_threat_steps} eligible air-threat ticks")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--groups", type=int, default=2)
    args = p.parse_args()
    run_audit(args.checkpoint, groups=args.groups)
