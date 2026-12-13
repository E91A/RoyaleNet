"""Fast vectorized evaluation harness for Hog 2.6 across the 16-deck NullsAI benchmark,
8 strictly held-out unseen decks, and head-to-head neural checkpoint tournaments.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from crforge_env import LadderConfig, ScriptedBot, VectorBattle

from .decks import BENCHMARK_16_DECKS, HOG_26, HOLDOUT_8_DECKS
from .model import RoyaleNet, RoyaleNetConfig
from .obs_extractor import CRForgeExtractor
from .opponents import BOT_STYLES, StyledScriptedBot
from .stat_catalog import StatCatalog


@torch.inference_mode()
def evaluate_suite(
    model: RoyaleNet,
    arena: VectorBattle,
    extractor: CRForgeExtractor,
    decks: dict[str, list[str]],
    *,
    groups: int = 4,
    start_seed: int = 9_100_000,
    opponent_bot: Any | None = None,
    opponent_model: RoyaleNet | None = None,
    player_deck: list[str] = HOG_26,
    deterministic: bool = True,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Run paired both-seat matches across all decks in `decks` using vectorized arena.

    Each group plays every deck from both seat 0 and seat 1 with identically shuffled hands,
    matching the exact NullsAI 16-deck evaluation methodology.
    """
    was_training = model.training
    model.eval()
    if opponent_model is not None:
        opponent_model.eval()
    arena.set_autoreset(True)

    if opponent_bot is None and opponent_model is None:
        opponent_bot = ScriptedBot()
        opponent_bot.bind(arena)

    # Build match schedule: list of (seed, seat, matchup_name, opp_deck)
    schedule: list[tuple[int, int, str, list[str]]] = []
    deck_items = list(decks.items())
    for g in range(groups):
        for j, (mname, odeck) in enumerate(deck_items):
            seed = start_seed + g * 100 + j
            for seat in (0, 1):
                schedule.append((seed, seat, mname, odeck))

    N = arena.count
    s = arena.schema
    per_deck: dict[str, dict[str, Any]] = {
        mname: {
            "games": 0, "wins": 0, "losses": 0, "draws": 0,
            "weakest_princess_sum": 0.0, "own_crowns": 0, "enemy_crowns": 0,
            "ticks_sum": 0, "plays": 0, "decisions": 0,
        }
        for mname in decks
    }
    card_plays = Counter()
    total_faults = 0
    t0 = time.perf_counter()

    # Process schedule in batches of size N
    for batch_start in range(0, len(schedule), N):
        chunk = schedule[batch_start : batch_start + N]
        active_n = len(chunk)
        # Pad unused slots with dummy first match
        padded = chunk + [chunk[0]] * (N - active_n)

        seeds = []
        decks0 = []
        decks1 = []
        seats = np.zeros(N, dtype=np.int32)
        for i, (seed, seat, _, odeck) in enumerate(padded):
            rng = random.Random(seed)
            d_own = list(player_deck)
            d_opp = list(odeck)
            rng.shuffle(d_own)
            rng.shuffle(d_opp)
            seeds.append(seed)
            seats[i] = seat
            decks0.append(d_opp if seat == 1 else d_own)
            decks1.append(d_own if seat == 1 else d_opp)

        arena.reset(seeds, decks0, decks1)
        h_own = model.initial_state(N)
        h_opp = opponent_model.initial_state(N) if opponent_model is not None else None
        bot_rngs = [np.random.default_rng(seed) for seed in seeds]
        finished = np.zeros(N, dtype=bool)
        finished[active_n:] = True
        env_idx = np.arange(N)

        while not finished.all():
            alive_idx = np.flatnonzero(~finished)
            own_obs = arena.observations[alive_idx, seats[alive_idx]]
            own_msk = arena.masks[alive_idx, seats[alive_idx]]

            feats = extractor.extract(own_obs, own_msk, compute_priv=False, compute_potentials=False)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                env_act, card_ch, _, _, _, next_h = model.act(
                    torch.from_numpy(feats["board"]),
                    torch.from_numpy(feats["entities"]),
                    torch.from_numpy(feats["entity_ids"]),
                    torch.from_numpy(feats["entity_mask"]),
                    torch.from_numpy(feats["hand_feats"]),
                    torch.from_numpy(feats["hand_ids"]),
                    torch.from_numpy(feats["globals"]),
                    torch.from_numpy(feats["slot_mask"]),
                    torch.from_numpy(feats["tile_masks"]),
                    h_own[alive_idx],
                    deterministic=deterministic,
                )
            h_own[alive_idx] = next_h
            own_actions_np = env_act.numpy()
            card_ch_np = card_ch.numpy()

            arena.actions.fill(0)
            for k, i in enumerate(alive_idx):
                seat = int(seats[i])
                act_i = int(own_actions_np[k])
                arena.actions[i, seat] = act_i
                mname = padded[i][2]
                per_deck[mname]["decisions"] += 1
                if card_ch_np[k] > 0:
                    per_deck[mname]["plays"] += 1
                    slot = int(card_ch_np[k] - 1)
                    cid = int(arena.observations[i, seat, s.header["hand_card"][slot]])
                    if 0 <= cid < len(arena.vocabulary):
                        card_plays[arena.vocabulary[cid]] += 1

            # Opponent actions
            if opponent_model is not None:
                opp_obs = arena.observations[alive_idx, 1 - seats[alive_idx]]
                opp_msk = arena.masks[alive_idx, 1 - seats[alive_idx]]
                ofeats = extractor.extract(opp_obs, opp_msk, compute_priv=False, compute_potentials=False)
                with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    o_act, _, _, _, _, next_ho = opponent_model.act(
                        torch.from_numpy(ofeats["board"]),
                        torch.from_numpy(ofeats["entities"]),
                        torch.from_numpy(ofeats["entity_ids"]),
                        torch.from_numpy(ofeats["entity_mask"]),
                        torch.from_numpy(ofeats["hand_feats"]),
                        torch.from_numpy(ofeats["hand_ids"]),
                        torch.from_numpy(ofeats["globals"]),
                        torch.from_numpy(ofeats["slot_mask"]),
                        torch.from_numpy(ofeats["tile_masks"]),
                        h_opp[alive_idx],
                        deterministic=deterministic,
                    )
                h_opp[alive_idx] = next_ho
                o_act_np = o_act.numpy()
                for k, i in enumerate(alive_idx):
                    arena.actions[i, 1 - int(seats[i])] = int(o_act_np[k])
            else:
                for i in alive_idx:
                    opp_seat = 1 - int(seats[i])
                    arena.actions[i, opp_seat] = opponent_bot(
                        arena.observations[i, opp_seat], arena.masks[i, opp_seat], bot_rngs[i]
                    )

            arena.step()

            for i in alive_idx:
                if not arena.dones[i]:
                    continue
                finished[i] = True
                info = arena.info(int(i))
                if info["fault"] or info["illegal_0"] or info["illegal_1"]:
                    total_faults += 1
                    continue
                seat = int(seats[i])
                mname = padded[i][2]
                rec = per_deck[mname]
                rec["games"] += 1
                if info["winner"] == seat:
                    rec["wins"] += 1
                elif info["winner"] == s.winner_draw:
                    rec["draws"] += 1
                else:
                    rec["losses"] += 1
                view = arena.observations[i, seat]
                ol = max(0, int(s.field(view, "own_left_hp")))
                or_ = max(0, int(s.field(view, "own_right_hp")))
                rec["weakest_princess_sum"] += min(ol, or_)
                rec["own_crowns"] += int(s.field(view, "crowns"))
                rec["enemy_crowns"] += int(s.field(view, "crowns_enemy"))
                rec["ticks_sum"] += int(s.field(view, "tick"))

    elapsed = time.perf_counter() - t0
    arena.set_autoreset(False)
    if was_training:
        model.train()

    total_games = sum(r["games"] for r in per_deck.values())
    total_wins = sum(r["wins"] for r in per_deck.values())
    total_draws = sum(r["draws"] for r in per_deck.values())
    total_losses = sum(r["losses"] for r in per_deck.values())
    win_rate = total_wins / max(1, total_games)
    score_rate = (total_wins + 0.5 * total_draws) / max(1, total_games)

    summary_decks = {}
    for mname, r in per_deck.items():
        g = max(1, r["games"])
        summary_decks[mname] = {
            "games": r["games"],
            "wins": r["wins"],
            "draws": r["draws"],
            "losses": r["losses"],
            "win_rate": round(r["wins"] / g, 4),
            "weakest_princess": round(r["weakest_princess_sum"] / g, 1),
            "crown_diff": round((r["own_crowns"] - r["enemy_crowns"]) / g, 2),
            "avg_seconds": round((r["ticks_sum"] / g) / 20.0, 1),
            "play_rate": round(r["plays"] / max(1, r["decisions"]), 4),
        }

    return {
        "games": total_games,
        "wins": total_wins,
        "draws": total_draws,
        "losses": total_losses,
        "faults": total_faults,
        "win_rate": round(win_rate, 4),
        "score_rate": round(score_rate, 4),
        "elapsed_s": round(elapsed, 2),
        "card_plays": dict(card_plays),
        "decks": summary_decks,
    }


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[RoyaleNet, StatCatalog, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = RoyaleNetConfig(**ckpt["model_config"])
    model = RoyaleNet(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    catalog = StatCatalog.from_dict(ckpt["stat_catalog"])
    return model, catalog, ckpt


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Evaluate a RoyaleNet checkpoint on 16-deck + 8-holdout benchmarks.")
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--install", default="crforge/env/build/install/env")
    p.add_argument("--tables", default="/home/bench/.crforge/tables/16.635.8")
    p.add_argument("--groups", type=int, default=12, help="12 groups x 2 seats = 24 games/deck (384 games on bench16)")
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--suite", choices=("bench16", "holdout8", "both"), default="both")
    p.add_argument("--opponent-style", default="standard", choices=list(BOT_STYLES.keys()))
    p.add_argument("--opponent-checkpoint", type=Path, default=None)
    p.add_argument("--start-seed", type=int, default=17_493_000)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    model, catalog, _ = load_checkpoint(args.checkpoint)
    opp_model = load_checkpoint(args.opponent_checkpoint)[0] if args.opponent_checkpoint else None

    with VectorBattle(
        args.envs, args.threads, install=args.install, tables=args.tables,
        config=LadderConfig(decision_ticks=10, level=11, tower_level=11, mask_version=2),
    ) as arena:
        ext = CRForgeExtractor(arena, catalog, decision_ticks=10)
        bot = None if opp_model is not None else StyledScriptedBot(BOT_STYLES[args.opponent_style]).bind(arena)
        report: dict[str, Any] = {"checkpoint": str(args.checkpoint), "groups": args.groups}

        if args.suite in ("bench16", "both"):
            res16 = evaluate_suite(
                model, arena, ext, BENCHMARK_16_DECKS,
                groups=args.groups, start_seed=args.start_seed,
                opponent_bot=bot, opponent_model=opp_model,
            )
            report["bench16"] = res16
            print(f"\n=== 16-DECK BENCHMARK ({res16['wins']}/{res16['games']} = {res16['win_rate']*100:.1f}%, "
                  f"draws={res16['draws']}, {res16['elapsed_s']}s) ===")
            for d, r in res16["decks"].items():
                print(f"  {d:20s}: {r['wins']:2d}/{r['games']:2d} ({r['win_rate']*100:5.1f}%)  "
                      f"weakP={r['weakest_princess']:6.1f}  crDiff={r['crown_diff']:+.2f}  play%={r['play_rate']*100:4.1f}%")
            print("  Card plays:", res16["card_plays"])

        if args.suite in ("holdout8", "both"):
            res8 = evaluate_suite(
                model, arena, ext, HOLDOUT_8_DECKS,
                groups=args.groups, start_seed=args.start_seed + 500_000,
                opponent_bot=bot, opponent_model=opp_model,
            )
            report["holdout8"] = res8
            print(f"\n=== 8-DECK UNSEEN HOLDOUT ({res8['wins']}/{res8['games']} = {res8['win_rate']*100:.1f}%, "
                  f"draws={res8['draws']}, {res8['elapsed_s']}s) ===")
            for d, r in res8["decks"].items():
                print(f"  {d:26s}: {r['wins']:2d}/{r['games']:2d} ({r['win_rate']*100:5.1f}%)  "
                      f"weakP={r['weakest_princess']:6.1f}  crDiff={r['crown_diff']:+.2f}")

        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
