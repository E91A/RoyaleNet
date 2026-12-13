"""Live NullsAI runner powered by RoyaleNet (troop-aware FAIR actor-critic).

Drop-in replacement for `memory_runner/run.py` that uses a single self-contained
RoyaleNet checkpoint (~3 MB) with zero dependency on the legacy model,
cochon123/clash-royale-ai, CRForge JVM, or heuristic lookup tables.

Usage (from NullsAI repo root):
    python memory_runner/run_royalenet.py \
        --firstlight D:/FirstLight \
        --player-tag YOUR_PLAYER_TAG \
        --checkpoint models/royalenet/royalenet_hog26_v1.pt \
        --log .runtime/match-01.jsonl
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from runtime import ADB, REPO, account_id, bridge, configure

# Ensure NullsAI repository root (containing `clash_ai/`) is importable
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def quick_lookup_seconds(wait: float, kickoff_signaled: bool, indexed: bool = False) -> float:
    return min(20.0, wait) if kickoff_signaled and not indexed else wait


def observe_stable_frame(client, cursor, deadline, stop_file, log):
    from native_runner.live_probe.memory_types import InconsistentBattleFrame

    failures = 0
    started = time.monotonic()
    while True:
        try:
            frame = client.observe(cursor)
        except InconsistentBattleFrame as exc:
            failures += 1
            if failures == 1 or failures % 10 == 0:
                log("waiting_for_coherent_frame", attempts=failures, reason=str(exc))
            remaining = deadline - time.monotonic()
            if remaining <= 0 or stop_file.exists():
                return None
            time.sleep(min(0.1 * failures, 0.5, remaining))
            if time.monotonic() >= deadline or stop_file.exists():
                return None
            continue
        if failures:
            log(
                "coherent_frame_restored",
                tick=frame["tick"],
                attempts=failures,
                elapsed_ms=round((time.monotonic() - started) * 1000.0, 1),
            )
        return frame


def main() -> None:
    p = argparse.ArgumentParser(description="Run RoyaleNet live in an authorized NullsAI environment.")
    p.add_argument("--player-tag", required=True)
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=REPO / "models" / "royalenet" / "royalenet_hog26_v1.pt")
    p.add_argument("--wait", type=float, default=65.0)
    p.add_argument("--observe-only", action="store_true")
    p.add_argument("--placement-input", choices=("drag", "tap"), default="drag")
    p.add_argument("--without-clock-cache", action="store_true")
    p.add_argument("--start-signal", type=Path)
    p.add_argument("--serial", default="127.0.0.1:16416")
    p.add_argument("--adb", type=Path, default=ADB)
    p.add_argument("--port", type=int, default=26842)
    p.add_argument("--firstlight", type=Path, default=REPO / ".runtime/firstlight")
    p.add_argument("--decision-ticks", type=int, default=8, help="Minimum ticks between decisions (default 8 = 0.4s)")
    args = p.parse_args()

    configure(args.firstlight, reference=None)
    from support import limit_cpu

    limit_cpu()
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    from native_runner.live_probe.external_memory import ExternalMemoryError
    from native_runner.live_probe.live_contracts import LiveLadderError
    from native_runner.live_probe.live_observation import LiveObservationBuilder

    builder = LiveObservationBuilder(allow_unknown_entities=True)
    costs = {i: int(spec.elixir_cost) for i, spec in builder.bundle.card_specs.items() if spec.elixir_cost is not None}

    actor = None
    if not args.observe_only:
        from clash_ai.nullsai_adapter import NeuralMemoryPolicy

        actor = NeuralMemoryPolicy(
            builder,
            args.checkpoint,
            adb=args.adb,
            serial=args.serial,
            placement_input=args.placement_input,
            repo_root=REPO,
            deterministic=True,
            decision_ticks=args.decision_ticks,
        )

    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("x", encoding="utf-8") as stream, bridge(args, costs) as client:

        def log(event: str, **fields) -> None:
            row = json.dumps(dict(event=event, **fields))
            print(row, file=stream, flush=True)
            if event in {"ready", "armed", "first_observation", "complete", "unavailable", "ended"}:
                print(row, flush=True)

        if args.without_clock_cache:
            client.reader._clock_hint = None
        preparation = time.monotonic()
        prepare = args.start_signal or not getattr(client.reader, "_clock_hint", None)
        candidates = client.reader.prepare_kickoff() if prepare else 0
        log(
            "ready",
            reader="NullsAI/native_runner",
            policy="RoyaleNet",
            checkpoint=str(args.checkpoint) if not args.observe_only else None,
            mode="observe" if args.observe_only else "play",
            lobby_candidates=candidates,
            preparation_ms=round((time.monotonic() - preparation) * 1000.0, 1),
            placement_input=None if args.observe_only else args.placement_input,
        )

        if args.start_signal:
            while not args.start_signal.exists():
                if args.log.with_suffix(".STOP").exists():
                    return
                time.sleep(0.05)

        attach_start = time.monotonic()
        deadline = attach_start + args.wait
        quick_until = attach_start + quick_lookup_seconds(args.wait, args.start_signal is not None, indexed=bool(candidates))
        full_attempts = 0
        arm_errors: dict[str, int] = {}
        while True:
            if args.log.with_suffix(".STOP").exists():
                return
            probe_start = time.monotonic()
            quick = probe_start < quick_until
            if not quick:
                full_attempts += 1
                log("full_lookup", attempt=full_attempts, elapsed_ms=round((probe_start - attach_start) * 1000.0, 1))
            try:
                layout = client.arm(account_id(args.player_tag), quick=quick)
                break
            except ExternalMemoryError as exc:
                reason = str(exc)
                arm_errors[reason] = arm_errors.get(reason, 0) + 1
                if arm_errors[reason] == 1 or arm_errors[reason] % 5 == 0:
                    log("waiting", reason=reason, attempt=arm_errors[reason])
                if not quick:
                    if not args.start_signal or full_attempts >= 2 or time.monotonic() >= deadline:
                        log("unavailable", reasons=arm_errors)
                        return
                    quick_until = min(deadline, time.monotonic() + 1.0)
                time.sleep(min(0.06 if args.start_signal else 0.2, max(0.0, deadline - time.monotonic())))

        armed_at = time.monotonic()
        log(
            "armed",
            attach_ms=round((armed_at - probe_start) * 1000.0, 1),
            from_start_ms=round((armed_at - attach_start) * 1000.0, 1),
            source=client.reader.discovery_source,
            native_local_owner=layout.native_local_owner,
        )

        cursor = 0
        previous = -1
        generation = None
        count = 0
        timings: list[float] = []
        last_advance = time.monotonic()
        waiting_for_hand = False
        deadline = time.monotonic() + (30.0 if args.observe_only else 370.0)
        stop_file = args.log.with_suffix(".STOP")

        while time.monotonic() < deadline and not stop_file.exists():
            start = time.monotonic()
            try:
                raw = observe_stable_frame(client, cursor, deadline, stop_file, log)
                if raw is None:
                    break
            except ExternalMemoryError as exc:
                hand_error = str(exc) in {"local hand vector is not readable", "local cycle vector is not readable"}
                if hand_error and not waiting_for_hand:
                    log("waiting_for_hand", reason=str(exc))
                    waiting_for_hand = True
                if time.monotonic() - last_advance > (20.0 if hand_error else 4.0):
                    log("unavailable", reason=str(exc))
                    return
                time.sleep(0.35 if hand_error else (0.04 if count == 0 else 0.2))
                continue

            tick = raw["tick"]
            if raw["players"][0]["accountId"] != account_id(args.player_tag) or (generation is not None and raw["generation"] != generation) or tick < previous:
                raise ValueError("Battle identity or clock changed")
            generation = raw["generation"]
            if tick == previous:
                if time.monotonic() - last_advance > 4.0:
                    log("unavailable", reason="frozen battle clock")
                    return
                time.sleep(0.2)
                continue

            read_ms = (time.monotonic() - start) * 1000.0
            try:
                obs = builder.build(raw)
            except LiveLadderError as exc:
                if str(exc) not in {"a public tower has no exact HP", "the first live frame does not contain all six towers"}:
                    log("unavailable", reason=str(exc), tick=tick)
                    raise
                if time.monotonic() - last_advance > 4.0:
                    log("unavailable", reason=str(exc), tick=tick)
                    return
                time.sleep(0.12)
                continue

            previous = tick
            if waiting_for_hand:
                log("hand_restored", tick=tick)
                waiting_for_hand = False
            last_advance = time.monotonic()
            cursor = raw["eventCursor"]
            ms = (time.monotonic() - start) * 1000.0
            timings.append(ms)
            count += 1
            if count == 1:
                log(
                    "first_observation",
                    from_lookup_ms=round((time.monotonic() - probe_start) * 1000.0, 1),
                    read_ms=round(read_ms, 1),
                    build_ms=round(ms - read_ms, 1),
                    from_start_ms=round((time.monotonic() - attach_start) * 1000.0, 1),
                    tick=tick,
                )

            enemy = [e for e in obs.entities if e.owner == 1 and e.entity_kind in {"troop", "building"} and e.visible]
            own = raw["players"][0]
            log(
                "snapshot",
                tick=tick,
                hand=own["hand"],
                elixir=own["elixir"],
                enemies=[dict(id=e.entity_id, card=e.card_id, kind=e.entity_kind, xy=e.position, hp=e.hitpoints) for e in enemy],
                towers=[(t.owner, t.tower_kind, t.hitpoints) for t in obs.towers],
                snapshot_ms=round(ms, 2),
            )

            if obs.terminal.ended or (args.observe_only and count >= 4 and enemy):
                if actor is not None:
                    actor.record_receipts(obs, log)
                log(
                    "complete",
                    snapshots=count,
                    median_snapshot_ms=round(statistics.median(timings), 2),
                    crowns=[p.crowns for p in obs.players],
                    opponent_cards=list(actor.inputs.seen) if actor else None,
                )
                return

            if actor is not None:
                actor.step(raw, obs, cursor, log)

            interval = 0.30 if (builder.pending or any(e.position[1] <= 21000 for e in enemy)) else 0.45
            time.sleep(max(0.0, interval - (time.monotonic() - start)))

        log("ended", snapshots=count)


if __name__ == "__main__":
    main()
