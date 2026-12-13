"""Drop-in NullsAI live policy adapter for RoyaleNet.

Plugs cleanly into NullsAI's `memory_runner/run.py` (using ONLY the exact FAIR
ObservationV1 from `native_runner/live_probe/live_observation.py`), with zero
dependency on the old model, cochon123/clash-royale-ai, CRForge JVM, or lookup tables.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from .model import RoyaleNet, RoyaleNetConfig
from .obs_extractor import COLS, extract_from_nullsai
from .stat_catalog import StatCatalog


class PublicElixirTracker:
    """Tracks opponent public elixir and revealed cards strictly from FAIR public events."""

    def __init__(self, card_specs: Any) -> None:
        self.card_specs = card_specs
        self.seen: list[str] = []
        self.seen_events: set[int] = set()
        self.enemy_elixir: float | None = None
        self.last_tick: int | None = None

    def card_name(self, card_id: int) -> str:
        sp = self.card_specs.get(int(card_id))
        return sp.name if sp is not None else f"unknown-{card_id}"

    def reset(self) -> None:
        self.seen.clear()
        self.seen_events.clear()
        self.enemy_elixir = None
        self.last_tick = None

    def update(self, raw: dict[str, Any], obs: Any) -> float:
        tick = int(obs.tick)
        if self.enemy_elixir is None or self.last_tick is None or tick < self.last_tick:
            self.enemy_elixir = float(obs.players[0].elixir_exact)
            self.last_tick = tick
        else:
            dt = tick - self.last_tick
            if dt > 0:
                rate = float(obs.time.elixir_multiplier) * 0.05 / 2.8
                self.enemy_elixir = min(10.0, self.enemy_elixir + dt * rate)
            self.last_tick = tick

        for ev in raw.get("events", ()):
            seq = int(ev.get("sequence", -1))
            if seq in self.seen_events:
                continue
            self.seen_events.add(seq)
            if int(ev.get("owner", -1)) == 1:
                cname = self.card_name(int(ev["cardId"]))
                if cname not in self.seen:
                    self.seen.append(cname)
                cost = float(ev.get("cost", 0))
                self.enemy_elixir = max(0.0, self.enemy_elixir - cost)
        return float(self.enemy_elixir)


class NeuralMemoryPolicy:
    """Drop-in replacement for NullsAI's MemoryPolicy powered by RoyaleNet."""

    def __init__(
        self,
        builder: Any,
        checkpoint_path: str | Path,
        controller: Any | None = None,
        *,
        adb: Path | None = None,
        serial: str = "127.0.0.1:16416",
        placement_input: str = "drag",
        repo_root: Path | None = None,
        deterministic: bool = True,
        decision_ticks: int = 8,
    ) -> None:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg = RoyaleNetConfig(**ckpt["model_config"])
        self.model = RoyaleNet(cfg)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.catalog = StatCatalog.from_dict(ckpt["stat_catalog"])
        self.meta = ckpt.get("meta", {})

        self.builder = builder
        self.inputs = PublicElixirTracker(builder.bundle.card_specs)
        self.deterministic = deterministic
        self.decision_ticks = decision_ticks
        self.h = self.model.initial_state(1)
        self.episode_id: str | None = None
        self.last_decision = -20
        self.elixir_cap: float | None = None
        self.elixir_tick = 0
        self.balance_settles_at = 0
        self.deployments: list[tuple[int, int, tuple[int, int], set[int]]] = []

        # Compatibility attributes for NullsAI run.py ready-log
        self.responses = None
        self.bush_response = None
        self.context = None
        self.match_strategy = None
        self.rollout_head = None
        self.forecast = None

        if controller is None:
            from native_runner.live_probe.live_actions import AdbTouchController, LivePlayDispatcher, TouchLayout
            root = repo_root or Path(__file__).resolve().parents[1]
            layout = TouchLayout.load(root / "native_runner/live_probe/mumu_900x1600.json")
            controller = AdbTouchController(adb, serial, layout, placement_input=placement_input)
            controller.verify()
            self.dispatch = LivePlayDispatcher(builder, controller)
        elif hasattr(controller, "submit"):
            self.dispatch = controller
        else:
            from native_runner.live_probe.live_actions import LivePlayDispatcher
            self.dispatch = LivePlayDispatcher(builder, controller)

    def reset_episode(self, episode_id: str | None = None) -> None:
        self.episode_id = episode_id
        self.h.zero_()
        self.inputs.reset()
        self.last_decision = -20
        self.elixir_cap = None
        self.elixir_tick = 0
        self.balance_settles_at = 0
        self.deployments.clear()

    def _update_elixir(self, obs: Any) -> None:
        raw = float(obs.players[0].elixir_exact)
        if self.elixir_cap is None or (not self.builder.pending and obs.tick >= self.balance_settles_at):
            self.elixir_cap = raw
        else:
            elapsed = max(0, int(obs.tick) - self.elixir_tick)
            regenerated = elapsed * 0.05 * float(obs.time.elixir_multiplier) / 2.8
            self.elixir_cap = min(raw, self.elixir_cap + regenerated)
        self.elixir_tick = int(obs.tick)

    def _observe_deployments(self, obs: Any, log: Any) -> None:
        remaining = []
        for tick, card_id, grid, prev_ids in self.deployments:
            spawned = [
                e for e in obs.entities
                if e.owner == 0 and e.card_id == card_id and e.entity_id not in prev_ids
                and e.entity_kind in {"building", "troop"} and e.hitpoints is not None and e.hitpoints > 0
            ]
            if spawned:
                first = min(spawned, key=lambda e: e.entity_id)
                log(
                    "deployment_observed", tick=obs.tick, requested_tick=tick,
                    card=self.inputs.card_name(card_id), target_grid=grid,
                    position=first.position, kind=first.entity_kind,
                )
            elif obs.tick - tick <= 60:
                remaining.append((tick, card_id, grid, prev_ids))
        self.deployments = remaining

    def record_receipts(self, obs: Any, log: Any) -> None:
        for item, status in self.builder.receipts:
            if status == "confirmed":
                self.balance_settles_at = int(obs.tick) + 8
            log(
                "receipt", tick=obs.tick, requested_tick=item.requested_tick,
                status=status, card=self.inputs.card_name(item.action.card_id),
            )

    @torch.inference_mode()
    def decide(self, obs: Any, est_enemy_elixir: float) -> tuple[int, int, int, float]:
        """Pure decision step returning (card_choice, row, col, v_fair)."""
        if obs.episode_id != self.episode_id:
            self.episode_id = obs.episode_id
            self.h.zero_()

        feats = extract_from_nullsai(
            obs, self.builder.bundle, self.catalog,
            est_enemy_elixir=est_enemy_elixir, elixir_cap=self.elixir_cap,
        )
        _, card_ch, tile_ch, _, val, next_h = self.model.act(
            torch.from_numpy(feats["board"]),
            torch.from_numpy(feats["entities"]),
            torch.from_numpy(feats["entity_ids"]),
            torch.from_numpy(feats["entity_mask"]),
            torch.from_numpy(feats["hand_feats"]),
            torch.from_numpy(feats["hand_ids"]),
            torch.from_numpy(feats["globals"]),
            torch.from_numpy(feats["slot_mask"]),
            torch.from_numpy(feats["tile_masks"]),
            self.h,
            deterministic=self.deterministic,
        )
        self.h = next_h
        c = int(card_ch.item())
        t = int(tile_ch.item())
        row, col = divmod(t, COLS)
        return c, row, col, float(val.item())

    def step(self, raw: dict[str, Any], obs: Any, cursor: int, log: Any) -> None:
        if obs.episode_id != self.episode_id:
            self.reset_episode(obs.episode_id)
        est_enemy_elixir = self.inputs.update(raw, obs)
        self._observe_deployments(obs, log)
        self.record_receipts(obs, log)
        self._update_elixir(obs)

        if int(obs.tick) - self.last_decision < self.decision_ticks:
            return
        self.last_decision = int(obs.tick)

        t0 = time.perf_counter()
        card_ch, row, col, v_est = self.decide(obs, est_enemy_elixir)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        own = obs.players[0]
        hand_names = [self.inputs.card_name(cid) for cid in own.hand]
        if card_ch == 0:
            log(
                "decision", tick=obs.tick, hand=hand_names, elixir=own.elixir_exact,
                spendable_elixir=round(self.elixir_cap or own.elixir_exact, 3),
                est_enemy_elixir=round(est_enemy_elixir, 2),
                planner="royalenet_v1", reason="wait", card="", target=None,
                value=round(v_est, 3), inference_ms=round(infer_ms, 3),
            )
            return

        slot = card_ch - 1
        card_id = int(own.hand[slot])
        cname = self.inputs.card_name(card_id)
        sp = self.builder.bundle.card_specs.get(card_id)
        cost = float(sp.elixir_cost) if (sp and sp.elixir_cost is not None) else self.catalog.cost_by_name.get(cname, 3.0)

        log(
            "decision", tick=obs.tick, hand=hand_names, elixir=own.elixir_exact,
            spendable_elixir=round(self.elixir_cap or own.elixir_exact, 3),
            est_enemy_elixir=round(est_enemy_elixir, 2),
            planner="royalenet_v1", reason="neural_play", card=cname,
            target=[col * 1000 + 500, row * 1000 + 500],
            value=round(v_est, 3), inference_ms=round(infer_ms, 3),
        )

        from native_runner.contracts import ActionKind, ActionV1, TargetKind
        action = ActionV1(
            owner=0, kind=ActionKind.PLAY_CARD, hand_slot=slot, card_id=card_id,
            target_kind=TargetKind.GRID, target_grid=(col, row),
        )
        t_send = time.perf_counter()
        self.dispatch.submit(obs, cursor, (action,), None)
        if self.elixir_cap is not None:
            self.elixir_cap = max(0.0, self.elixir_cap - cost)
        log(
            "touch_sent", tick=obs.tick, card=cname, target_grid=action.target_grid,
            dispatch_ms=round((time.perf_counter() - t_send) * 1000.0, 1),
        )
        if sp is None or sp.kind.value != "spell":
            prev_ids = {e.entity_id for e in obs.entities if e.owner == 0 and e.card_id == card_id}
            self.deployments.append((int(obs.tick), card_id, action.target_grid, prev_ids))
