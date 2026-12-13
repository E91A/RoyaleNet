"""Diverse scripted opponent personalities built on CRForge's FAIR ScriptedBot.

Exposes our Hog 2.6 agent to varied tempos, aggression levels, defensive geometries,
spell thresholds, and stochastic human-like placement jitter so it never overfits
to a single deterministic script.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from crforge_env import ScriptedBot


@dataclass(frozen=True)
class BotStyle:
    name: str
    attack_elixir: float = 9.0
    support_elixir: float = 4.0
    defend_row: int = 4
    building_row: int = 10
    back_row: int = 1
    spell_targets: int = 2
    spell_worth: float = 1.0
    lane_flip_prob: float = 0.0
    jitter_prob: float = 0.0
    jitter_radius: int = 1
    skip_prob: float = 0.0


BOT_STYLES: dict[str, BotStyle] = {
    "standard": BotStyle("standard"),
    "aggro_rush": BotStyle(
        "aggro_rush", attack_elixir=6.0, support_elixir=3.0, defend_row=7,
        building_row=11, back_row=10, spell_targets=2, spell_worth=0.85,
        lane_flip_prob=0.20, jitter_prob=0.10, jitter_radius=1,
    ),
    "patient_beatdown": BotStyle(
        "patient_beatdown", attack_elixir=9.6, support_elixir=4.5, defend_row=4,
        building_row=9, back_row=1, spell_targets=2, spell_worth=1.25,
        lane_flip_prob=0.10, jitter_prob=0.05, jitter_radius=1,
    ),
    "split_lane": BotStyle(
        "split_lane", attack_elixir=7.5, support_elixir=3.5, defend_row=6,
        building_row=10, back_row=4, spell_targets=2, spell_worth=1.0,
        lane_flip_prob=0.50, jitter_prob=0.15, jitter_radius=2,
    ),
    "high_defense": BotStyle(
        "high_defense", attack_elixir=8.0, support_elixir=3.5, defend_row=11,
        building_row=12, back_row=5, spell_targets=2, spell_worth=0.95,
        lane_flip_prob=0.25, jitter_prob=0.10, jitter_radius=1,
    ),
    "spell_heavy": BotStyle(
        "spell_heavy", attack_elixir=8.5, support_elixir=4.0, defend_row=5,
        building_row=10, back_row=2, spell_targets=1, spell_worth=0.72,
        lane_flip_prob=0.15, jitter_prob=0.08, jitter_radius=1,
    ),
    "fast_cycle": BotStyle(
        "fast_cycle", attack_elixir=6.8, support_elixir=2.8, defend_row=8,
        building_row=11, back_row=8, spell_targets=2, spell_worth=0.9,
        lane_flip_prob=0.30, jitter_prob=0.12, jitter_radius=1,
    ),
    "noisy_ladder": BotStyle(
        "noisy_ladder", attack_elixir=7.2, support_elixir=3.2, defend_row=6,
        building_row=10, back_row=6, spell_targets=1, spell_worth=0.85,
        lane_flip_prob=0.40, jitter_prob=0.25, jitter_radius=2,
    ),
    "curriculum_easy": BotStyle(
        "curriculum_easy", attack_elixir=8.5, support_elixir=4.5, defend_row=4,
        building_row=9, back_row=2, spell_targets=2, spell_worth=1.1,
        lane_flip_prob=0.25, jitter_prob=0.20, jitter_radius=2, skip_prob=0.45,
    ),
}

STYLE_NAMES = [k for k in BOT_STYLES.keys() if k != "curriculum_easy"]
# Training weights: 30% exact benchmark standard + 70% diverse tactical playstyles
STYLE_WEIGHTS = np.array([0.30, 0.14, 0.10, 0.12, 0.10, 0.08, 0.08, 0.08], dtype=np.float64)
STYLE_WEIGHTS /= STYLE_WEIGHTS.sum()


class StyledScriptedBot:
    """Wrapper around CRForge ScriptedBot implementing diverse playstyles & jitter."""

    def __init__(self, style: BotStyle) -> None:
        self.style = style
        self.bot = ScriptedBot(
            attack_elixir=int(round(style.attack_elixir * 10_000)),
            support_elixir=int(round(style.support_elixir * 10_000)),
            defend_row=style.defend_row,
            building_row=style.building_row,
            back_row=style.back_row,
            spell_targets=style.spell_targets,
            spell_worth=style.spell_worth,
        )
        self.schema: Any = None

    def bind(self, arena: Any) -> "StyledScriptedBot":
        self.bot.bind(arena)
        self.schema = arena.schema
        return self

    def __call__(self, obs: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> int:
        if self.style.skip_prob > 0.0 and rng.random() < self.style.skip_prob:
            return self.schema.wait
        action = int(self.bot(obs, mask, rng))
        if action <= 0 or (self.style.lane_flip_prob <= 0.0 and self.style.jitter_prob <= 0.0):
            return action
        s = self.schema
        tiles = s.cols * s.rows
        if action >= 1 + 4 * tiles:
            return action
        idx = action - 1
        slot = idx // tiles
        tile = idx % tiles
        row, col = divmod(tile, s.cols)

        # Optional opposite-lane flip on offensive plays (high rows) to create split-lane pressure
        if self.style.lane_flip_prob > 0.0 and row >= 11 and rng.random() < self.style.lane_flip_prob:
            flipped_col = s.cols - 1 - col
            cand = 1 + slot * tiles + row * s.cols + flipped_col
            if mask[cand]:
                col = flipped_col
                action = cand

        # Optional small spatial jitter so our agent never memorizes exact single-tile scripts
        if self.style.jitter_prob > 0.0 and rng.random() < self.style.jitter_prob:
            r = self.style.jitter_radius
            dr = int(rng.integers(-r, r + 1))
            dc = int(rng.integers(-r, r + 1))
            nr = max(0, min(s.rows - 1, row + dr))
            nc = max(0, min(s.cols - 1, col + dc))
            cand = 1 + slot * tiles + nr * s.cols + nc
            if mask[cand]:
                action = cand
        return action


def build_styled_bots(arena: Any) -> dict[str, StyledScriptedBot]:
    return {name: StyledScriptedBot(style).bind(arena) for name, style in BOT_STYLES.items()}
