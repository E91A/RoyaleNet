"""Static Level-11 combat stat catalog built directly from CRForge game tables.

Provides an identical 24-dim physical combat profile + canonical archetype ID
for every card, character, building, projectile, and area effect, shared 1:1
between CRForge training and NullsAI live inference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

STAT_DIM = 24
# Standard Clash Royale tournament level 11 scaling by rarity
# (approximate factor from base level-1 row values in game tables -> level 11)
RARITY_LV11_MULT = {
    "Common": 1.1 ** 10,      # Lv 1 -> 11 (+10 levels)
    "Rare": 1.1 ** 8,         # Lv 3 -> 11 (+8 levels)
    "Epic": 1.1 ** 5,         # Lv 6 -> 11 (+5 levels)
    "Legendary": 1.1 ** 2,    # Lv 9 -> 11 (+2 levels)
    "Champion": 1.0,          # Lv 11 -> 11 (+0 levels)
}


def _f(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    val = row.get(key)
    if val is None or val == "":
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _b(row: dict[str, Any], key: str) -> bool:
    val = row.get(key)
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.lower() in ("true", "1", "yes")
    return False


def _scale_lv11(base_val: float, rarity: str | None) -> float:
    if base_val <= 0.0:
        return 0.0
    mult = RARITY_LV11_MULT.get(str(rarity or "Common"), RARITY_LV11_MULT["Common"])
    return base_val * mult


class StatCatalog:
    """Maps CRForge row names & vocabulary IDs to 24-dim static combat profiles."""

    def __init__(
        self,
        *,
        stats_by_name: dict[str, list[float]],
        cost_by_name: dict[str, float],
        card_unit_by_name: dict[str, str],
        spell_tower_dmg_by_name: dict[str, float],
        canonical_id_by_name: dict[str, int],
        unit_cost_by_name: dict[str, float],
    ) -> None:
        self.stats_by_name = stats_by_name
        self.cost_by_name = cost_by_name
        self.card_unit_by_name = card_unit_by_name
        self.spell_tower_dmg_by_name = spell_tower_dmg_by_name
        self.canonical_id_by_name = canonical_id_by_name
        self.unit_cost_by_name = unit_cost_by_name
        self.num_canonical_ids = max(canonical_id_by_name.values(), default=0) + 1
        self._zero = [0.0] * STAT_DIM

    @classmethod
    def from_tables(cls, tables_dir: str | Path) -> "StatCatalog":
        root = Path(tables_dir)
        chars = json.loads((root / "characters.json").read_text(encoding="utf-8"))["rows"]
        bldgs = json.loads((root / "buildings.json").read_text(encoding="utf-8"))["rows"]
        projs = json.loads((root / "projectiles.json").read_text(encoding="utf-8"))["rows"]
        areas = json.loads((root / "area_effect_objects.json").read_text(encoding="utf-8"))["rows"]
        sp_chars = json.loads((root / "spells_characters.json").read_text(encoding="utf-8"))["rows"]
        sp_bldgs = json.loads((root / "spells_buildings.json").read_text(encoding="utf-8"))["rows"]
        sp_other = json.loads((root / "spells_other.json").read_text(encoding="utf-8"))["rows"]

        stats_by_name: dict[str, list[float]] = {}
        cost_by_name: dict[str, float] = {}
        card_unit_by_name: dict[str, str] = {}
        spell_tower_dmg_by_name: dict[str, float] = {}
        unit_cost_by_name: dict[str, float] = {}

        # First map summoned characters/buildings back to their card cost & spawn count
        summon_info: dict[str, tuple[float, float]] = {}  # unit_name -> (card_cost, spawn_count)
        for sp_table in (sp_chars, sp_bldgs):
            for cname, entry in sp_table.items():
                col = entry["columns"]
                cost = _f(col, "ManaCost", 3.0)
                cost_by_name[cname] = cost
                summon = str(col.get("SummonCharacter") or "")
                count = max(1.0, _f(col, "SummonNumber", 1.0))
                if summon:
                    card_unit_by_name[cname] = summon
                    # Prefer lowest cost / primary card mapping
                    if summon not in summon_info or cost < summon_info[summon][0]:
                        summon_info[summon] = (cost, count)
                    # Per-unit elixir worth for economy potential
                    per_unit = cost / count
                    if summon not in unit_cost_by_name or per_unit < unit_cost_by_name[summon]:
                        unit_cost_by_name[summon] = per_unit
                # Handle secondary summon (e.g. GoblinGang spears, Rascals girls)
                summon2 = str(col.get("SummonCharacterSecond") or "")
                count2 = max(0.0, _f(col, "SummonCharacterSecondCount", 0.0))
                if summon2 and count2 > 0:
                    total_n = count + count2
                    unit_cost_by_name.setdefault(summon2, cost / total_n)
                    summon_info.setdefault(summon2, (cost, total_n))

        def unit_damage_and_splash(col: dict[str, Any]) -> tuple[float, float, bool, bool]:
            """Extract raw damage, splash radius, attacks_ground, attacks_air."""
            rarity = col.get("Rarity", "Common")
            dmg = _f(col, "Damage", 0.0)
            splash = _f(col, "AreaDamageRadius", 0.0)
            atk_g = _b(col, "AttacksGround")
            atk_a = _b(col, "AttacksAir")
            proj_name = str(col.get("Projectile") or "")
            if proj_name and proj_name in projs:
                pcol = projs[proj_name]["columns"]
                prarity = pcol.get("Rarity") or rarity
                pdmg = _f(pcol, "Damage", 0.0)
                if pdmg > dmg:
                    dmg = pdmg
                    rarity = prarity
                psplash = _f(pcol, "Radius", 0.0)
                if psplash > splash:
                    splash = psplash
                if _b(pcol, "AoeToAir"):
                    atk_a = True
                if _b(pcol, "AoeToGround"):
                    atk_g = True
            return _scale_lv11(dmg, rarity), splash, atk_g, atk_a

        def build_unit_vec(
            name: str,
            col: dict[str, Any],
            *,
            is_building: bool,
            card_cost: float | None = None,
            spawn_count: float | None = None,
        ) -> list[float]:
            rarity = col.get("Rarity", "Common")
            hp = _scale_lv11(_f(col, "Hitpoints", 0.0), rarity)
            shield = _scale_lv11(_f(col, "ShieldHitpoints", 0.0), rarity)
            dmg, splash, atk_g, atk_a = unit_damage_and_splash(col)
            hit_ms = max(100.0, _f(col, "HitSpeed", 1500.0))
            hit_s = hit_ms / 1000.0
            dps = dmg / hit_s if dmg > 0 else 0.0
            rng_tiles = _f(col, "Range", 0.0) / 1000.0
            sight_tiles = _f(col, "SightRange", 5500.0) / 1000.0
            speed = 0.0 if is_building else _f(col, "Speed", 60.0)
            is_air = 1.0 if _f(col, "FlyingHeight", 0.0) > 0.0 else 0.0
            targets_bldg = 1.0 if (_b(col, "TargetOnlyBuildings") or (is_building and rng_tiles >= 11.0)) else 0.0
            has_shield = 1.0 if shield > 0.0 else 0.0
            has_charge = 1.0 if (_f(col, "ChargeRange", 0.0) > 0.0 or _b(col, "JumpEnabled")) else 0.0
            has_death = 1.0 if (
                _f(col, "DeathDamage", 0.0) > 0.0
                or bool(col.get("DeathSpawnCharacter"))
                or bool(col.get("DeathSpawnCharacter2"))
            ) else 0.0
            is_spawner_siege = 1.0 if (
                bool(col.get("SpawnCharacter"))
                or (is_building and rng_tiles >= 11.0)
                or (is_building and _f(col, "LifeTime", 0.0) > 0.0)
            ) else 0.0
            cost_val = card_cost if card_cost is not None else summon_info.get(name, (3.0, 1.0))[0]
            cnt_val = spawn_count if spawn_count is not None else summon_info.get(name, (3.0, 1.0))[1]
            return [
                min(cost_val, 10.0) / 10.0,
                0.0 if is_building else 1.0,
                1.0 if is_building else 0.0,
                0.0,  # is_spell
                is_air,
                targets_bldg,
                1.0 if atk_g else 0.0,
                1.0 if atk_a else 0.0,
                math.log1p(max(0.0, hp + shield)) / 9.0,
                math.log1p(max(0.0, dps)) / 7.0,
                math.log1p(max(0.0, dmg)) / 7.5,
                min(hit_s, 4.0) / 4.0,
                min(rng_tiles, 12.0) / 12.0,
                min(sight_tiles, 12.0) / 12.0,
                min(speed, 120.0) / 120.0,
                1.0 if splash > 0.0 else 0.0,
                min(splash / 1000.0, 5.0) / 5.0,
                math.log1p(max(1.0, cnt_val)) / 3.0,
                has_shield,
                has_charge,
                has_death,
                is_spawner_siege,
                0.0,  # spell_radius
                0.0,  # spell_tower_dmg
            ]

        # 1. Characters & Buildings
        for name, entry in chars.items():
            stats_by_name[name] = build_unit_vec(name, entry["columns"], is_building=False)
            if name not in unit_cost_by_name:
                # Derived spawned units (Golemite, LavaPups, BalloonBomb, Bats, Skeletons)
                hp_est = _scale_lv11(_f(entry["columns"], "Hitpoints", 100.0), entry["columns"].get("Rarity", "Common"))
                unit_cost_by_name[name] = max(0.25, min(4.0, hp_est / 650.0))

        for name, entry in bldgs.items():
            stats_by_name[name] = build_unit_vec(name, entry["columns"], is_building=True)
            if name not in unit_cost_by_name:
                unit_cost_by_name[name] = 3.0

        # 2. Troop & Building Cards (may have different row name than SummonCharacter, e.g. Skeletons -> Skeleton)
        for sp_table, is_bldg in ((sp_chars, False), (sp_bldgs, True)):
            for cname, entry in sp_table.items():
                col = entry["columns"]
                cost = _f(col, "ManaCost", 3.0)
                summon = str(col.get("SummonCharacter") or "")
                cnt = max(1.0, _f(col, "SummonNumber", 1.0)) + max(0.0, _f(col, "SummonCharacterSecondCount", 0.0))
                if summon and summon in (bldgs if is_bldg else chars):
                    ucol = (bldgs if is_bldg else chars)[summon]["columns"]
                    stats_by_name[cname] = build_unit_vec(
                        summon, ucol, is_building=is_bldg, card_cost=cost, spawn_count=cnt
                    )
                elif summon and summon in chars:
                    stats_by_name[cname] = build_unit_vec(
                        summon, chars[summon]["columns"], is_building=False, card_cost=cost, spawn_count=cnt
                    )
                elif cname not in stats_by_name:
                    stats_by_name[cname] = [min(cost, 10.0) / 10.0, 0.0 if is_bldg else 1.0, 1.0 if is_bldg else 0.0] + [0.0] * (STAT_DIM - 3)

        # 3. Spell Cards (spells_other.json)
        # Known exact Level-11 spell stats fallback (damage, tower_damage, radius_units)
        exact_spell_lv11 = {
            "Fireball": (688.0, 159.0, 2500.0),
            "Log": (268.0, 35.0, 1950.0),
            "Arrows": (366.0, 74.0, 3500.0),
            "Zap": (192.0, 47.0, 2500.0),
            "Snowball": (179.0, 47.0, 2500.0),
            "Rocket": (1484.0, 371.0, 2000.0),
            "Lightning": (1056.0, 264.0, 3500.0),
            "Poison": (728.0, 184.0, 3500.0),
            "Earthquake": (243.0, 159.0, 3500.0),
            "BarbLog": (240.0, 0.0, 1300.0),
            "Tornado": (168.0, 30.0, 5500.0),
            "Freeze": (115.0, 29.0, 3000.0),
            "Rage": (192.0, 47.0, 3000.0),
            "RoyalDelivery": (437.0, 0.0, 3000.0),
            "GoblinBarrel": (0.0, 0.0, 1500.0),
            "Graveyard": (0.0, 0.0, 4000.0),
        }
        for cname, entry in sp_other.items():
            col = entry["columns"]
            cost = _f(col, "ManaCost", 3.0)
            cost_by_name[cname] = cost
            # Handle troop-summoning entries stored in spells_other (e.g. Heal -> HealSpirit)
            summon = str(col.get("SummonCharacter") or "")
            if summon and summon in chars:
                card_unit_by_name[cname] = summon
                cnt = max(1.0, _f(col, "SummonNumber", 1.0))
                unit_cost_by_name.setdefault(summon, cost / cnt)
                stats_by_name[cname] = build_unit_vec(
                    summon, chars[summon]["columns"], is_building=False, card_cost=cost, spawn_count=cnt
                )
                continue
            rarity = col.get("Rarity", "Common")
            radius = _f(col, "Radius", 0.0)
            dmg = 0.0
            tower_pct = 30.0  # default crown tower percentage
            atk_g = True
            atk_a = True
            is_dot_or_roll = 0.0
            proj_name = str(col.get("Projectile") or "")
            area_name = str(col.get("AreaEffectObject") or "")
            if proj_name and proj_name in projs:
                pcol = projs[proj_name]["columns"]
                prarity = pcol.get("Rarity") or rarity
                dmg = _scale_lv11(_f(pcol, "Damage", 0.0), prarity)
                radius = max(radius, _f(pcol, "Radius", 0.0), _f(pcol, "ProjectileRadius", 0.0))
                if pcol.get("CrownTowerDamagePercent") is not None:
                    tower_pct = _f(pcol, "CrownTowerDamagePercent", 30.0)
                if pcol.get("AoeToAir") is False:
                    atk_a = False
                if _f(pcol, "Pushback", 0.0) > 0 or "Log" in cname or "Log" in proj_name:
                    is_dot_or_roll = 1.0
            if area_name and area_name in areas:
                acol = areas[area_name]["columns"]
                ararity = acol.get("Rarity") or rarity
                radius = max(radius, _f(acol, "Radius", 0.0))
                admg = _scale_lv11(_f(acol, "Damage", 0.0), ararity)
                life_ms = _f(acol, "LifeDuration", 0.0)
                hit_ms = max(100.0, _f(acol, "HitSpeed", 1000.0))
                hits = max(1.0, life_ms / hit_ms) if life_ms > 0 else 1.0
                if admg * hits > dmg:
                    dmg = admg * hits
                if acol.get("CrownTowerDamagePercent") is not None:
                    tower_pct = _f(acol, "CrownTowerDamagePercent", 30.0)
                if life_ms > 1500:
                    is_dot_or_roll = 1.0
            if dmg <= 0 and _f(col, "Damage", 0.0) > 0:
                dmg = _scale_lv11(_f(col, "Damage", 0.0), rarity)
            if col.get("CrownTowerDamagePercent") is not None:
                tower_pct = _f(col, "CrownTowerDamagePercent", tower_pct)
            if cname in exact_spell_lv11:
                edmg, etdmg, erad = exact_spell_lv11[cname]
                if edmg > dmg:
                    dmg = edmg
                tower_dmg = etdmg
                radius = max(radius, erad)
            else:
                tower_dmg = dmg * (tower_pct / 100.0) if dmg > 0 else 0.0
            if cname in ("Log", "BarbLog", "Earthquake", "RoyalDelivery"):
                atk_a = False
            spell_tower_dmg_by_name[cname] = tower_dmg

            # Spells that summon troops (GoblinBarrel, Graveyard, RoyalDelivery, BarbLog)
            summon_spell = cname in ("GoblinBarrel", "Graveyard", "RoyalDelivery", "BarbLog")
            stats_by_name[cname] = [
                min(cost, 10.0) / 10.0,
                0.0,  # is_troop
                0.0,  # is_building
                1.0,  # is_spell
                0.0,  # is_air
                1.0 if summon_spell else 0.0,  # wincon / offensive spell indicator
                1.0 if atk_g else 0.0,
                1.0 if atk_a else 0.0,
                0.0,  # hp
                math.log1p(max(0.0, dmg)) / 7.0,
                math.log1p(max(0.0, dmg)) / 7.5,
                0.0,  # hit_speed
                0.0,  # range
                0.0,  # sight
                0.0,  # speed
                1.0 if radius > 0 else 0.0,
                min(radius / 1000.0, 5.0) / 5.0,
                0.0,  # spawn_count
                0.0,  # shield
                0.0,  # charge
                0.0,  # death
                is_dot_or_roll,
                min(radius / 1000.0, 6.0) / 6.0,
                min(tower_dmg, 600.0) / 600.0,
            ]

        # 4. Projectiles & Area Effects as visible entities on the field
        for pname, entry in projs.items():
            if pname in stats_by_name:
                continue
            pcol = entry["columns"]
            dmg = _scale_lv11(_f(pcol, "Damage", 0.0), pcol.get("Rarity", "Common"))
            rad = max(_f(pcol, "Radius", 0.0), _f(pcol, "ProjectileRadius", 0.0))
            stats_by_name[pname] = [
                0.3, 0.0, 0.0, 1.0, 1.0, 0.0,
                1.0 if pcol.get("AoeToGround") is not False else 0.0,
                1.0 if pcol.get("AoeToAir") is not False else 0.0,
                0.0, math.log1p(dmg) / 7.0, math.log1p(dmg) / 7.5,
                0.0, 0.0, 0.0, min(_f(pcol, "Speed", 100.0), 120.0) / 120.0,
                1.0 if rad > 0 else 0.0, min(rad / 1000.0, 5.0) / 5.0,
                0.0, 0.0, 0.0, 0.0, 0.0, min(rad / 1000.0, 6.0) / 6.0, 0.0,
            ]

        for aname, entry in areas.items():
            if aname in stats_by_name:
                continue
            acol = entry["columns"]
            dmg = _scale_lv11(_f(acol, "Damage", 0.0), acol.get("Rarity", "Common"))
            rad = _f(acol, "Radius", 0.0)
            stats_by_name[aname] = [
                0.4, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0,
                0.0, math.log1p(dmg) / 7.0, math.log1p(dmg) / 7.5,
                0.0, 0.0, 0.0, 0.0, 1.0, min(rad / 1000.0, 5.0) / 5.0,
                0.0, 0.0, 0.0, 0.0, 1.0, min(rad / 1000.0, 6.0) / 6.0, 0.0,
            ]

        # Canonical compact ID table (index 0 = unknown/padding)
        # Assign deterministic sorted IDs to all playable cards + characters + buildings
        canonical_names = sorted(
            set(sp_chars.keys()) | set(sp_bldgs.keys()) | set(sp_other.keys())
            | set(chars.keys()) | set(bldgs.keys())
        )
        canonical_id_by_name = {name: i + 1 for i, name in enumerate(canonical_names)}

        return cls(
            stats_by_name=stats_by_name,
            cost_by_name=cost_by_name,
            card_unit_by_name=card_unit_by_name,
            spell_tower_dmg_by_name=spell_tower_dmg_by_name,
            canonical_id_by_name=canonical_id_by_name,
            unit_cost_by_name=unit_cost_by_name,
        )

    def get_stats(self, name: str) -> list[float]:
        return self.stats_by_name.get(name, self._zero)

    def get_canonical_id(self, name: str) -> int:
        return self.canonical_id_by_name.get(name, 0)

    def get_unit_cost(self, name: str) -> float:
        return self.unit_cost_by_name.get(name, 1.5)

    def get_spell_tower_dmg(self, name: str) -> float:
        return self.spell_tower_dmg_by_name.get(name, 0.0)

    def build_crforge_lookup(self, vocabulary: list[str]):
        """Build dense float32/int32 tables indexed directly by CRForge vocabulary ID."""
        import numpy as np

        V = len(vocabulary)
        stat_table = np.zeros((V, STAT_DIM), dtype=np.float32)
        canon_ids = np.zeros(V, dtype=np.int32)
        unit_costs = np.full(V, 1.5, dtype=np.float32)
        spell_tdmg = np.zeros(V, dtype=np.float32)
        for vid, name in enumerate(vocabulary):
            if name in self.stats_by_name:
                stat_table[vid] = self.stats_by_name[name]
            canon_ids[vid] = self.canonical_id_by_name.get(name, 0)
            unit_costs[vid] = self.unit_cost_by_name.get(name, 1.5)
            spell_tdmg[vid] = self.spell_tower_dmg_by_name.get(name, 0.0)
        return stat_table, canon_ids, unit_costs, spell_tdmg

    def to_dict(self) -> dict[str, Any]:
        return {
            "stats_by_name": self.stats_by_name,
            "cost_by_name": self.cost_by_name,
            "card_unit_by_name": self.card_unit_by_name,
            "spell_tower_dmg_by_name": self.spell_tower_dmg_by_name,
            "canonical_id_by_name": self.canonical_id_by_name,
            "unit_cost_by_name": self.unit_cost_by_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StatCatalog":
        return cls(
            stats_by_name=data["stats_by_name"],
            cost_by_name=data["cost_by_name"],
            card_unit_by_name=data["card_unit_by_name"],
            spell_tower_dmg_by_name=data["spell_tower_dmg_by_name"],
            canonical_id_by_name=data["canonical_id_by_name"],
            unit_cost_by_name=data["unit_cost_by_name"],
        )
