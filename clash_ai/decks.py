"""Deck suites for Hog 2.6 training, NullsAI 16-deck benchmark, and held-out generalization."""

from __future__ import annotations

import random

# Exact Hog 2.6 Cycle deck (CRForge internal names)
HOG_26: list[str] = [
    "HogRider",
    "Musketeer",
    "IceGolemite",
    "Skeletons",
    "IceSpirits",
    "Cannon",
    "Fireball",
    "Log",
]

# Exact 16-deck NullsAI benchmark (from NullsAI/memory_runner/general_defense_decks.json)
BENCHMARK_16_DECKS: dict[str, list[str]] = {
    "barrel-bait": [
        "GoblinBarrel", "Princess", "GoblinGang", "Knight",
        "Rocket", "Log", "InfernoTower", "IceSpirits",
    ],
    "buried-pressure": [
        "GoblinDrill", "SuspiciousBush", "Wallbreakers", "EliteArcher",
        "Valkyrie", "BombTower", "Snowball", "Fireball",
    ],
    "graveyard-control": [
        "Graveyard", "BabyDragon", "IceWizard", "Knight",
        "Poison", "Tornado", "Tombstone", "BarbLog",
    ],
    "ground-beatdown": [
        "Giant", "Prince", "DarkPrince", "MegaMinion",
        "Musketeer", "Minions", "Zap", "Fireball",
    ],
    "air-beatdown": [
        "LavaHound", "Balloon", "SkeletonDragons", "MegaMinion",
        "SkeletonWarriors", "Tombstone", "Arrows", "Miner",
    ],
    "split-lane": [
        "RoyalRecruits", "RoyalHogs", "MiniSparkys", "DartBarrell",
        "GoblinCage", "Fireball", "BarbLog", "Heal",
    ],
    "bridge-pressure": [
        "Pekka", "BattleRam", "Assassin", "Ghost",
        "ElectroWizard", "EliteArcher", "Poison", "Zap",
    ],
    "siege": [
        "Xbow", "Tesla", "Archer", "Knight",
        "Skeletons", "Fireball", "Log", "IceSpirits",
    ],
    "golem-support": [
        "Golem", "DarkWitch", "RageBarbarian", "BabyDragon",
        "Lightning", "Tornado", "Bomber", "BarbLog",
    ],
    "miner-mortar": [
        "Mortar", "Miner", "SkeletonBalloon", "SpearGoblins",
        "GoblinGang", "Bats", "Fireball", "Log",
    ],
    "hog-cycle": [
        "HogRider", "Earthquake", "Firecracker", "Cannon",
        "Knight", "Skeletons", "IceSpirits", "Log",
    ],
    "royal-giant": [
        "RoyalGiant", "Fisherman", "Hunter", "Phoenix",
        "ElectroSpirit", "Skeletons", "Lightning", "BarbLog",
    ],
    "bait-mirror": [
        "GoblinBarrel", "SkeletonArmy", "Firecracker", "BlowdartGoblin",
        "Tesla", "SkeletonWarriors", "Mirror", "Clone",
    ],
    "electro-giant": [
        "ElectroGiant", "GoldenKnight", "Bomber", "Tornado",
        "Lightning", "Cannon", "BarbLog", "Phoenix",
    ],
    "ram-control": [
        "RamRider", "MegaKnight", "Assassin", "ArcherQueen",
        "ElectroSpirit", "Snowball", "Lightning", "InfernoDragon",
    ],
    "spawner-control": [
        "GoblinHut", "FirespiritHut", "Barbarians", "WitchMother",
        "Ghost", "Cannon", "Fireball", "BarbLog",
    ],
}

# 20 additional meta & mid-ladder decks for broad Stage 1/2 training coverage
EXTRA_TRAIN_DECKS: dict[str, list[str]] = {
    "hog-26-mirror": list(HOG_26),
    "hog-valk-musk": [
        "HogRider", "Valkyrie", "Musketeer", "Cannon",
        "Skeletons", "IceSpirits", "Fireball", "Log",
    ],
    "giant-graveyard": [
        "Giant", "Graveyard", "Bowler", "Bats",
        "DarkWitch", "Arrows", "Snowball", "Minions",
    ],
    "balloon-cycle": [
        "Balloon", "Miner", "Musketeer", "IceGolemite",
        "BombTower", "Skeletons", "Snowball", "BarbLog",
    ],
    "mk-zap-bait": [
        "MegaKnight", "SkeletonBalloon", "Miner", "InfernoDragon",
        "GoblinGang", "Bats", "SpearGoblins", "Zap",
    ],
    "prince-bait": [
        "Prince", "GoblinBarrel", "Princess", "GoblinGang",
        "BlowdartGoblin", "Rascals", "Rocket", "Log",
    ],
    "royal-hogs-eq": [
        "RoyalHogs", "Earthquake", "ArcherQueen", "RoyalDelivery",
        "Cannon", "Skeletons", "IceSpirits", "Log",
    ],
    "pekka-ram-rider": [
        "Pekka", "RamRider", "ElectroWizard", "Assassin",
        "Ghost", "BabyDragon", "Lightning", "Snowball",
    ],
    "golem-clone": [
        "Golem", "DarkWitch", "SkeletonBalloon", "BabyDragon",
        "DartBarrell", "SkeletonArmy", "Clone", "Tornado",
    ],
    "lava-miner-barb": [
        "LavaHound", "Miner", "Barbarians", "InfernoDragon",
        "SkeletonDragons", "Tombstone", "Fireball", "Zap",
    ],
    "mortar-bait-miner": [
        "Mortar", "Miner", "Rascals", "GoblinGang",
        "SpearGoblins", "Bats", "Fireball", "Log",
    ],
    "xbow-pump": [
        "Xbow", "Elixir Collector", "Knight", "Archer",
        "Skeletons", "IceSpirits", "Fireball", "Log",
    ],
    "giant-sparky-bait": [
        "Giant", "ZapMachine", "MiniPekka", "MinionHorde",
        "Bats", "SkeletonArmy", "Arrows", "Zap",
    ],
    "rg-furnace-ewiz": [
        "RoyalGiant", "FirespiritHut", "ElectroWizard", "BabyDragon",
        "MegaMinion", "BarbLog", "Lightning", "SkeletonWarriors",
    ],
    "splashyard-valk": [
        "Graveyard", "Valkyrie", "BabyDragon", "IceWizard",
        "Tombstone", "Poison", "Tornado", "BarbLog",
    ],
    "bridge-spam-darkprince": [
        "Pekka", "BattleRam", "DarkPrince", "ElectroWizard",
        "Minions", "Assassin", "Poison", "Zap",
    ],
    "drill-wallbreakers": [
        "GoblinDrill", "Wallbreakers", "Valkyrie", "Firecracker",
        "Tesla", "Skeletons", "Fireball", "Log",
    ],
    "double-barrel-bait": [
        "GoblinBarrel", "SkeletonBalloon", "Princess", "BlowdartGoblin",
        "Valkyrie", "InfernoTower", "Rocket", "Log",
    ],
    "midladder-ebarb-rage": [
        "MegaKnight", "AngryBarbarians", "Wizard", "Valkyrie",
        "MinionHorde", "Rage", "Zap", "Fireball",
    ],
    "bowler-loon-freeze": [
        "Balloon", "RageBarbarian", "Bowler", "BabyDragon",
        "InfernoDragon", "Tornado", "Freeze", "BarbLog",
    ],
}

# 8 STRICTLY HELD-OUT unseen evaluation decks (never used during Stage 1/2 training!)
# Used purely to verify true troop-aware generalization to brand-new deck compositions.
HOLDOUT_8_DECKS: dict[str, list[str]] = {
    "holdout-gobgiant-sparky": [
        "GoblinGiant", "ZapMachine", "DarkPrince", "MiniPekka",
        "ElectroWizard", "MegaMinion", "Rage", "Zap",
    ],
    "holdout-midladder-witch": [
        "MegaKnight", "Witch", "Wizard", "Valkyrie",
        "HogRider", "SkeletonArmy", "Arrows", "Freeze",
    ],
    "holdout-3m-pump-hogs": [
        "ThreeMusketeers", "Elixir Collector", "RoyalHogs", "Ghost",
        "Assassin", "IceGolemite", "Heal", "BarbLog",
    ],
    "holdout-miner-wb-marcher": [
        "Miner", "Wallbreakers", "EliteArcher", "Valkyrie",
        "BombTower", "SpearGoblins", "Tornado", "Log",
    ],
    "holdout-icebow-rocket": [
        "Xbow", "IceWizard", "Tesla", "Knight",
        "Tornado", "Skeletons", "Rocket", "Log",
    ],
    "holdout-egolem-healer": [
        "ElixirGolem", "BattleHealer", "ElectroDragon", "BabyDragon",
        "Tornado", "Arrows", "Rage", "NightWitch" if False else "DarkWitch",
    ],
    "holdout-gskeleton-loon": [
        "GiantSkeleton", "Balloon", "Hunter", "Fisherman",
        "Bats", "Skeletons", "Arrows", "Snowball",
    ],
    "holdout-exec-nado-hog": [
        "HogRider", "AxeMan", "Valkyrie", "Tornado",
        "Goblins", "IceSpirits", "Rocket", "Log",
    ],
}

ALL_TRAIN_DECKS: dict[str, list[str]] = {**BENCHMARK_16_DECKS, **EXTRA_TRAIN_DECKS}

# Balanced random deck pools (clean competitive cards without disabled/super variants)
WINCONS = [
    "HogRider", "Giant", "Golem", "Balloon", "LavaHound", "RoyalGiant",
    "RoyalHogs", "BattleRam", "RamRider", "ElectroGiant", "GoblinGiant",
    "GoblinBarrel", "GoblinDrill", "Graveyard", "Miner", "Wallbreakers",
    "Xbow", "Mortar", "SkeletonBalloon", "ElixirGolem", "ThreeMusketeers",
    "MegaKnight", "Pekka", "GiantSkeleton",
]
MINI_TANKS = [
    "Knight", "Valkyrie", "IceGolemite", "DarkPrince", "Prince", "MiniPekka",
    "Ghost", "Assassin", "RageBarbarian", "Bowler", "Fisherman", "GoldenKnight",
    "BattleHealer", "Rascals", "Barbarians", "AngryBarbarians", "RoyalRecruits",
    "MovingCannon",
]
ANTI_AIR = [
    "Musketeer", "Archer", "ElectroWizard", "IceWizard", "BabyDragon",
    "MegaMinion", "Minions", "Bats", "Princess", "BlowdartGoblin",
    "Firecracker", "Hunter", "InfernoDragon", "Phoenix", "SkeletonDragons",
    "DartBarrell", "EliteArcher", "Wizard", "Witch", "AxeMan",
    "ElectroDragon", "WitchMother", "ArcherQueen", "SpearGoblins",
]
SWARM_CYCLE = [
    "Skeletons", "IceSpirits", "ElectroSpirit", "FireSpirits", "Goblins",
    "GoblinGang", "SkeletonArmy", "SkeletonWarriors", "Bomber", "MiniSparkys",
    "SuspiciousBush",
]
BUILDINGS = [
    "Cannon", "Tesla", "InfernoTower", "BombTower", "Tombstone",
    "GoblinCage", "GoblinHut", "FirespiritHut",
]
SMALL_SPELLS = ["Log", "Zap", "Arrows", "Snowball", "BarbLog", "Tornado", "Rage", "Earthquake", "RoyalDelivery"]
BIG_SPELLS = ["Fireball", "Poison", "Lightning", "Rocket", "Freeze"]


def sample_random_deck(rng: random.Random) -> list[str]:
    """Generate a realistic, balanced 8-card opponent deck covering all CR cards."""
    chosen: list[str] = []

    def add_from(pool: list[str]) -> None:
        avail = [c for c in pool if c not in chosen]
        if avail:
            chosen.append(rng.choice(avail))

    add_from(WINCONS)
    add_from(MINI_TANKS)
    add_from(ANTI_AIR)
    add_from(ANTI_AIR)
    add_from(SWARM_CYCLE)
    add_from(SMALL_SPELLS)
    add_from(BIG_SPELLS if rng.random() < 0.75 else SMALL_SPELLS)
    add_from(BUILDINGS if rng.random() < 0.55 else (MINI_TANKS + SWARM_CYCLE + WINCONS))
    while len(chosen) < 8:
        add_from(MINI_TANKS + ANTI_AIR + SWARM_CYCLE + BUILDINGS)
    return chosen
