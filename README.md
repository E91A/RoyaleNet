# RoyaleNet — Troop-Aware Clash Royale AI (`v2`)

> **Project status**: This project won't be continued — no new model updates will be provided after this release, so the final trained model (`RoyaleNet v2`) and full training/evaluation codebase are released here for free.

An end-to-end **troop-aware Clash Royale AI** focused on **Hog 2.6 Cycle**, trained completely from scratch via multi-stage Reinforcement Learning (long-horizon Recurrent PPO + symmetric two-lane distillation + PFSP Self-Play League) on the tick-exact CRForge simulator using **100% FAIR (screen-visible) observations**.

> **Highlights (`RoyaleNet v2`)**
> - **Official 16-Deck Benchmark (384 games)**: **270 / 384 (70.3% win rate)** — up **+24 wins (+6.2%)** over `RoyaleNet v1` (`64.1%`), with **zero decks below `7/24`**!
> - **8 Completely Unseen Holdout Decks (192 games)**: **142 / 192 (74.0% win rate)** — including **24/24 (100%)** vs IceBow-Rocket and Executioner-Tornado-Hog, **23/24** vs Miner-WallBreakers-MagicArcher, and **22/24** vs ElixirGolem-BattleHealer!
> - **Combined 24-Deck Total (576 games)**: **412 / 576 (71.5% win rate)**.
> - **Single self-contained checkpoint**: **3.25 MB** (`models/royalenet/royalenet_hog26_v2.pt`), **5.16 ms** median single-thread CPU inference (`7.86 ms` p95), **100.0%** Cannon center-pull accuracy, **99.0%** Hog bridge-play rate, and genuine **two-lane troop-aware defense** — with **zero** rule-coded heuristics, **zero** lookup tables, and **zero** live simulator rollouts.

---

## How `RoyaleNet` Works (Plain-English Overview)

`RoyaleNet` (`clash_ai/model.py`, **754,885 parameters**) is a single end-to-end Actor-Critic neural network designed specifically around Clash Royale's physics and tempo:

### 1. True Troop & Card Awareness (100% FAIR Observations)
Every visible unit, building, projectile, and card in hand is encoded using **only screen-visible (FAIR) information**, with `< 2.5e-7` float32 numerical parity verified between the C simulator extractor and the live Python extractor (`clash_ai/test_parity.py`):

- **24-dim Physical Combat Profile** (`clash_ai/stat_catalog.py`): Built from official Level-11 game tables for all 1,275 units and cards (elixir cost, HP, DPS, damage per hit, hit speed, attack range, sight/pull range, movement speed, air vs ground, targets air/ground/buildings-only, splash radius, shield, charge, death damage/spawn, spawner/siege, spell radius, and crown-tower spell damage). Even against a **brand-new unseen deck**, the network immediately understands every troop's combat physics.
- **2D Spatial Arena Grid (`28 × 32 × 18`)**: Tile-exact battlefield map encoding friendly and enemy unit density, HP, ground DPS, air HP, building HP, win-condition HP, splash threat, anti-air DPS, ranged DPS, tower footprints, active spells/projectiles, own pending placements (1-second deploy delay), and open pocket tiles.
- **Prioritized Entity Tokens (`32 × 40`)**: Top 32 active troops, buildings, and projectiles with exact `(x, y)`, velocity `(vx, vy)`, HP, shield, distances to all 4 princess towers, and full 24-dim physical combat stats.
- **Global & Public History State (`64` floats)**: Own elixir, effective elixir after pending plays, publicly tracked opponent elixir, match clock/overtime/elixir multiplier, crowns, all 6 towers, lethal spell indicators, lane pressure, and a pooled combat profile of the opponent's revealed cards.

### 2. Neural Network Architecture
- **Multi-Scale Spatial U-Net** (`32×18 → 16×9 → 8×5 → 16×9 → 32×18`): Gives full-arena context while preserving exact single-tile placement precision.
- **Entity Self-Attention + Hand-to-Entity Cross-Attention** (`4` heads, `d=96`): Troops on the field attend to each other (e.g., support units behind a tank), and **each card in your 4-card hand directly attends to the exact troops on the arena it counters or supports**.
- **Recurrent GRU Memory (`d=192`)**: Tracks match tempo, push buildup, and opponent cycles across decisions.
- **Hierarchical Factored Policy Head**:
  - **Step 1 (5-way)**: Choose `WAIT` or hand slot `0..3` — eliminating the classic flat-2305-action imbalance where 576 tiles overwhelm `WAIT` entropy and cause reckless spam.
  - **Step 2 (`32 × 18` Spatial Decoder)**: Conditioned on the selected card, outputs a tile-exact placement heatmap over legal tiles.
- **Asymmetric CTDE Critic (Training Only)**: During PPO training, the value head also sees true opponent elixir/hand to cut advantage variance, while the deployed Actor remains 100% FAIR and standalone.

### 3. Training Progression (`v1 → v2`)
Trained completely from scratch on a 4-core CPU VPS (AVX-512 BF16) using CRForge (`16.635.8` tick-exact simulator, 64 vectorized battles in parallel, C-accelerated `clash_ai/fast_obs.c` extractor):

1. **Stages 1–3 (`RoyaleNet v1`, 4.61M decisions → `64.1%` bench16 / `66.7%` holdout8)**:
   - Gaussian-soft warm-start (`clash_ai/warmstart.py`) + long-horizon Recurrent PPO (`T=96` = 48-second BPTT, `γ=0.9985`, `λ=0.97`) with pure match win/loss + potential-based tower HP shaping across 36 meta decks + random decks against 8 diverse bot playstyles and a PFSP Neural Hog 2.6 Mirror League.
2. **Stage 4 (`RoyaleNet v2`, 5.53M decisions → `70.3%` bench16 / `74.0%` holdout8)**:
   - **Diagnosis**: Replay audits of `v1` exposed two clear bottlenecks: (a) **right-lane collapse** (`v1` placed Musketeer, Ice Spirit, Skeletons, and Cannon on the left side only `0–12%` of the time even when all enemies attacked the left lane), and (b) **Fireball logit starvation** (`42` casts across 384 games).
   - **Symmetric Two-Lane & Fireball Calibration (`clash_ai/sym_calibrate.py`)**: Distilled `v1`'s right-lane defense symmetrically onto both lanes simultaneously while calibrating lead-compensated Fireball targeting and soft-unblocking Fireball exploration.
   - **Symmetric Variance-PFSP PPO League (`clash_ai/train.py`)**: Trained with AlphaStar variance-hybrid PFSP (preventing catastrophic forgetting of mastered matchups), phase-synced deck rotation, cosine-annealed exploration, and horizontal mirror-consistency regularization (`--sym-kl 0.015`).
   - **Result**: Left-lane defense jumped from `0–12%` → **`84–90%`** on Cannon/Musketeer/Ice Golem, split-lane bot win rate jumped `65.6% → 75.0%`, 16-deck benchmark rose **`64.1% → 70.3%` (+24 wins)**, and strictly unseen 8-deck holdout rose **`66.7% → 74.0%` (+14 wins)**.

---

## Benchmark Results

Full raw metrics and breakdowns: [results/royalenet/README.md](results/royalenet/README.md) · [evaluation_384.json](results/royalenet/evaluation_384.json).

### Official 16-Deck Benchmark (384 Held-Out Games, 24 Games/Deck)

| Opponent Deck | RoyaleNet v1 (`u=830`) | **RoyaleNet v2 (`u=980`)** | Delta |
|---|---:|---:|---:|
| `barrel-bait` | 22 (91.7%) | **15** (62.5%) | -7 |
| `buried-pressure` | 24 (100.0%) | **22** (91.7%) | -2 |
| `graveyard-control` | 23 (95.8%) | **23** (95.8%) | 0 |
| `ground-beatdown` | 10 (41.7%) | **9** (37.5%) | -1 |
| `air-beatdown` | 17 (70.8%) | **21** (87.5%) | **+4** |
| `split-lane` | 3 (12.5%) | **8** (33.3%) | **+5** |
| `bridge-pressure` | 5 (20.8%) | **8** (33.3%) | **+3** |
| `siege` | 16 (66.7%) | **22** (91.7%) | **+6** |
| `golem-support` | 10 (41.7%) | **15** (62.5%) | **+5** |
| `miner-mortar` | 21 (87.5%) | **22** (91.7%) | **+1** |
| `hog-cycle` | 21 (87.5%) | **21** (87.5%) | 0 |
| `royal-giant` | 12 (50.0%) | **19** (79.2%) | **+7** |
| `bait-mirror` | 23 (95.8%) | **22** (91.7%) | -1 |
| `electro-giant` | 20 (83.3%) | **21** (87.5%) | **+1** |
| `ram-control` | 9 (37.5%) | **15** (62.5%) | **+6** |
| `spawner-control` | 10 (41.7%) | **7** (29.2%) | -3 |
| **All 16 Decks** | **246 (64.1%)** | **270 (70.3%)** (+1 draw) | **+24 wins (+6.2%)** |

### 8 Strictly Unseen Holdout Decks (192 Games — Never Seen in Training)

`RoyaleNet v2` won **142 / 192 (74.0%, 0 draws)** across 8 brand-new decks held strictly out of training — including **24/24 (100%)** vs IceBow-Rocket, **24/24 (100%)** vs Executioner-Tornado-Hog, **23/24** vs Miner-WallBreakers-MagicArcher, **22/24** vs ElixirGolem-BattleHealer, **21/24** vs GiantSkeleton-Balloon, **18/24** vs Midladder MegaKnight-Witch-Wizard, **7/24** vs GoblinGiant-Sparky (7× v1), and **3/24** vs ThreeMusketeers-Pump-Hogs (3× v1).

### Learned Hog 2.6 Mechanics & Runtime Efficiency

| Metric | RoyaleNet v1 | **RoyaleNet v2** |
|---|---|---|
| Single-thread CPU latency (`B=1`) | 4.99 ms median (`8.75 ms` p95) | **5.16 ms median (`7.86 ms` p95)** |
| Checkpoint asset | 1 `.pt` file (3.25 MB) | **1 `.pt` file (3.25 MB)** |
| Cannon center-pull accuracy | 98.8% (`163 / 165`) | **100.0% (`84 / 84`)** |
| Hog Rider bridge-play rate | 96.2% (`151 / 157`) | **99.0% (`199 / 201`)** |
| Two-lane left defense (Cannon / Musk / IG) | 3% / 0% / 12% | **90% / 88% / 84%** |
| Split-lane bot 32-game win rate | 65.6% (`21 / 32`) | **75.0% (`24 / 32`)** |
| Head-to-head Hog 2.6 mirror (`v2` vs `v1`) | — | **25W – 23L (52.1%)** |

---

## Repository Layout

```text
clash_ai/                  # RoyaleNet architecture, C/Python FAIR extractors, training & evaluation
  model.py                 # Spatial U-Net + Entity-Hand Attention + GRU hierarchical Actor-Critic
  stat_catalog.py          # Level-11 24-dim physical combat profiles for 1,275 units/cards
  fast_obs.c               # Compiled C feature extractor for CRForge training
  obs_extractor.py         # CRForge C bridge + exact-parity live Python extractor
  live_adapter.py          # Live FAIR policy wrapper (NeuralMemoryPolicy)
  train.py                 # Recurrent PPO + AlphaStar variance PFSP + symmetric League trainer
  sym_calibrate.py         # Symmetric two-lane + Fireball distillation script
  calibrate_fireball.py    # Physics/stat-based Fireball & lethal-spell targeter
  warmstart.py             # Gaussian-soft warm-start pipeline
  decks.py                 # Hog 2.6, 16-deck benchmark, 20 extra train decks, 8 unseen holdouts
  opponents.py             # 8 diverse scripted opponent personalities
  eval_suite.py            # Vectorized paired-seat benchmark & mirror-match harness
  audit_tactics.py         # Troop-awareness, placement & CPU latency audit
  test_parity.py           # Exact <1e-6 numerical parity test (C vs live Python extractor)
memory_runner/             # Minimal live match launcher for authorized test environments
  run_royalenet.py         # Live runner CLI powered by RoyaleNet v2
  runtime.py               # Authorized live process bridge & ADB transport
  support.py               # Low-impact CPU affinity helper
  requirements.txt         # Minimal runtime Python dependencies
native_runner/             # Low-level live memory observation reader & touch dispatcher
models/royalenet/          # Published single-file RoyaleNet v2 checkpoint (3.25 MB)
results/royalenet/         # Full 384-game benchmark & 192-game unseen holdout results
```

---

## Quick Start: Live Match Runner

`memory_runner/run_royalenet.py` requires only Python, PyTorch CPU, the minimal packages in `memory_runner/requirements.txt`, your FirstLight checkout, and the bundled `models/royalenet/royalenet_hog26_v2.pt` checkpoint (no JDK or simulator needed at runtime):

```powershell
# 1. Create virtualenv and install minimal dependencies
python -m venv .venv
.\.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python -m pip install -r memory_runner/requirements.txt

# 2. Run one live match with the Hog 2.6 deck selected
.\.venv\Scripts\python memory_runner/run_royalenet.py `
  --firstlight D:/FirstLight `
  --player-tag YOUR_PLAYER_TAG `
  --serial 127.0.0.1:16416 `
  --checkpoint models/royalenet/royalenet_hog26_v2.pt `
  --log .runtime/match-01.jsonl
```

---

## Offline Evaluation & Training (CRForge)

To reproduce the 384-game benchmark, run the tactical/latency audit, verify extractor parity, or continue training on a Linux machine with CRForge installed:

```bash
# Reproduce the official 384-game 16-deck + 192-game unseen holdout benchmark
python -m clash_ai.eval_suite \
  --checkpoint models/royalenet/royalenet_hog26_v2.pt \
  --install /path/to/crforge/env/build/install/env \
  --tables /path/to/.crforge/tables/16.635.8 \
  --groups 12 --start-seed 17493000 --suite both

# Run the tactical, placement & single-thread CPU latency audit
python -m clash_ai.audit_tactics --checkpoint models/royalenet/royalenet_hog26_v2.pt --groups 2

# Verify <1e-6 numerical parity between CRForge (C) and live Python extractor
python -m clash_ai.test_parity

# Continue symmetric PFSP League training from RoyaleNet v2
python -m clash_ai.train \
  --out runs/continue \
  --resume models/royalenet/royalenet_hog26_v2.pt --reset-optimizer \
  --stage league --hog-ratio 1.0 --envs 64 --threads 4 --steps 96 \
  --lr 6e-5 --lr-min 1e-5 --card-eps 0.015 --card-eps-end 0.0 --sym-kl 0.015
```

---

## Disclaimer

This project is provided as-is for research and educational use. Only run it with software and devices you own or are explicitly authorized to test.
