# NullsAI — Troop-Aware Clash Royale AI (`RoyaleNet v1`)

This project won't be continued, no new model update will be provided after this one as I don't want to waste compute on training it, thats why I'm releasing it for free

Run and test troop-aware Clash Royale AI agents in Null's Royale using 100% FAIR (screen-visible) live observations.

> **New in this update (`RoyaleNet v1`)**: Completely replaced the legacy replay-only model + 7-layer heuristic/table/JVM-forecast pipeline with a brand-new, end-to-end **troop-aware neural network** trained from scratch via multi-stage Reinforcement Learning (PPO + PFSP Self-Play League) on CRForge.
>
> - **16-Deck Benchmark (384 games)**: **246 / 384 (64.1% win rate)** — up **+50 wins (+13.1%)** over the legacy model's `196 / 384 (51.0%)`, with **zero `0/24` decks**!
> - **8 Completely Unseen Holdout Decks (192 games)**: **128 / 192 (66.7% win rate)** — proving real troop-level generalization to decks never seen in training!
> - **Single self-contained checkpoint**: **3.25 MB** (`models/royalenet/royalenet_hog26_v1.pt`), **4.99 ms** single-thread CPU inference, **zero** heuristics, **zero** lookup tables, **zero** JVM forecast, **zero** external reference model!

---

## Why I replaced the old architecture

The previous Hog 2.6 model (`models/hog-cycle/`) suffered from structural design flaws that couldn't be fixed by tuning:

1. **Not troop-aware**: The base model (`best_model.pt` / `selected.pt`) was an imitation-learning GRU trained only on card-play event logs — it could not see troops on the arena. The bolted-on adapter compressed the entire battlefield into **48 coarse bucket floats** (`3 y-bands × 2 lanes`), blind to troop types, positions, speeds, ranges, HP, air vs ground, or splash damage.
2. **Fragile band-aid stack**: Because the base network couldn't defend or place troops accurately, 7 separate heuristic layers and lookup tables (`tile-prior.npz`, `defense-responses.npz`, `defense-context.npz`, `bush-defense.npz`, `tower-race.json`, `rollout-head.npz`, and a live Java CRForge `PublicBoard` rollout tree) were piled on top, driving latency up to **27–44 ms** on beatdown while still losing `0/24` to split-lane, `2/24` to miner-mortar, and `2/24` to ram-control.
3. **Imitation ceiling**: Training primarily via supervised imitation on replay logs taught passive copying rather than optimal defense, elixir timing, and counter-pushing.

---

## How `RoyaleNet v1` Works (Plain-English Overview)

`RoyaleNet` (`clash_ai/model.py`, **754,885 parameters**) is a single end-to-end Actor-Critic designed from first principles for Clash Royale:

### 1. True Troop & Card Awareness (100% FAIR Observations)
Every visible unit, building, projectile, and hand card is represented using **only FAIR information** identical between the CRForge simulator and NullsAI's live memory reader (verified to `< 2.7e-7` float32 numerical parity in `clash_ai/test_parity.py`):
- **24-dim Physical Combat Profile** (`clash_ai/stat_catalog.py`): Built from official Level-11 game tables for all 1,275 units/cards (elixir cost, HP, DPS, damage per hit, hit speed, attack range, sight/pull range, movement speed, air vs ground, attacks air/ground, targets-buildings-only, splash radius, shield, charge, death damage/spawn, spawner/siege, spell radius, crown-tower spell damage). Even against an **unseen deck**, the AI immediately understands every troop's combat physics!
- **2D Spatial Arena Grid (`28 × 32 × 18`)**: Exact tile-resolution map encoding friendly & enemy unit density, HP, ground DPS, air HP, building HP, win-condition HP, splash threat, anti-air DPS, ranged DPS, tower HP footprints, active spells/projectiles, own pending placements (1-second deploy delay), and open pocket tiles.
- **Prioritized Entity List (`32 × 40`)**: Top 32 active troops/buildings/projectiles with exact `(x, y)`, velocity `(vx, vy)`, HP, shield, distances to all 4 princess towers, and full 24-dim combat stats.
- **Global & Public History State (`64` floats)**: Own elixir, effective elixir after pending plays, publicly tracked opponent elixir, clock/overtime/elixir multiplier, crowns, all 6 towers, lethal spell flags, lane pressure, and a pooled combat summary of the opponent's revealed cards.

### 2. Neural Network Architecture
- **Multi-Scale Spatial U-Net** (`32×18 → 16×9 → 8×5 → 16×9 → 32×18`): Gives full-arena receptive field while preserving exact single-tile placement precision (translation-equivariant defense and spells).
- **Entity Self-Attention + Hand-to-Entity Cross-Attention** (`4` heads, `d=96`): Entities reason about each other (e.g., support behind a tank), and **each card in your 4-card hand directly attends to the exact troops on the board it counters or supports**.
- **Recurrent GRU Memory** (`d=192`): Tracks match tempo, push buildup, and opponent cycles across decisions.
- **Hierarchical Factored Policy Head**:
  - **Step 1 (5-way)**: Choose `WAIT` or hand slot `0..3` — completely eliminating the classic flat-2305-action bug where 576 spatial tiles overwhelm `WAIT` entropy and cause reckless card spam.
  - **Step 2 (`32 × 18` Spatial Decoder)**: Conditioned on the chosen card, produces a tile-exact placement heatmap over legal tiles.
- **Asymmetric CTDE Critic (Training Only)**: During PPO training, the value head also sees true enemy elixir/hand to cut advantage variance, while the Actor remains 100% FAIR and standalone at test time.

### 3. Training Pipeline (`clash_ai/train.py`)
Trained completely from scratch on a 4-core CPU VPS (Ryzen 9 9950X, AVX-512 BF16) using CRForge (`16.635.8` tick-exact simulator, 64 vectorized battles in parallel, C-accelerated `fast_obs.c` extractor at `0.38 ms` per 64 battles):
1. **Gaussian-Soft Warm-Start (`clash_ai/warmstart.py`)**: 184K streaming CRForge transitions with 2D Gaussian spatial targets (`σ=1.2` tiles) to escape cold-start passive-wait local minima while preserving high spatial exploration.
2. **Long-Horizon Recurrent PPO (`T=96` = 48-second BPTT, `γ=0.9985`, `λ=0.97`)**: Long enough to span an entire Golem/Giant/LavaLoon buildup → Cannon/Musketeer defense → Hog counter-push cycle, using pure match win/loss + potential-based tower HP & weakest-princess shaping + exact left-right horizontal episode mirroring.
3. **PFSP League + Diverse Opponent Curriculum**: Trained across **36 meta & mid-ladder decks + random generated decks** against **8 distinct tactical bot personalities** (standard, aggressive rush, patient beatdown, split-lane, high-defense, spell-heavy, fast-cycle, noisy ladder) plus a **Prioritized Fictitious Self-Play (PFSP) Neural Hog 2.6 Mirror League**, with a 3% on-policy legal-card exploration floor (`--card-eps 0.03`) to prevent card starvation.

---

## Benchmark Results

Full raw data and per-deck analysis: [results/royalenet/README.md](results/royalenet/README.md) · [evaluation_384.json](results/royalenet/evaluation_384.json).

### Official 16-Deck Benchmark (384 Held-Out Games, 24 Games/Deck)

| Opponent Deck | Legacy Original | Legacy Before Fix | Legacy After Fix | **RoyaleNet v1** | Improvement |
|---|---:|---:|---:|---:|---:|
| `barrel-bait` | 18 | 22 | 22 | **22** (91.7%) | 0 |
| `buried-pressure` | 14 | 22 | 22 | **24** (100.0%) | **+2** |
| `graveyard-control` | 19 | 24 | 24 | **23** (95.8%) | -1 |
| `ground-beatdown` | 9 | 0 | 7 | **10** (41.7%) | **+3** |
| `air-beatdown` | 16 | 2 | 18 | **17** (70.8%) | -1 |
| `split-lane` | 0 | 0 | 0 | **3** (12.5%) | **+3** |
| `bridge-pressure` | 1 | 4 | 4 | **5** (20.8%) | **+1** |
| `siege` | 12 | 16 | 16 | **16** (66.7%) | 0 |
| `golem-support` | 3 | 5 | 5 | **10** (41.7%) | **+5** |
| `miner-mortar` | 0 | 2 | 2 | **21** (87.5%) | **+19** |
| `hog-cycle` | 17 | 24 | 24 | **21** (87.5%) | -3 |
| `royal-giant` | 6 | 11 | 11 | **12** (50.0%) | **+1** |
| `bait-mirror` | 17 | 21 | 21 | **23** (95.8%) | **+2** |
| `electro-giant` | 8 | 10 | 10 | **20** (83.3%) | **+10** |
| `ram-control` | 1 | 2 | 2 | **9** (37.5%) | **+7** |
| `spawner-control` | 0 | 8 | 8 | **10** (41.7%) | **+2** |
| **All 16 Decks** | **141 (36.7%)** | **173 (45.1%)** | **196 (51.0%)** | **246 (64.1%)** | **+50 wins (+13.1%)** |

### 8 Completely Unseen Holdout Decks (192 Games — Never Seen in Training)

`RoyaleNet v1` won **128 / 192 (66.7%, +4 draws)** on 8 brand-new decks held strictly out of training, including `23/24` vs Miner-WallBreakers-MagicArcher, `23/24` vs Executioner-Tornado-Hog, `22/24` vs IceBow-Rocket, `20/24` vs GiantSkeleton-Balloon, `19/24` vs Midladder MegaKnight-Witch-Wizard, and `19/24` vs ElixirGolem-BattleHealer.

### Emergent Hog 2.6 Mechanics & Speed

| Metric | Legacy Policy (After Fix) | **RoyaleNet v1** |
|---|---|---|
| Single-thread CPU latency | 26.7 – 43.9 ms (beatdown) | **4.99 ms median** (`8.75 ms` p95) |
| Model assets required | 2 `.pt` + 5 `.npz` + 2 `.json` + JDK 21 + CRForge | **1 single `.pt` file (3.25 MB)** |
| Cannon center-pull accuracy | Rule-coded | **98.8% learned** (`163 / 165`) |
| Hog Rider bridge-play rate | Rule-masked | **96.2% learned** (`151 / 157`) |
| Hog 2.6 Mirror vs earlier checkpoints | — | **48–0** vs Stage 1B, **48–0** vs Stage 2A |

---

## Quick Start: Run `RoyaleNet v1` Live in Null's Royale

Unlike the legacy runner, `memory_runner/run_royalenet.py` requires **no `cochon123/clash-royale-ai` repo, no JDK 21, and no CRForge simulator at runtime** — only Python, PyTorch CPU, NumPy, your FirstLight checkout, and the bundled `models/royalenet/royalenet_hog26_v1.pt` checkpoint.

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
  --checkpoint models/royalenet/royalenet_hog26_v1.pt `
  --log .runtime/match-01.jsonl
```

For legacy runner documentation, see [memory_runner/USAGE.md](memory_runner/USAGE.md).

---

## Offline Evaluation & Continuing Training (CRForge)

To reproduce the 384-game benchmark, run the tactical audit, or continue training on a Linux machine with CRForge installed:

```bash
# Reproduce the 384-game 16-deck + 192-game unseen holdout benchmark
python -m clash_ai.eval_suite \
  --checkpoint models/royalenet/royalenet_hog26_v1.pt \
  --install /path/to/crforge/env/build/install/env \
  --tables /path/to/.crforge/tables/16.635.8 \
  --groups 12 --start-seed 17493000 --suite both

# Run the troop-awareness & latency audit
python -m clash_ai.audit_tactics --checkpoint models/royalenet/royalenet_hog26_v1.pt --groups 2

# Verify <1e-6 feature & output parity between CRForge (C) and NullsAI live (Python)
python -m clash_ai.test_parity

# Continue Stage 3+ PFSP League training from the published checkpoint
python -m clash_ai.train \
  --out runs/continue \
  --resume models/royalenet/royalenet_hog26_v1.pt --reset-optimizer \
  --stage league --envs 64 --threads 4 --steps 96 --card-eps 0.03
```

---

## Known Limitations & Next Steps

- **Conservative Fireball usage**: `RoyaleNet v1` wins 64.1% (bench16) and 66.7% (holdout8) primarily through elite Cannon pulls, Musketeer defense, Ice Golem kiting, Skeleton/Ice Spirit cycle, Log, and Hog Rider counter-pushes, while casting **Fireball** sparingly (`42` times across 384 games). Encouraging higher-value Fireball usage against split-lane Royal Hogs/Zappies, Three Musketeers, Elixir Collector, and Sparky pushes is the primary next step to push win rates past 75%.

---

## Disclaimer

This project is provided as-is for research and educational use. I am not responsible for any misuse of the code or for consequences arising from its use. Only use it with software and devices you own or are authorized to test.
