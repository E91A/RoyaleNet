# RoyaleNet v1 Benchmark Results

All evaluations were run in the level-11 CRForge simulator (`16.635.8` game tables, `decision_ticks=10`, `mask_version=2`) using deterministic argmax inference on the exact held-out seed base (`17493000`, 12 shuffled hands × 2 seats = 24 games per deck) matching the previous [beatdown benchmark](../beatdown/README.md).

Raw per-deck JSON metrics: [evaluation_384.json](evaluation_384.json).

## 1. Official 16-Deck Benchmark (384 Games)

| Opponent deck | Legacy Original | Legacy Before Fix | Legacy After Fix (7 layers + JVM) | **RoyaleNet v1 (Pure Neural)** | Delta vs Best Legacy |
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
| **Total (384 games)** | **141 (36.7%)** | **173 (45.1%)** | **196 (51.0%)** | **246 (64.1%)** (+3 draws) | **+50 wins (+13.1%)** |

## 2. Strictly Unseen 8-Deck Holdout Benchmark (192 Games)

These 8 decks were **never included in training** (testing real troop-awareness and stat-based generalization rather than deck memorization):

| Unseen Opponent Deck | Wins / 24 | Win Rate | Avg Weakest Princess HP | Avg Crown Diff |
|---|---:|---:|---:|---:|
| `holdout-miner-wb-marcher` | 23 / 24 | 95.8% | 1538.2 | +1.08 |
| `holdout-exec-nado-hog` | 23 / 24 | 95.8% | 2233.1 | +0.92 |
| `holdout-icebow-rocket` | 22 / 24 | 91.7% | 2134.0 | +1.08 |
| `holdout-gskeleton-loon` | 20 / 24 | 83.3% | 2002.6 | +0.75 |
| `holdout-midladder-witch` | 19 / 24 | 79.2% | 1038.5 | +0.67 |
| `holdout-egolem-healer` | 19 / 24 | 79.2% | 576.9 | +1.04 |
| `holdout-gobgiant-sparky` | 1 / 24 | 4.2% | 60.7 | -1.17 |
| `holdout-3m-pump-hogs` | 1 / 24 | 4.2% | 56.9 | -1.42 |
| **Total (192 games)** | **128 / 192** | **66.7%** (+4 draws) | — | — |

**Combined across all 24 decks (576 games): 374 / 576 wins (64.9%, +7 draws = 65.5% score).**

## 3. Tactical & Troop-Awareness Audit

Measured across 32 full matches (2 rounds × 16 decks) using single-threaded CPU inference (`torch.set_num_threads(1)`):

- **Single-thread CPU latency**: **4.99 ms median**, **8.75 ms p95** *(vs 26.7–43.9 ms on beatdown in the legacy CRForge-forecast runner)*
- **Cannon center-pull accuracy**: **163 / 165 (98.8%)** (`AvgRow = 9.74`, `Avg|dX| = 0.65`)
- **Hog Rider bridge-play rate**: **151 / 157 (96.2%)** (`AvgRow = 14.92`, `Avg|dX| = 7.11`)
- **Musketeer positioning**: safe backline center (`AvgRow = 9.03`, `Avg|dX| = 3.41`), actively answering air threats (`78` responses across `46` eligible air-threat ticks)
- **Ice Golem / Skeletons / Ice Spirit**: center-pull/kiting positioning (`AvgRow = 10.3–12.5`, `Avg|dX| = 2.0–4.1`)

## 4. Head-to-Head Neural Mirror Progression (48 Paired-Seat Hog 2.6 Games)

| Matchup | Result | Win Rate |
|---|---|---:|
| `RoyaleNet v1 (u=830)` vs `Stage 1B (u=240)` | **48W – 0L – 0D** | **100.0%** |
| `RoyaleNet v1 (u=830)` vs `Stage 2A (u=480)` | **48W – 0L – 0D** | **100.0%** |
| `RoyaleNet v1 (u=830)` vs `Stage 3 (u=800)` | **29W – 19L – 0D** | **60.4%** |

## 5. Known Remaining Upside

`RoyaleNet v1` achieves 64.1% (bench16) / 66.7% (unseen holdout8) largely on the strength of 7 cards while still playing **Fireball** conservatively (`42` casts across 384 games). Unlocking higher-frequency Fireball usage on heavy split-lane pushes, spawners, Sparky, and Three Musketeers / Elixir Collector is the clearest next lever for pushing win rates above 75%.
