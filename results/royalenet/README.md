# RoyaleNet v2 Benchmark Results

All evaluations were run in the level-11 CRForge simulator (`16.635.8` game tables, `decision_ticks=10`, `mask_version=2`) using deterministic `argmax` inference on the exact held-out seed base (`17493000`, 12 shuffled hands × 2 seats = 24 games per deck).

Raw per-deck JSON metrics: [evaluation_384.json](evaluation_384.json).

## 1. Official 16-Deck Benchmark (384 Games)

| Opponent Deck | RoyaleNet v1 (`u=830`) | **RoyaleNet v2 (`u=980`)** | v2 vs v1 | Avg Weakest Princess HP | Avg Crown Diff |
|---|---:|---:|---:|---:|---:|
| `barrel-bait` | 22 / 24 (91.7%) | **15 / 24** (62.5%) | -7 | 972.7 | +0.17 |
| `buried-pressure` | 24 / 24 (100.0%) | **22 / 24** (91.7%) | -2 | 1500.4 | +0.88 |
| `graveyard-control` | 23 / 24 (95.8%) | **23 / 24** (95.8%) | 0 | 1863.8 | +1.00 |
| `ground-beatdown` | 10 / 24 (41.7%) | **9 / 24** (37.5%) | -1 | 392.6 | -0.38 |
| `air-beatdown` | 17 / 24 (70.8%) | **21 / 24** (87.5%) | **+4** | 1457.0 | +0.75 |
| `split-lane` | 3 / 24 (12.5%) | **8 / 24** (33.3%) | **+5** | 295.0 | -0.42 |
| `bridge-pressure` | 5 / 24 (20.8%) | **8 / 24** (33.3%) | **+3** | 208.4 | -0.46 |
| `siege` | 16 / 24 (66.7%) | **22 / 24** (91.7%) | **+6** | 1652.8 | +0.88 |
| `golem-support` | 10 / 24 (41.7%) | **15 / 24** (62.5%) | **+5** | 828.1 | +0.04 |
| `miner-mortar` | 21 / 24 (87.5%) | **22 / 24** (91.7%) | **+1** | 1833.2 | +0.92 |
| `hog-cycle` | 21 / 24 (87.5%) | **21 / 24** (87.5%) | 0 | 1207.8 | +0.79 |
| `royal-giant` | 12 / 24 (50.0%) | **19 / 24** (79.2%) | **+7** | 635.8 | +0.54 |
| `bait-mirror` | 23 / 24 (95.8%) | **22 / 24** (91.7%) | -1 | 1443.0 | +0.83 |
| `electro-giant` | 20 / 24 (83.3%) | **21 / 24** (87.5%) | **+1** | 1306.2 | +0.79 |
| `ram-control` | 9 / 24 (37.5%) | **15 / 24** (62.5%) | **+6** | 653.2 | +0.29 |
| `spawner-control` | 10 / 24 (41.7%) | **7 / 24** (29.2%) | -3 | 301.3 | -0.46 |
| **Total (384 games)** | **246 / 384 (64.1%)** | **270 / 384 (70.3%)** (+1 draw) | **+24 wins (+6.2%)** | — | — |

## 2. Strictly Unseen 8-Deck Holdout Benchmark (192 Games)

These 8 decks were **never included in training**, verifying genuine troop-level generalization from static physical stats rather than deck memorization:

| Unseen Opponent Deck | RoyaleNet v1 | **RoyaleNet v2** | v2 vs v1 | Avg Weakest Princess HP | Avg Crown Diff |
|---|---:|---:|---:|---:|---:|
| `holdout-icebow-rocket` | 22 / 24 (91.7%) | **24 / 24 (100.0%)** | **+2** | 2593.8 | +1.33 |
| `holdout-exec-nado-hog` | 23 / 24 (95.8%) | **24 / 24 (100.0%)** | **+1** | 1568.9 | +1.00 |
| `holdout-miner-wb-marcher` | 23 / 24 (95.8%) | **23 / 24 (95.8%)** | 0 | 1597.8 | +1.00 |
| `holdout-egolem-healer` | 19 / 24 (79.2%) | **22 / 24 (91.7%)** | **+3** | 1294.6 | +1.17 |
| `holdout-gskeleton-loon` | 20 / 24 (83.3%) | **21 / 24 (87.5%)** | **+1** | 1273.4 | +0.79 |
| `holdout-midladder-witch` | 19 / 24 (79.2%) | **18 / 24 (75.0%)** | -1 | 971.9 | +0.21 |
| `holdout-gobgiant-sparky` | 1 / 24 (4.2%) | **7 / 24 (29.2%)** | **+6** | 321.0 | -0.54 |
| `holdout-3m-pump-hogs` | 1 / 24 (4.2%) | **3 / 24 (12.5%)** | **+2** | 32.5 | -1.50 |
| **Total (192 games)** | **128 / 192 (66.7%)** | **142 / 192 (74.0%)** | **+14 wins (+7.3%)** | — | — |

**Combined across all 24 decks (576 games): 412 / 576 wins (71.5%, +1 draw).**

## 3. Tactical, Latency & Two-Lane Symmetry Audit

Measured across 32 full matches (2 rounds × 16 decks) using single-threaded CPU inference (`torch.set_num_threads(1)`):

- **Single-thread CPU latency (`B=1`)**: **5.16 ms median**, **7.86 ms p95**
- **Cannon center-pull accuracy**: **84 / 84 (100.0%)** (`AvgRow = 9.94`, `Avg|dX| = 0.50`)
- **Hog Rider bridge-play rate**: **199 / 201 (99.0%)** (`AvgRow = 14.47`, `Avg|dX| = 6.66`)
- **Musketeer positioning**: safe deep-center backline (`AvgRow = 7.18`, `Avg|dX| = 1.95`), actively defending both lanes and air pushes (`78` anti-air responses across `46` eligible air-threat ticks)
- **Two-lane symmetry** (32-game split-lane stress test, **24 / 32 = 75.0% win rate**, up from 65.6% on v1):

| Card | v1 (Enemy Left) | **v2 (Enemy Left)** | **v2 (Enemy Right)** |
|---|---:|---:|---:|
| `Cannon` | 3% left | **90% left** (`col=8.1`) | **95% right** (`col=9.0`) |
| `Musketeer` | 0% left | **88% left** (`col=7.4`) | **95% right** (`col=10.1`) |
| `IceGolemite` | 12% left | **84% left** (`col=4.7`) | **97% right** (`col=12.1`) |
| `Log` | 77% left | **75% left** (`col=5.5`) | **100% right** (`col=14.0`) |
| `IceSpirits` | 0% left | **65% left** (`col=8.2`) | **99% right** (`col=10.2`) |
| `Skeletons` | 8% left | **57% left** (`col=9.1`) | **99% right** (`col=10.6`) |
| `HogRider` | 0% left | **57% left** (`col=7.6`) | **96% right** (`col=14.7`) |

## 4. Head-to-Head Neural Mirror Progression (48 Paired-Seat Hog 2.6 Games)

| Matchup | Result | Win Rate |
|---|---|---:|
| `RoyaleNet v2 (u=980)` vs `RoyaleNet v1 (u=830)` | **25W – 23L – 0D** | **52.1%** |
| `RoyaleNet v1 (u=830)` vs `Stage 2A (u=480)` | **48W – 0L – 0D** | **100.0%** |
| `RoyaleNet v1 (u=830)` vs `Stage 1B (u=240)` | **48W – 0L – 0D** | **100.0%** |
