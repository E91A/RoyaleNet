# RoyaleNet evaluation results

## v3.3 against v3.2

[Recorded metrics](v3.3/summary.json) · [Per-deck results](v3.3/decks.csv) · [All 1,024 paired games](v3.3/unseen_64.csv) · [Checkpoint](../../models/royalenet/README.md)

### Unseen deck combinations

The primary test used 64 held-out combinations of eight cards. Each model played both seats for eight opening deals against CRForge's standard scripted opponent. The same seeds, decks and seats were used for both policies. The 64 combinations were held apart from the recorded training decks, 32 validation decks and earlier evaluation sets. Individual cards can appear in more than one set.

| Model | Wins | Draws | Losses | Win rate |
|---|---:|---:|---:|---:|
| v3.2 | 862 | 4 | 158 | 84.18% |
| v3.3 | 857 | 6 | 161 | 83.69% |

v3.3 gained wins on 102 deals and lost wins on 107. Across the 64 decks, its win count improved on 19, stayed the same on 23 and fell on 22. The 95% bootstrap interval for the paired change was **−3.03 to +2.05 percentage points** around an estimate of **−0.49**. Resampling used 12,000 draws of 64 decks with replacement, keeping every deal, seat and model pair together (NumPy seed `8091`).

In [unseen_64.csv](v3.3/unseen_64.csv), each row pairs the two models' outcomes for one seed and seat. A win scores 1, a draw 0.5 and a loss 0. Win rate counts only rows with a score of 1. The deck column preserves the simulator's card order. [decks.csv](v3.3/decks.csv) sorts the card names within each composition.

### Opponent prediction

Both predictors saw identical public states immediately before opponent plays in the v3.2 games. The predictors received no indication of whether the next card was new.

| Top prediction correct | Plays | v3.2 | v3.3 |
|---|---:|---:|---:|
| All plays | 35,399 | 61.04% | 60.61% |
| Previously played cards | 28,199 | 75.28% | 74.88% |
| First appearance in the game | 7,200 | 378 (5.25%) | 339 (4.71%) |

In [summary.json](v3.3/summary.json), `on_v32_games` contains v3.2 game outcomes and both models' predictions on those positions. The `v33` block uses positions reached by v3.3. In either block, `top1` and `first_top1` refer to v3.3 forecasts. The corresponding v3.2 fields are `v32_top1_same_states` and `v32_first`.

### Other simulator tests

| Test | Games per model | v3.2 wins | v3.3 wins |
|---|---:|---:|---:|
| Original eight holdouts (`original_holdout`) | 192 | 153 | 157 |
| Earlier 24 combinations (`new_24`) | 192 | 151 | 163 |
| Split-lane opponent on the 64 decks (`stress_64`) | 256 | 232 | 235 |
| New deals on the original eight holdouts (`fresh_holdout`) | 192 | 158 | 168 |

In 256 direct Hog 2.6 games against v3.2, v3.3 recorded **148 wins, 1 draw and 107 losses**. Its win rate was 57.81% and its score with half credit for draws was 58.01%. The direct matchup and the scripted tests answer different questions and are reported separately.

---

## RoyaleNet v2 benchmark results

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
