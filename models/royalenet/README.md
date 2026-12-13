# RoyaleNet Hog 2.6 Policy (`royalenet_hog26_v2.pt`)

A single, self-contained **3.25 MB** troop-aware neural network checkpoint (`754,885` parameters + embedded Level-11 static combat stat catalog for 1,275 Clash Royale units and cards) trained completely from scratch on CRForge via multi-stage long-horizon PPO, symmetric two-lane distillation, and a PFSP Self-Play League.

- **File**: `models/royalenet/royalenet_hog26_v2.pt`
- **SHA-256**: `9ed9a3c3753a8b9c6cf68abf0500bf15e5729295daab3866f588ec66ad6d86e0`
- **Training steps**: `5,529,600` decisions (`Stage 4B`, `u=980`)
- **Official 16-Deck Benchmark (384 games)**: **270 / 384 (70.3% win rate, 1 draw)**
- **Strictly Unseen 8-Deck Holdout (192 games)**: **142 / 192 (74.0% win rate, 0 draws)**
- **Combined 24-Deck Total (576 games)**: **412 / 576 (71.5% win rate)**
- **Single-thread CPU latency**: **5.16 ms** median (`7.86 ms` p95) — zero heuristics, zero lookup tables, zero live simulator required

See [Full Evaluation Results](../../results/royalenet/README.md) and the root [README](../../README.md) for architecture details and usage instructions.
