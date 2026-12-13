# RoyaleNet Hog 2.6 Policy (`royalenet_hog26_v1.pt`)

A single, self-contained **3.25 MB** troop-aware neural network checkpoint (754,885 parameters + embedded Level-11 static combat stat catalog for 1,275 Clash Royale units/cards) trained completely from scratch on CRForge via multi-stage long-horizon PPO + PFSP Self-Play League.

- **File**: `models/royalenet/royalenet_hog26_v1.pt`
- **SHA-256**: `32ca8bf77e5d62a647eca04c10116e39f1b887263506649598ab457c80574a16`
- **Training steps**: `4,608,000` decisions (`u=830`, Stage 3 PFSP League)
- **Official 16-Deck Benchmark (384 games)**: **246 / 384 (64.1% win rate, 3 draws)** — up from the previous system's **196 / 384 (51.0%)**
- **8 Completely Unseen Holdout Decks (192 games)**: **128 / 192 (66.7% win rate, 4 draws)**
- **Single-thread CPU latency**: **4.99 ms** median (`8.75 ms` p95) — zero JVM forecast, zero lookup tables, zero external reference repo required

See [Full Evaluation Results](../../results/royalenet/README.md) and the root [README](../../README.md) for architecture details and usage instructions.
