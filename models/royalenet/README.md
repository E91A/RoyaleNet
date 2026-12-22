# RoyaleNet Hog 2.6 checkpoints

## v3.3 simulator policy

[royalenet_hog26_v33.pt](royalenet_hog26_v33.pt) contains 2,795,783 parameters, the card vocabulary and the level-11 stat catalog. The frozen v3.2 weights are included. The v3.3 run trained 381,940 parameters over 2,088,960 decisions and 3,392 completed games on an NVIDIA L4. Update 102 was selected using a separate validation set.

| File property | Value |
|---|---|
| Size | 11,966,617 bytes |
| SHA-256 | `bac263fb5a5127b52922d6637e208e815d3d2074df06adeba65664a5a6904a74` |
| Loader | [`load_v33`](../../clash_ai/royalenet_v33.py) |
| Evaluation | [Paired results against v3.2](../../results/royalenet/README.md) |

### Use v3.3 in CRForge

The [CPU loading example](../../README.md#load-v33-on-cpu) only requires NumPy and PyTorch. Simulator inference additionally uses the [CRForge revision from training](https://github.com/voonhous/crforge/tree/8be539ea0d1de393681299c1d84148fdc5ef013d), game tables `16.635.8` and the [C feature extractor](../../clash_ai/obs_extractor.py), which builds with GCC on Linux.

Configure the arena with `LadderConfig(decision_ticks=10, level=11, tower_level=11, mask_version=2)`. The example assumes a reset `VectorBattle` called `arena`, with Hog 2.6 in seat 0 for each game.

```python
import numpy as np
from clash_ai.obs_extractor import CRForgeExtractor
from clash_ai.royalenet_v33 import load_v33

net, catalog, metadata = load_v33("models/royalenet/royalenet_hog26_v33.pt")
extractor = CRForgeExtractor(arena, catalog)
seats = np.zeros(arena.count, dtype=np.int64)
hidden = net.base.initial_state(arena.count, net.pool.device)

# Repeat these lines once per decision.
actions, log_probs, hidden = net.predict(arena, extractor, seats, hidden)
arena.actions[np.arange(arena.count), seats] = actions.cpu().numpy()
next_cards = [net.vocab[i] for i in log_probs.argmax(1).tolist()]
```

Set the other seat's actions and step the arena after each decision. Keep the hidden state across steps and zero each finished game's row before starting a new match. Actions use CRForge's integer encoding, where 0 means wait. Each forecast is a distribution over the checkpoint vocabulary in log space. The policy reads only the selected seat's public features.

The v2 runner and training commands use a different model format. This release includes v3.3 inference code and recorded evaluations. The original Colab training workflow is separate.

## v2 runner policy

A single, self-contained **3.25 MB** troop-aware neural network checkpoint (`754,885` parameters + embedded Level-11 static combat stat catalog for 1,275 Clash Royale units and cards) trained completely from scratch on CRForge via multi-stage long-horizon PPO, symmetric two-lane distillation, and a PFSP Self-Play League.

- **File**: `models/royalenet/royalenet_hog26_v2.pt`
- **SHA-256**: `9ed9a3c3753a8b9c6cf68abf0500bf15e5729295daab3866f588ec66ad6d86e0`
- **Training steps**: `5,529,600` decisions (`Stage 4B`, `u=980`)
- **Official 16-Deck Benchmark (384 games)**: **270 / 384 (70.3% win rate, 1 draw)**
- **Strictly Unseen 8-Deck Holdout (192 games)**: **142 / 192 (74.0% win rate, 0 draws)**
- **Combined 24-Deck Total (576 games)**: **412 / 576 (71.5% win rate)**
- **Single-thread CPU latency**: **5.16 ms** median (`7.86 ms` p95) — zero heuristics, zero lookup tables, zero live simulator required

See [Full Evaluation Results](../../results/royalenet/README.md) and the root [README](../../README.md) for architecture details and usage instructions.
