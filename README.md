# DeepMig 🚗

**Robust Service Migration for Autonomous Vehicles Leveraging Deep Learning and Cooperative V2V Protocols**

*Seyed Hossein Ahmadpanah, Amir Sahafi, Seyed Hossein Erfani*

---

## Overview

DeepMig is a production-ready Python implementation of the **Cognitive Seamless Service Migration** framework from the paper published in *Scientific Reports*. The framework solves a core challenge in autonomous vehicle networks: migrating containerized services between Mobile Edge Computing (MEC) servers while a vehicle is moving at high speed, without dropping connections or violating the ≤20ms latency SLA.

### The Problem

When an autonomous vehicle moves from one edge server's coverage zone to another, its containerised services (ADAS algorithms, HD mapping, sensor fusion) must migrate seamlessly. Existing approaches fail because:

- **Reactive dirty-page tracking** repeatedly re-transmits pages that were dirtied *just after* synchronisation
- **Content-agnostic compression** applies the same algorithm to sparse GPS logs and dense LiDAR point clouds
- **Static migration triggers** initiate the final stop-and-copy phase at the worst possible moment

### The Solution (Five Contributions)

| # | Component | Paper Section | Key Equation |
|---|-----------|--------------|-------------|
| 1 | **LSTM Predictive Filtering** | §3.2 | P(pₖ = dirty at t+1) = σ(W_out · hₜ + b_out) |
| 2 | **Content-Aware Semantic Compression** | §3.3 | L_AE = ‖x − x̂‖² + λ‖z‖² |
| 3 | **DRL Bandwidth-Adaptive Policy** | §3.4 | R = −αT_down − βT_mig + γI(✓) − δI(a₂) − εI(✗) |
| 4 | **Merkle Tree Integrity** | §3.5.1 | Granular SHA-256 chunk verification |
| 5 | **V2V Cooperative Multi-Path** | §3.5.2 | Store-carry-forward relay for non-critical pages |

---

## Key Results

| Method | Migration Time (s) | Downtime (ms) | Data Transferred (MB) | Failure @ 100km/h |
|--------|--------------------|--------------|----------------------|-------------------|
| Pre-Copy | 4.20 | 280 | 145 | ~60% |
| Post-Copy | 1.10 | 650 | 55 | ~50% |
| IACMT (SOTA) | 2.45 | 170 | 82 | ~38% |
| **DeepMig (Ours)** | **1.81** | **112** | **48** | **<2%** |

Improvements over IACMT: **34% less downtime**, **28% less redundant data**, **8.4× compression on LiDAR**.

---

## Installation

```bash
git clone https://github.com/ahmadpanah/deepmig
cd deepmig
pip install -r requirements.txt
```

### Requirements

```
torch>=2.0.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
pyyaml>=6.0
pytest>=7.4.0
zstandard>=0.21.0
tqdm>=4.65.0
```

Optional GPU acceleration (LSTM inference + Autoencoder training):
```bash
# CUDA 12.x
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## Quick Start

```python
from src.model import LSTMDirtyPagePredictor, PPOAgent
from src.data import ContainerMemorySimulator, build_lstm_features, IoVSimulator
from src.train import LSTMTrainer, DRLTrainer

# 1. Generate synthetic IoV data
sim = ContainerMemorySimulator(n_pages=512)
pages = sim.generate_traces()

# 2. Train LSTM dirty-page predictor
X, y = build_lstm_features(pages, window_size=10)
model = LSTMDirtyPagePredictor(input_size=8, hidden_size=64, num_layers=2)
trainer = LSTMTrainer(model)
history = trainer.train(X, y, epochs=50)

# 3. Predict which pages will become dirty
import torch
x_test = torch.FloatTensor(X[:32])
probs, should_skip = model.predict_dirty(x_test, threshold=0.65)
print(f"Pages to skip: {should_skip.sum().item()}/{len(should_skip)}")

# 4. Train DRL migration agent
env = IoVSimulator(n_pages=512, max_steps=100)
agent = PPOAgent(state_dim=7, action_dim=3)
drl = DRLTrainer(agent, env)
drl.train(n_episodes=300)
```

---

## Repository Structure

```
deepmig/
├── src/
│   ├── model.py          # LSTM predictor, Autoencoder, PPO agent
│   ├── data.py           # IoV simulator, memory trace generator, features
│   ├── train.py          # Training loops (LSTM, Semantic Compression, PPO)
│   ├── evaluate.py       # Compression ratios, Merkle tree, benchmarks
│   └── utils.py          # Plotting, seed setting, result saving
├── scripts/
│   └── run_experiments.py  # Full benchmark reproducing paper figures
├── tests/
│   └── test_deepmig.py   # Unit tests (pytest)
├── configs/
│   └── config.yaml       # All hyperparameters from the paper
├── notebooks/
│   └── demo.ipynb        # Interactive walkthrough
├── outputs/              # Generated figures and results (created at runtime)
├── checkpoints/          # Saved model weights (created at runtime)
└── requirements.txt
```

---

## Reproducing Paper Results

### Full run (~30 min on CPU, ~5 min on GPU)
```bash
python scripts/run_experiments.py
```

### Quick test (~2 min)
```bash
python scripts/run_experiments.py --quick
```

### Run tests
```bash
pytest tests/ -v
```

### Outputs generated
- `outputs/fig4_redundant_data.png` — Figure 4: Redundant data vs. iteration
- `outputs/fig5_compression_ratios.png` — Figure 5: CR by data type
- `outputs/fig6_failure_rate.png` — Figure 6: Failure rate vs. velocity
- `outputs/training_curves.png` — Training loss and DRL reward curves
- `outputs/results.json` — All numeric results

---

## Architecture Details

### 1. LSTM Predictive Dirty-Page Filtering (`model.py: LSTMDirtyPagePredictor`)

```
Input: x_{k,t} ∈ ℝ⁸  (dirty_bit, freq_5, freq_10, intensity, one-hot category)
       Over window T_window = 10 steps

LSTM gates (Eq. 1–6):
  iₜ = σ(Wₓᵢxₜ + Wₕᵢhₜ₋₁ + bᵢ)      # Input gate
  fₜ = σ(Wₓ_fxₜ + Wₕ_fhₜ₋₁ + b_f)     # Forget gate
  oₜ = σ(Wₓₒxₜ + Wₕₒhₜ₋₁ + bₒ)       # Output gate
  c̃ₜ = tanh(Wₓ_cxₜ + Wₕ_chₜ₋₁ + b_c) # Candidate cell
  cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ c̃ₜ           # Cell state
  hₜ = oₜ ⊙ tanh(cₜ)                  # Hidden state

Output (Eq. 7): P(pₖ = dirty at t+1) = σ(Wₒᵤₜhₜ + bₒᵤₜ)

Decision: if P > θ_pred → skip page (defer to stop-and-copy)
```

### 2. Content-Aware Semantic Compression (`model.py: SemanticClassifier + DenseAutoencoder`)

```
Classifier: Shallow CNN on 256-byte page → {Sensor, LiDAR, Code, Generic}

Per-category strategy:
  Sensor  → RLE + Huffman           (CR ≈ 3.6×)
  LiDAR   → Deep Autoencoder        (CR ≈ 8.4×, L_AE = ‖x-x̂‖² + λ‖z‖²)
  Code    → Zstandard               (CR ≈ 4.1×)
  Generic → Dynamic Huffman         (CR ≈ 2.0×)
```

### 3. DRL Migration Agent (`model.py: PPOAgent + MigrationPolicyNetwork`)

```
State s = [BW, SNR, velocity, queue_len, dirty_pages, elapsed, pred_active_ratio]
Actions: {Wait, Continue Precopy, Initiate Stop-and-Copy}

Reward: R = -α·T_down - β·T_total + γ·I(success) - δ·I(a=continue) - ε·I(failure)
        α=1.0, β=0.5, γ=10.0, δ=0.1, ε=20.0

Algorithm: Proximal Policy Optimisation (PPO)
  L_clip = E[min(rₜπₜ, clip(rₜ, 1±ε)πₜ)]
```

---

## Configuration

All hyperparameters live in `configs/config.yaml`. Key entries:

```yaml
lstm:
  hidden_size: 64
  num_layers: 2
  prediction_threshold: 0.65   # θ_pred

drl:
  alpha: 1.0     # downtime penalty weight
  gamma_reward: 10.0  # success bonus
  epsilon_fail: 20.0  # failure penalty

compression:
  zstd_level: 3
```

---

## Assumptions & Implementation Notes

- **SUMO/ns-3 not required**: Mobility and channel are implemented natively in Python (`data.py: VehicleMobilityModel`, `IoVChannelModel`). To use real SUMO traces, replace `VehicleMobilityModel.generate_traces()` with a SUMO trace parser.
- **Autoencoder is a practical substitute**: Full LiDAR codecs (e.g., Draco) would give higher real-world CRs; the autoencoder demonstrates the learning-based compression principle.
- **DRL state is normalised**: All state dimensions scaled to [0,1] for stable training.

---

## License

MIT License — see `LICENSE` for details.
