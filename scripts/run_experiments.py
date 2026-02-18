"""
DeepMig: Main Experiment Runner
================================
Trains all models and reproduces paper results.

Usage:
    python scripts/run_experiments.py [--quick]

    --quick: Use small dataset for fast testing (~2 min)
    Full run: ~20-30 min on CPU
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")

from src.model import LSTMDirtyPagePredictor, SemanticClassifier, DenseAutoencoder, PPOAgent
from src.data import ContainerMemorySimulator, build_lstm_features, build_page_bytes_dataset, IoVSimulator
from src.train import LSTMTrainer, SemanticCompressionTrainer, DRLTrainer
from src.evaluate import run_full_benchmark, failure_rate_vs_velocity
from src.utils import set_seed, get_device, plot_redundant_data, plot_compression_ratios, plot_failure_rate, plot_training_history, save_results

OUTPUT_DIR = Path("outputs")
CKPT_DIR = Path("checkpoints")


def main(quick: bool = False) -> None:
    set_seed(42)
    device = get_device()
    print(f"Device: {device}")
    print(f"Mode: {'Quick (small dataset)' if quick else 'Full'}")

    n_pages = 100 if quick else 512
    epochs_lstm = 5 if quick else 50
    epochs_ae = 5 if quick else 30
    drl_episodes = 50 if quick else 300

    OUTPUT_DIR.mkdir(exist_ok=True)
    CKPT_DIR.mkdir(exist_ok=True)

    # -----------------------------------------------------------------------
    # Step 1: Generate Synthetic Data
    # -----------------------------------------------------------------------
    print("\n[1/4] Generating synthetic IoV data...")
    sim = ContainerMemorySimulator(n_pages=n_pages, history_len=200)
    pages = sim.generate_traces()
    print(f"  Generated {len(pages)} memory pages")

    # Category breakdown
    for i, name in enumerate(["Sensor", "LiDAR", "Code", "Generic"]):
        count = sum(1 for p in pages if p.category == i)
        print(f"    {name}: {count}")

    # -----------------------------------------------------------------------
    # Step 2: Train LSTM Predictor
    # -----------------------------------------------------------------------
    print("\n[2/4] Training LSTM Dirty-Page Predictor...")
    X, y = build_lstm_features(pages, window_size=10)
    print(f"  Dataset: X={X.shape}, y={y.shape}, positive_rate={y.mean():.2%}")

    lstm_model = LSTMDirtyPagePredictor(input_size=8, hidden_size=64, num_layers=2)
    lstm_trainer = LSTMTrainer(lstm_model, lr=1e-3, device=device)
    lstm_history = lstm_trainer.train(X, y, epochs=epochs_lstm, batch_size=128, checkpoint_dir=CKPT_DIR)

    final_f1 = lstm_history["val_f1"][-1]
    print(f"  Final Val F1-Score: {final_f1:.4f}")

    # -----------------------------------------------------------------------
    # Step 3: Train Semantic Compression Models
    # -----------------------------------------------------------------------
    print("\n[3/4] Training Semantic Compression Models...")
    X_bytes, y_cat = build_page_bytes_dataset(pages)

    classifier = SemanticClassifier(page_bytes=X_bytes.shape[1], num_classes=4)
    autoencoder = DenseAutoencoder(input_dim=X_bytes.shape[1], latent_dim=32)
    comp_trainer = SemanticCompressionTrainer(classifier, autoencoder, device=device)

    comp_trainer.train_classifier(X_bytes, y_cat, epochs=epochs_ae, batch_size=64)
    X_lidar = X_bytes[y_cat == 1]
    if len(X_lidar) > 5:
        comp_trainer.train_autoencoder(X_lidar, epochs=epochs_ae, checkpoint_dir=CKPT_DIR)
    print(f"  Classifier accuracy: {comp_trainer.history['clf_acc'][-1]:.4f}")

    # -----------------------------------------------------------------------
    # Step 4: Train DRL Agent
    # -----------------------------------------------------------------------
    print("\n[4/4] Training PPO DRL Migration Agent...")
    env = IoVSimulator(n_pages=n_pages, max_steps=100)
    agent = PPOAgent(state_dim=7, action_dim=3)
    drl_trainer = DRLTrainer(agent, env)
    drl_history = drl_trainer.train(n_episodes=drl_episodes, update_every=10, checkpoint_dir=CKPT_DIR)

    if drl_history["success_rate"]:
        print(f"  Final success rate: {drl_history['success_rate'][-1]:.2%}")
        print(f"  Final failure rate: {drl_history['failure_rate'][-1]:.2%}")

    # -----------------------------------------------------------------------
    # Benchmark & Visualise
    # -----------------------------------------------------------------------
    print("\n[Benchmark] Running full evaluation...")
    benchmark_results = run_full_benchmark()

    velocities = [30, 40, 50, 60, 70, 80, 90, 100]
    fr = failure_rate_vs_velocity(velocities)

    print("\n[Plots] Generating paper figures...")
    plot_redundant_data(save_path=OUTPUT_DIR / "fig4_redundant_data.png")
    plot_compression_ratios(save_path=OUTPUT_DIR / "fig5_compression_ratios.png")
    plot_failure_rate(fr, save_path=OUTPUT_DIR / "fig6_failure_rate.png")
    plot_training_history(lstm_history, drl_history, save_path=OUTPUT_DIR / "training_curves.png")

    save_results(
        {
            "benchmark": benchmark_results,
            "failure_rate": fr,
            "lstm_final_f1": final_f1,
            "lstm_history": lstm_history,
            "drl_history": {k: v[-5:] for k, v in drl_history.items()},
        },
        OUTPUT_DIR / "results.json",
    )

    print(f"\n✓ All outputs saved to ./{OUTPUT_DIR}/")
    print("  fig4_redundant_data.png")
    print("  fig5_compression_ratios.png")
    print("  fig6_failure_rate.png")
    print("  training_curves.png")
    print("  results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepMig experiment runner")
    parser.add_argument("--quick", action="store_true", help="Fast test run with small data")
    args = parser.parse_args()
    main(quick=args.quick)
