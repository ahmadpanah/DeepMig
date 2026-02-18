"""
DeepMig: Utilities
==================
Visualization, metrics computation, experiment helpers.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def set_seed(seed: int = 42) -> None:
    """Set seeds for full reproducibility."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Figure 4: Redundant Data Transmission
# ---------------------------------------------------------------------------

def plot_redundant_data(save_path: Optional[Path] = None) -> plt.Figure:
    """Reproduce Figure 4 from the paper."""
    rounds = np.arange(1, 9)

    # Data patterns matching Figure 4 (approximate from paper)
    precopy = np.array([120, 108, 104, 102, 103, 101, 100, 99])
    iacmt   = np.array([100,  80,  60,  35,  25,  12,   5,   2])
    proposed = np.array([60,  40,  20,   5,   1,   0,   0,   0])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rounds, precopy, "k:", marker="^", label="Standard Pre-Copy", linewidth=1.5)
    ax.plot(rounds, iacmt, "r--", marker="s", label="IACMT (Baseline)", linewidth=1.5)
    ax.plot(rounds, proposed, "b-", marker="o", label="Proposed (LSTM-Predictive)", linewidth=2)

    # Annotate proactive prediction gap
    ax.annotate(
        "Proactive Prediction\nGap (~28% Reduction)",
        xy=(4, 20), xytext=(5, 60),
        arrowprops=dict(arrowstyle="->", color="gray"),
        fontsize=9, color="gray"
    )

    ax.set_xlabel("Migration Iteration Round")
    ax.set_ylabel("Redundant Data Volume (MB)")
    ax.set_title("Comparison of Redundant Data Transmission")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, 8)
    ax.set_ylim(0, 140)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Figure 5: Compression Ratio by Data Type
# ---------------------------------------------------------------------------

def plot_compression_ratios(save_path: Optional[Path] = None) -> plt.Figure:
    """Reproduce Figure 5 from the paper."""
    categories = ["Sparse Sensor Logs", "Dense LiDAR/Image", "Executable Code"]
    iacmt_crs = [3.5, 1.2, 2.3]
    proposed_crs = [3.6, 8.4, 4.1]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, iacmt_crs, width, label="IACMT (RLE + Huffman)", color="#d9534f")
    bars2 = ax.bar(x + width / 2, proposed_crs, width, label="Proposed (Semantic)", color="#337ab7")

    # Value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=10)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel("Compression Ratio (CR)")
    ax.set_title("Compression Efficiency by Data Content Type")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, 10)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Figure 6: Failure Rate vs Velocity
# ---------------------------------------------------------------------------

def plot_failure_rate(
    failure_data: Dict,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Reproduce Figure 6 from the paper."""
    velocities = failure_data["velocity"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(velocities, failure_data["precopy"], "k:", marker="^",
            label="Standard Pre-Copy", linewidth=1.5)
    ax.plot(velocities, failure_data["iacmt"], "r--", marker="s",
            label="IACMT (Baseline)", linewidth=1.5)
    ax.plot(velocities, failure_data["proposed"], "b-", marker="o",
            label="Proposed (DRL-Adaptive)", linewidth=2)

    ax.annotate("IACMT > 15%\n(Reactive Lag)", xy=(80, 15), xytext=(65, 25),
                arrowprops=dict(arrowstyle="->", color="red"), color="red", fontsize=9)
    ax.annotate("Proposed < 2%\n(Robustness)", xy=(100, 2), xytext=(85, 10),
                arrowprops=dict(arrowstyle="->", color="blue"), color="blue", fontsize=9)

    ax.set_xlabel("Vehicle Velocity (km/h)")
    ax.set_ylabel("Handover Failure Rate (%)")
    ax.set_title("Reliability Analysis: Failure Rate vs. Velocity")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(30, 100)
    ax.set_ylim(0, 65)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Training History Plots
# ---------------------------------------------------------------------------

def plot_training_history(
    lstm_history: Dict,
    drl_history: Dict,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot LSTM and DRL training curves."""
    fig = plt.figure(figsize=(14, 5))
    gs = gridspec.GridSpec(1, 3, figure=fig)

    # LSTM loss
    ax1 = fig.add_subplot(gs[0])
    epochs = range(1, len(lstm_history["train_loss"]) + 1)
    ax1.plot(epochs, lstm_history["train_loss"], label="Train Loss")
    ax1.plot(epochs, lstm_history["val_loss"], label="Val Loss")
    ax1.set_title("LSTM Training Loss (BCE)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # LSTM F1
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(epochs, lstm_history["val_f1"], color="green")
    ax2.axhline(y=0.85, linestyle="--", color="gray", label="Target F1=0.85")
    ax2.set_title("LSTM Validation F1-Score")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("F1-Score")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # DRL reward
    ax3 = fig.add_subplot(gs[2])
    episodes = range(len(drl_history["episode_reward"]))
    rewards = np.array(drl_history["episode_reward"])
    # Smooth
    window = min(20, len(rewards))
    smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
    ax3.plot(episodes[:len(smoothed)], smoothed, color="purple")
    ax3.set_title("DRL Episode Reward (PPO)")
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("Total Reward")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def save_results(results: Dict, path: Path) -> None:
    """Save benchmark results to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Results saved to {path}")
