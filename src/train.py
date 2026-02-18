"""
DeepMig: Training Pipelines
============================
Trains all three learnable components:
  1. LSTM dirty-page predictor
  2. Semantic classifier + autoencoder
  3. PPO DRL migration agent
"""

from __future__ import annotations

import time
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from src.model import (
    LSTMDirtyPagePredictor,
    SemanticClassifier,
    DenseAutoencoder,
    PPOAgent,
)
from src.data import (
    ContainerMemorySimulator,
    build_lstm_features,
    build_page_bytes_dataset,
    IoVSimulator,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. LSTM Predictor Trainer
# ---------------------------------------------------------------------------

class LSTMTrainer:
    """Train the LSTM dirty-page predictor (Section 3.2)."""

    def __init__(
        self,
        model: LSTMDirtyPagePredictor,
        lr: float = 1e-3,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.BCELoss()
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_f1": []}

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 50,
        batch_size: int = 128,
        val_split: float = 0.2,
        checkpoint_dir: Optional[Path] = None,
    ) -> Dict[str, List[float]]:
        """
        Training loop with validation, early stopping, and checkpointing.

        Parameters
        ----------
        X : (N, T_window, features)
        y : (N,) binary labels
        """
        X_t = torch.FloatTensor(X)
        y_t = torch.FloatTensor(y)
        dataset = TensorDataset(X_t, y_t)

        n_val = int(len(dataset) * val_split)
        n_train = len(dataset) - n_val
        train_ds, val_ds = random_split(dataset, [n_train, n_val])
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)

        best_val_loss = float("inf")
        patience, patience_count = 5, 0

        for epoch in range(1, epochs + 1):
            # --- Train ---
            self.model.train()
            epoch_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                self.optimizer.zero_grad()
                probs, _ = self.model(xb)
                loss = self.criterion(probs, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                epoch_loss += loss.item() * len(xb)
            train_loss = epoch_loss / n_train

            # --- Validate ---
            val_loss, val_f1 = self._evaluate(val_loader)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_f1"].append(val_f1)

            if epoch % 10 == 0 or epoch == 1:
                log.info(f"LSTM Epoch {epoch:3d}/{epochs} | "
                         f"train_loss={train_loss:.4f} | "
                         f"val_loss={val_loss:.4f} | "
                         f"val_F1={val_f1:.4f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_count = 0
                if checkpoint_dir:
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(self.model.state_dict(), checkpoint_dir / "lstm_best.pt")
            else:
                patience_count += 1
                if patience_count >= patience:
                    log.info(f"Early stopping at epoch {epoch}")
                    break

        return self.history

    def _evaluate(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss, all_preds, all_labels = 0.0, [], []
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                probs, _ = self.model(xb)
                loss = self.criterion(probs, yb)
                total_loss += loss.item() * len(xb)
                all_preds.extend((probs > 0.5).cpu().numpy())
                all_labels.extend(yb.cpu().numpy())

        avg_loss = total_loss / len(loader.dataset)
        f1 = _f1_score(np.array(all_labels), np.array(all_preds))
        return avg_loss, f1


# ---------------------------------------------------------------------------
# 2. Semantic Classifier + Autoencoder Trainer
# ---------------------------------------------------------------------------

class SemanticCompressionTrainer:
    """Train classifier and autoencoder for content-aware compression (Section 3.3)."""

    def __init__(
        self,
        classifier: SemanticClassifier,
        autoencoder: DenseAutoencoder,
        device: str = "cpu",
    ) -> None:
        self.classifier = classifier.to(device)
        self.autoencoder = autoencoder.to(device)
        self.device = device

        self.clf_optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
        self.ae_optimizer = torch.optim.Adam(autoencoder.parameters(), lr=1e-3)
        self.clf_criterion = nn.CrossEntropyLoss()
        self.history: Dict[str, List[float]] = {
            "clf_loss": [], "ae_loss": [], "clf_acc": []
        }

    def train_classifier(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 30,
        batch_size: int = 64,
    ) -> None:
        X_t = torch.FloatTensor(X)
        y_t = torch.LongTensor(y)
        loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)

        for epoch in range(1, epochs + 1):
            self.classifier.train()
            epoch_loss, correct = 0.0, 0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                self.clf_optimizer.zero_grad()
                logits = self.classifier(xb)
                loss = self.clf_criterion(logits, yb)
                loss.backward()
                self.clf_optimizer.step()
                epoch_loss += loss.item() * len(xb)
                correct += (logits.argmax(1) == yb).sum().item()

            acc = correct / len(X_t)
            self.history["clf_loss"].append(epoch_loss / len(X_t))
            self.history["clf_acc"].append(acc)
            if epoch % 10 == 0:
                log.info(f"Classifier Epoch {epoch:3d}/{epochs} | "
                         f"loss={epoch_loss/len(X_t):.4f} | acc={acc:.4f}")

    def train_autoencoder(
        self,
        X_lidar: np.ndarray,
        epochs: int = 30,
        batch_size: int = 64,
        checkpoint_dir: Optional[Path] = None,
    ) -> None:
        """Train autoencoder only on LiDAR/dense data pages."""
        X_t = torch.FloatTensor(X_lidar)
        loader = DataLoader(TensorDataset(X_t), batch_size=batch_size, shuffle=True)

        for epoch in range(1, epochs + 1):
            self.autoencoder.train()
            epoch_loss = 0.0
            for (xb,) in loader:
                xb = xb.to(self.device)
                self.ae_optimizer.zero_grad()
                loss = self.autoencoder.loss(xb)
                loss.backward()
                self.ae_optimizer.step()
                epoch_loss += loss.item() * len(xb)

            self.history["ae_loss"].append(epoch_loss / len(X_t))
            if epoch % 10 == 0:
                log.info(f"Autoencoder Epoch {epoch:3d}/{epochs} | "
                         f"loss={epoch_loss/len(X_t):.6f}")

        if checkpoint_dir:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save(self.autoencoder.state_dict(), checkpoint_dir / "autoencoder_best.pt")


# ---------------------------------------------------------------------------
# 3. PPO DRL Agent Trainer
# ---------------------------------------------------------------------------

class DRLTrainer:
    """Train the PPO migration agent (Section 3.4)."""

    def __init__(
        self,
        agent: PPOAgent,
        env: IoVSimulator,
    ) -> None:
        self.agent = agent
        self.env = env
        self.history: Dict[str, List[float]] = {
            "episode_reward": [],
            "success_rate": [],
            "avg_downtime_ms": [],
            "avg_migration_time_s": [],
            "failure_rate": [],
        }

    def train(
        self,
        n_episodes: int = 500,
        update_every: int = 20,
        checkpoint_dir: Optional[Path] = None,
    ) -> Dict[str, List[float]]:
        successes, failures, downtimes, migration_times = [], [], [], []

        for episode in range(1, n_episodes + 1):
            state = self.env.reset()
            ep_reward = 0.0
            done = False

            while not done:
                action = self.agent.select_action(state)
                next_state, reward, done, info = self.env.step(action)
                self.agent.store_reward(reward, done)
                state = next_state
                ep_reward += reward

                if done:
                    successes.append(float(info["success"]))
                    failures.append(float(info["failure"]))
                    if info["success"]:
                        downtimes.append(info["t_downtime_ms"])
                        migration_times.append(info["t_total_s"])

            self.history["episode_reward"].append(ep_reward)

            # PPO update every N episodes
            if episode % update_every == 0:
                losses = self.agent.update()

                window = min(update_every, len(successes))
                self.history["success_rate"].append(np.mean(successes[-window:]))
                self.history["failure_rate"].append(np.mean(failures[-window:]))
                self.history["avg_downtime_ms"].append(
                    np.mean(downtimes[-window:]) if downtimes else 0.0
                )
                self.history["avg_migration_time_s"].append(
                    np.mean(migration_times[-window:]) if migration_times else 0.0
                )

                if episode % 100 == 0:
                    log.info(
                        f"DRL Episode {episode:4d}/{n_episodes} | "
                        f"reward={ep_reward:.2f} | "
                        f"success={self.history['success_rate'][-1]:.2%} | "
                        f"failure={self.history['failure_rate'][-1]:.2%} | "
                        f"downtime={self.history['avg_downtime_ms'][-1]:.1f}ms"
                    )

        if checkpoint_dir:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save(self.agent.policy.state_dict(), checkpoint_dir / "drl_policy.pt")
            log.info(f"DRL policy saved to {checkpoint_dir / 'drl_policy.pt'}")

        return self.history


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    return 2 * precision * recall / (precision + recall + 1e-8)
