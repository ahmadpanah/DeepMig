"""
DeepMig: Core Models
====================
Implements the three deep learning components from the paper:
  1. LSTM Predictive Dirty Page Filtering (Section 3.2)
  2. Content-Aware Semantic Compression (Section 3.3)
  3. DRL-Based Bandwidth-Adaptive Transmission Policy (Section 3.4)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional


# ---------------------------------------------------------------------------
# 1. LSTM Predictive Dirty Page Filtering
# ---------------------------------------------------------------------------

class LSTMDirtyPagePredictor(nn.Module):
    """
    Deep Temporal Predictive Filtering using LSTM networks (Section 3.2).

    Given a historical window of page-level features, predicts the probability
    that memory page p_k will become dirty at time t+1.

    Parameters
    ----------
    input_size : int
        Dimension of the feature vector x_{k,t} per page per timestep.
    hidden_size : int
        Number of LSTM hidden units.
    num_layers : int
        Number of stacked LSTM layers.
    dropout : float
        Dropout between LSTM layers (applied if num_layers > 1).
    """

    def __init__(
        self,
        input_size: int = 8,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Multi-layer LSTM (Equations 1–6 in paper)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Output layer: P(p_k = dirty at t+1) = σ(W_out * h_t + b_out)  [Eq. 7]
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, T_window, input_size). Historical feature sequence.
        hidden : optional
            Previous (h_0, c_0) states for stateful inference.

        Returns
        -------
        probs : torch.Tensor
            Shape (batch,). Dirty probability in [0, 1].
        hidden : Tuple[Tensor, Tensor]
            Updated hidden state for stateful streaming.
        """
        lstm_out, hidden = self.lstm(x, hidden)          # (B, T, H)
        last_hidden = lstm_out[:, -1, :]                 # take final timestep
        logit = self.output_layer(last_hidden).squeeze(-1)
        probs = torch.sigmoid(logit)                     # Eq. 7
        return probs, hidden

    def predict_dirty(
        self,
        x: torch.Tensor,
        threshold: float = 0.65,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Classify pages as 'will be dirty' or 'safe to transfer'.

        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, T_window, input_size).
        threshold : float
            θ_pred from paper. Pages above threshold are deferred.

        Returns
        -------
        probs : Tensor (batch,)
        should_skip : BoolTensor (batch,) – True means defer transfer
        """
        with torch.no_grad():
            probs, _ = self.forward(x)
        should_skip = probs > threshold
        return probs, should_skip


# ---------------------------------------------------------------------------
# 2. Content-Aware Semantic Compression (Section 3.3)
# ---------------------------------------------------------------------------

class SemanticClassifier(nn.Module):
    """
    Lightweight CNN-based semantic page classifier (Section 3.3.1).

    Classifies memory page byte patterns into:
      0 = Sparse Sensor Logs
      1 = Dense LiDAR / Multimedia
      2 = Executable Code / Text
      3 = Generic Unstructured

    Parameters
    ----------
    page_bytes : int
        Number of bytes per memory page (default 4096 for 4 KB pages).
    num_classes : int
        Number of semantic categories (4 as per paper).
    """

    def __init__(self, page_bytes: int = 256, num_classes: int = 4) -> None:
        super().__init__()
        self.page_bytes = page_bytes
        # Shallow CNN over byte sequence
        self.conv1 = nn.Conv1d(1, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=4, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Shape (batch, page_bytes). Raw byte values normalised to [0,1].

        Returns
        -------
        logits : torch.Tensor  Shape (batch, num_classes).
        """
        x = x.unsqueeze(1)           # (B, 1, L)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        return self.fc(x)

    @torch.no_grad()
    def classify(self, x: torch.Tensor) -> torch.Tensor:
        """Return integer class labels."""
        logits = self.forward(x)
        return logits.argmax(dim=-1)


class DenseAutoencoder(nn.Module):
    """
    Lightweight Deep Autoencoder for Dense/LiDAR data compression (Section 3.3.2).

    Loss: L_AE = ||x - x̂||² + λ||z||²   (reconstruction + sparsity)

    Parameters
    ----------
    input_dim : int
        Flattened page dimension.
    latent_dim : int
        Bottleneck dimension z.
    lambda_reg : float
        Sparsity regularisation weight λ.
    """

    def __init__(
        self,
        input_dim: int = 256,
        latent_dim: int = 32,
        lambda_reg: float = 0.001,
    ) -> None:
        super().__init__()
        self.lambda_reg = lambda_reg

        enc_dims = [input_dim, 128, 64, latent_dim]
        dec_dims = list(reversed(enc_dims))

        self.encoder = nn.Sequential(*self._make_layers(enc_dims, activation=True))
        self.decoder = nn.Sequential(*self._make_layers(dec_dims, activation=True, last_sigmoid=True))

    @staticmethod
    def _make_layers(dims, activation=True, last_sigmoid=False):
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            is_last = i == len(dims) - 2
            if is_last and last_sigmoid:
                layers.append(nn.Sigmoid())
            elif activation and not is_last:
                layers.append(nn.ReLU())
        return layers

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (x_hat, z)."""
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        """L_AE = MSE(x, x̂) + λ||z||²"""
        x_hat, z = self.forward(x)
        recon_loss = F.mse_loss(x_hat, x)
        reg_loss = self.lambda_reg * z.pow(2).mean()
        return recon_loss + reg_loss


# ---------------------------------------------------------------------------
# 3. DRL-Based Transmission Policy (Section 3.4)
# ---------------------------------------------------------------------------

class MigrationPolicyNetwork(nn.Module):
    """
    Actor-Critic network for the PPO-based DRL Migration Agent (Section 3.4).

    State vector s_t has 7 dimensions:
        [BW(t), SNR(t), velocity(t), queue_len(t), dirty_pages_rem(t),
         elapsed_time(t), pred_active_ratio(t)]

    Actions (discrete):
        0 = Wait
        1 = Continue Precopy Iterate
        2 = Initiate Stop-and-Copy

    Parameters
    ----------
    state_dim : int
    action_dim : int
    hidden_dim : int
    """

    def __init__(
        self,
        state_dim: int = 7,
        action_dim: int = 3,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)    # logits → softmax → π(a|s)
        self.critic = nn.Linear(hidden_dim, 1)            # V(s)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        action_probs : Tensor (batch, action_dim)
        value : Tensor (batch, 1)
        """
        shared_out = self.shared(state)
        action_logits = self.actor(shared_out)
        action_probs = F.softmax(action_logits, dim=-1)
        value = self.critic(shared_out)
        return action_probs, value

    def get_action(
        self, state: torch.Tensor
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.

        Returns
        -------
        action : int
        log_prob : Tensor scalar
        value : Tensor scalar
        """
        probs, value = self.forward(state.unsqueeze(0))
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob, value.squeeze()


class PPOAgent:
    """
    Proximal Policy Optimisation agent that wraps MigrationPolicyNetwork.

    Reward function (Section 3.4.2):
    R = -α·T_downtime - β·T_total_migration
        + γ·I(Success) - δ·I(a=Continue) - ε·I(Failure)
    """

    ACTION_WAIT = 0
    ACTION_CONTINUE = 1
    ACTION_STOP_AND_COPY = 2

    def __init__(
        self,
        state_dim: int = 7,
        action_dim: int = 3,
        lr_actor: float = 3e-4,
        lr_critic: float = 1e-3,
        gamma: float = 0.99,
        clip_epsilon: float = 0.2,
        entropy_coeff: float = 0.01,
        # reward weights
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma_reward: float = 10.0,
        delta: float = 0.1,
        epsilon_fail: float = 20.0,
    ) -> None:
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.entropy_coeff = entropy_coeff
        self.alpha = alpha
        self.beta = beta
        self.gamma_reward = gamma_reward
        self.delta = delta
        self.epsilon_fail = epsilon_fail

        self.policy = MigrationPolicyNetwork(state_dim, action_dim)
        self.optimizer = torch.optim.Adam([
            {"params": self.policy.actor.parameters(), "lr": lr_actor},
            {"params": self.policy.critic.parameters(), "lr": lr_critic},
            {"params": self.policy.shared.parameters(), "lr": lr_actor},
        ])

        self.memory: Dict[str, list] = {
            "states": [], "actions": [], "log_probs": [],
            "rewards": [], "values": [], "dones": [],
        }

    def compute_reward(
        self,
        action: int,
        t_downtime: float,
        t_total: float,
        success: bool,
        failure: bool,
    ) -> float:
        """Reward function from Section 3.4.2."""
        r = (
            -self.alpha * t_downtime
            - self.beta * t_total
            + self.gamma_reward * float(success)
            - self.delta * float(action == self.ACTION_CONTINUE)
            - self.epsilon_fail * float(failure)
        )
        return r

    def select_action(self, state: np.ndarray) -> int:
        state_t = torch.FloatTensor(state)
        action, log_prob, value = self.policy.get_action(state_t)
        self.memory["states"].append(state_t)
        self.memory["actions"].append(action)
        self.memory["log_probs"].append(log_prob.detach())
        self.memory["values"].append(value.detach())
        return action

    def store_reward(self, reward: float, done: bool) -> None:
        self.memory["rewards"].append(reward)
        self.memory["dones"].append(done)

    def _compute_returns(self) -> torch.Tensor:
        rewards = self.memory["rewards"]
        dones = self.memory["dones"]
        returns = []
        R = 0.0
        for r, done in zip(reversed(rewards), reversed(dones)):
            R = r + self.gamma * R * (1 - float(done))
            returns.insert(0, R)
        returns = torch.tensor(returns, dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        return returns

    def update(self, n_epochs: int = 4) -> Dict[str, float]:
        """PPO update step."""
        returns = self._compute_returns()
        states = torch.stack(self.memory["states"])
        actions = torch.tensor(self.memory["actions"])
        old_log_probs = torch.stack(self.memory["log_probs"])
        values = torch.stack(self.memory["values"])

        advantages = returns - values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        losses = {"policy": 0.0, "value": 0.0, "entropy": 0.0}
        for _ in range(n_epochs):
            probs, new_values = self.policy(states)
            dist = torch.distributions.Categorical(probs)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(new_values.squeeze(), returns)
            loss = policy_loss + 0.5 * value_loss - self.entropy_coeff * entropy

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()

            losses["policy"] += policy_loss.item()
            losses["value"] += value_loss.item()
            losses["entropy"] += entropy.item()

        for k in losses:
            losses[k] /= n_epochs

        # Clear memory
        for v in self.memory.values():
            v.clear()

        return losses
