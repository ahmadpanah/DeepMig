"""
DeepMig: Data Generation & Preprocessing
=========================================
Synthetic IoV simulation environment:
  - SUMO-style vehicle mobility traces
  - Memory page dirty bit histories
  - V2I channel quality (Nakagami-m fading + Log-Distance path loss)
  - Heterogeneous container memory pages (sensor/LiDAR/code/generic)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class VehicleState:
    """Snapshot of a vehicle's position, velocity, and network conditions."""
    t: float
    position: np.ndarray          # (x, y) in metres
    velocity_kmh: float
    bw_mbps: float                # estimated V2I bandwidth
    snr_db: float
    serving_server_id: int


@dataclass
class MemoryPage:
    """A single memory page with its historical dirty-bit trace."""
    page_id: int
    category: int                 # 0=sensor, 1=lidar, 2=code, 3=generic
    dirty_history: np.ndarray     # shape (T,)  binary 0/1
    byte_data: Optional[np.ndarray] = None  # raw bytes for compression tests


# ---------------------------------------------------------------------------
# Channel & Mobility Simulation
# ---------------------------------------------------------------------------

class IoVChannelModel:
    """
    Stochastic V2I channel: Log-Distance Path Loss + Nakagami-m fading.

    BW(t) is determined by Shannon capacity on the resulting SNR.
    """

    def __init__(
        self,
        noise_power_dbm: float = -100.0,
        path_loss_exp: float = 3.5,
        nakagami_m: float = 2.0,
        tx_power_dbm: float = 23.0,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.noise_power_dbm = noise_power_dbm
        self.path_loss_exp = path_loss_exp
        self.nakagami_m = nakagami_m
        self.tx_power_dbm = tx_power_dbm
        self.rng = rng or np.random.default_rng(42)

    def path_loss_db(self, distance_m: float, ref_dist_m: float = 10.0) -> float:
        """Log-distance path loss model."""
        if distance_m < ref_dist_m:
            distance_m = ref_dist_m
        pl = 20 * np.log10(ref_dist_m) + 10 * self.path_loss_exp * np.log10(distance_m / ref_dist_m)
        return pl

    def nakagami_fading_db(self) -> float:
        """Nakagami-m power fading in dB."""
        # Power follows Gamma(m, 1/m) → convert to dB
        power = self.rng.gamma(shape=self.nakagami_m, scale=1.0 / self.nakagami_m)
        return 10 * np.log10(max(power, 1e-10))

    def snr_db(self, distance_m: float) -> float:
        rx_power = self.tx_power_dbm - self.path_loss_db(distance_m) + self.nakagami_fading_db()
        return rx_power - self.noise_power_dbm

    def bandwidth_mbps(self, snr_db: float, channel_bw_mhz: float = 10.0) -> float:
        """Shannon capacity: B·log2(1 + SNR_linear)."""
        snr_linear = 10 ** (snr_db / 10)
        capacity_mbps = channel_bw_mhz * np.log2(1 + snr_linear)
        # Cap at realistic 802.11p limits
        return float(np.clip(capacity_mbps, 0.5, 54.0))


class VehicleMobilityModel:
    """
    Krauss car-following model on a Manhattan grid.
    Vehicles forced across 3 edge server zones to trigger migrations.
    """

    def __init__(
        self,
        area_km: float = 2.0,
        velocity_min: float = 30.0,
        velocity_max: float = 100.0,
        dt: float = 0.1,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.area_m = area_km * 1000
        self.v_min = velocity_min / 3.6   # convert to m/s
        self.v_max = velocity_max / 3.6
        self.dt = dt
        self.rng = rng or np.random.default_rng(42)

        # 3 edge servers arranged to force boundary crossings
        self.server_positions = np.array([
            [0.33 * self.area_m, 0.5 * self.area_m],
            [0.67 * self.area_m, 0.5 * self.area_m],
            [0.5 * self.area_m,  0.8 * self.area_m],
        ])
        self.server_radii = np.full(3, 0.35 * self.area_m)

    def init_vehicle(self) -> Dict:
        """Initialise vehicle on the left edge heading right."""
        angle = self.rng.uniform(-np.pi / 6, np.pi / 6)
        speed = self.rng.uniform(self.v_min, self.v_max)
        return {
            "pos": np.array([0.0, self.area_m * 0.5], dtype=float),
            "vel": speed * np.array([np.cos(angle), np.sin(angle)]),
        }

    def step(self, state: Dict) -> Dict:
        """Advance vehicle by dt seconds with random acceleration."""
        acc = self.rng.uniform(-1.0, 1.0, size=2)
        new_vel = state["vel"] + acc * self.dt
        speed = np.linalg.norm(new_vel)
        speed = np.clip(speed, self.v_min, self.v_max)
        if speed > 0:
            new_vel = new_vel / np.linalg.norm(new_vel) * speed
        new_pos = state["pos"] + new_vel * self.dt
        # Reflect at boundaries
        for i in range(2):
            if new_pos[i] < 0 or new_pos[i] > self.area_m:
                new_vel[i] *= -1
                new_pos[i] = np.clip(new_pos[i], 0, self.area_m)
        return {"pos": new_pos, "vel": new_vel}

    def serving_server(self, pos: np.ndarray) -> int:
        """Return index of nearest edge server."""
        dists = np.linalg.norm(self.server_positions - pos, axis=1)
        return int(np.argmin(dists))


# ---------------------------------------------------------------------------
# Memory Trace Generator
# ---------------------------------------------------------------------------

class ContainerMemorySimulator:
    """
    Generates realistic heterogeneous dirty-page traces for an autonomous
    driving container (sensor data, LiDAR, executables, generic buffers).
    """

    CATEGORY_NAMES = ["sensor", "lidar", "code", "generic"]

    def __init__(
        self,
        n_pages: int = 512,
        history_len: int = 100,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.n_pages = n_pages
        self.history_len = history_len
        self.rng = rng or np.random.default_rng(42)

        # Assign categories with realistic proportions
        categories = self.rng.choice(
            [0, 1, 2, 3],
            size=n_pages,
            p=[0.4, 0.3, 0.2, 0.1],
        )
        self.categories = categories

        # Modification rate per category
        self._base_rates = {0: 0.6, 1: 0.3, 2: 0.05, 3: 0.15}

    def _dirty_prob(self, cat: int, t: int) -> float:
        """Category-dependent, time-varying dirty probability."""
        base = self._base_rates[cat]
        # Simulate bursty write activity in sensor/lidar pages
        if cat in (0, 1):
            burst = 0.4 * np.sin(2 * np.pi * t / 20) ** 2
            return min(0.99, base + burst)
        return base

    def generate_traces(self) -> List[MemoryPage]:
        """Generate dirty-bit history for all pages."""
        pages = []
        for pid in range(self.n_pages):
            cat = int(self.categories[pid])
            trace = np.zeros(self.history_len, dtype=np.int8)
            for t in range(self.history_len):
                p = self._dirty_prob(cat, t)
                trace[t] = int(self.rng.random() < p)

            # Generate synthetic byte content for compression experiments
            byte_data = self._generate_page_bytes(cat)

            pages.append(MemoryPage(
                page_id=pid,
                category=cat,
                dirty_history=trace,
                byte_data=byte_data,
            ))
        return pages

    def _generate_page_bytes(self, cat: int, page_bytes: int = 256) -> np.ndarray:
        """
        Create synthetic byte content matching the entropy of each category.
        """
        if cat == 0:  # Sparse sensor: mostly zeros with occasional values
            data = np.zeros(page_bytes, dtype=np.uint8)
            n_nonzero = self.rng.integers(5, 30)
            idx = self.rng.choice(page_bytes, n_nonzero, replace=False)
            data[idx] = self.rng.integers(1, 255, n_nonzero)
        elif cat == 1:  # Dense LiDAR: high entropy (near-uniform distribution)
            data = self.rng.integers(0, 256, page_bytes, dtype=np.uint8)
        elif cat == 2:  # Executable: mixed patterns with repeating opcodes
            opcodes = [0x48, 0x89, 0x55, 0x48, 0x83, 0xEC, 0x20, 0x90]
            data = np.array([opcodes[i % len(opcodes)] for i in range(page_bytes)], dtype=np.uint8)
            noise_idx = self.rng.choice(page_bytes, page_bytes // 4, replace=False)
            data[noise_idx] = self.rng.integers(0, 256, len(noise_idx))
        else:  # Generic: medium entropy
            data = self.rng.integers(0, 128, page_bytes, dtype=np.uint8)
        return data


# ---------------------------------------------------------------------------
# Feature Engineering for LSTM
# ---------------------------------------------------------------------------

def build_lstm_features(
    pages: List[MemoryPage],
    window_size: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct (X, y) dataset for LSTM dirty-page predictor.

    Each sample is a (window_size, feature_dim) window of page state history.
    The label is the dirty bit at the next timestep.

    Feature vector per timestep (8 dims):
        [dirty_bit, acc_freq_5, acc_freq_10, mod_intensity,
         is_sensor, is_lidar, is_code, is_generic]

    Returns
    -------
    X : np.ndarray  shape (N_samples, window_size, 8)
    y : np.ndarray  shape (N_samples,)  float32 labels
    """
    X_list, y_list = [], []
    for page in pages:
        H = len(page.dirty_history)
        for t in range(window_size, H - 1):
            window = page.dirty_history[t - window_size: t]
            label = float(page.dirty_history[t + 1])

            acc_freq_5 = window[-5:].mean()
            acc_freq_10 = window.mean()
            mod_intensity = float(window[-1])  # most recent state

            one_hot = np.zeros(4)
            one_hot[page.category] = 1.0

            feat = np.array([
                window[-1],   # current dirty bit
                acc_freq_5,
                acc_freq_10,
                mod_intensity,
                *one_hot,
            ], dtype=np.float32)

            # Each timestep: use same aggregated feature (simplified for speed)
            X_list.append(np.tile(feat, (window_size, 1)))
            y_list.append(label)

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


def build_page_bytes_dataset(
    pages: List[MemoryPage],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build dataset for semantic classifier.

    Returns
    -------
    X : np.ndarray  shape (N, page_bytes) normalised to [0,1]
    y : np.ndarray  shape (N,) int class labels
    """
    X = np.array([p.byte_data.astype(np.float32) / 255.0 for p in pages])
    y = np.array([p.category for p in pages], dtype=np.int64)
    return X, y


# ---------------------------------------------------------------------------
# Full Simulation Episode Generator
# ---------------------------------------------------------------------------

class IoVSimulator:
    """
    Runs a full vehicle migration episode and returns timestep-level data.

    Each timestep produces a DRL state vector:
      [BW_norm, SNR_norm, velocity_norm, queue_len_norm,
       dirty_pages_rem_norm, elapsed_norm, pred_active_ratio]
    """

    STATE_DIM = 7

    def __init__(
        self,
        n_pages: int = 512,
        max_steps: int = 200,
        dt: float = 0.1,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.n_pages = n_pages
        self.max_steps = max_steps
        self.dt = dt
        self.rng = rng or np.random.default_rng(42)

        self.channel = IoVChannelModel(rng=self.rng)
        self.mobility = VehicleMobilityModel(rng=self.rng)
        self.mem_sim = ContainerMemorySimulator(n_pages=n_pages, rng=self.rng)

        self.reset()

    def reset(self) -> np.ndarray:
        self._vehicle = self.mobility.init_vehicle()
        self._pages = self.mem_sim.generate_traces()
        self._dirty_remaining = n = sum(
            1 for p in self._pages if p.dirty_history[-1] == 1
        )
        self._step_count = 0
        self._elapsed = 0.0
        self._pred_active_ratio = 0.5   # placeholder
        self._done = False
        self._success = False
        return self._get_state()

    def _get_state(self) -> np.ndarray:
        pos = self._vehicle["pos"]
        speed_ms = np.linalg.norm(self._vehicle["vel"])
        nearest_server = self.mobility.serving_server(pos)
        dist = np.linalg.norm(pos - self.mobility.server_positions[nearest_server])

        snr = self.channel.snr_db(max(dist, 1.0))
        bw = self.channel.bandwidth_mbps(snr)

        # Normalised state vector
        state = np.array([
            bw / 54.0,                                   # BW_norm
            np.clip((snr + 10) / 50.0, 0.0, 1.0),       # SNR_norm
            speed_ms / (100 / 3.6),                      # velocity_norm
            min(self._dirty_remaining / self.n_pages, 1.0),  # queue approx
            min(self._dirty_remaining / self.n_pages, 1.0),  # dirty_pages_rem_norm
            min(self._elapsed / 10.0, 1.0),              # elapsed_norm
            self._pred_active_ratio,                     # pred_active_ratio
        ], dtype=np.float32)
        return state

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Advance simulation by one dt step.

        Parameters
        ----------
        action : int  0=Wait, 1=Continue, 2=Stop-and-Copy

        Returns
        -------
        next_state, reward, done, info
        """
        self._vehicle = self.mobility.step(self._vehicle)
        self._step_count += 1
        self._elapsed += self.dt
        speed_kmh = np.linalg.norm(self._vehicle["vel"]) * 3.6

        # Simulate dirty page evolution
        if action == 1:  # Continue precopy: reduce dirty pages by ~20%
            reduction = max(1, int(self._dirty_remaining * 0.2))
            self._dirty_remaining = max(0, self._dirty_remaining - reduction)
            t_down, t_total = 0.0, self.dt * self._step_count
            success, failure = False, False

        elif action == 2:  # Stop-and-Copy
            snr = self._get_state()[1] * 50 - 10  # unnorm
            failure_prob = max(0.0, (speed_kmh - 40) / 200)
            failure = bool(self.rng.random() < failure_prob)
            if failure:
                t_down = 0.5
                t_total = self._elapsed + t_down
                success = False
                self._done = True
            else:
                t_down = self._dirty_remaining * 0.001  # 1ms per dirty page
                t_total = self._elapsed + t_down
                success = True
                self._success = True
                self._done = True

        else:  # Wait
            t_down, t_total = 0.0, self.dt * self._step_count
            success, failure = False, False

        if self._step_count >= self.max_steps:
            self._done = True
            failure = not self._success

        # Compute reward
        reward = (
            -1.0 * t_down
            - 0.5 * t_total
            + 10.0 * float(success)
            - 0.1 * float(action == 1)
            - 20.0 * float(failure)
        )

        next_state = self._get_state()
        info = {
            "success": success,
            "failure": failure,
            "t_downtime_ms": t_down * 1000,
            "t_total_s": t_total,
            "speed_kmh": speed_kmh,
            "dirty_remaining": self._dirty_remaining,
        }
        return next_state, reward, self._done, info
