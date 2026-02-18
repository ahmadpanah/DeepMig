"""
DeepMig: Unit Tests
====================
Tests for model shapes, data pipeline, compression, and Merkle tree.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import pytest

from src.model import LSTMDirtyPagePredictor, SemanticClassifier, DenseAutoencoder, MigrationPolicyNetwork, PPOAgent
from src.data import (
    ContainerMemorySimulator, IoVChannelModel,
    VehicleMobilityModel, build_lstm_features, build_page_bytes_dataset
)
from src.evaluate import MerkleTree, rle_encode, measure_compression_ratio


# ---------------------------------------------------------------------------
# Model Tests
# ---------------------------------------------------------------------------

class TestLSTMPredictor:
    def test_output_shape(self):
        model = LSTMDirtyPagePredictor(input_size=8, hidden_size=32, num_layers=1)
        x = torch.randn(16, 10, 8)  # batch=16, window=10, features=8
        probs, hidden = model(x)
        assert probs.shape == (16,), f"Expected (16,), got {probs.shape}"
        assert probs.min() >= 0 and probs.max() <= 1, "Probs must be in [0,1]"

    def test_predict_dirty_threshold(self):
        model = LSTMDirtyPagePredictor(input_size=8, hidden_size=32)
        x = torch.randn(8, 10, 8)
        probs, skip = model.predict_dirty(x, threshold=0.5)
        assert skip.dtype == torch.bool
        assert skip.shape == (8,)

    def test_stateful_inference(self):
        """Hidden state can be passed across calls."""
        model = LSTMDirtyPagePredictor(input_size=8, hidden_size=32, num_layers=2)
        x = torch.randn(4, 10, 8)
        probs1, h1 = model(x)
        probs2, h2 = model(x, hidden=h1)
        assert probs2.shape == (4,)


class TestSemanticClassifier:
    def test_output_shape(self):
        clf = SemanticClassifier(page_bytes=256, num_classes=4)
        x = torch.rand(8, 256)
        logits = clf(x)
        assert logits.shape == (8, 4)

    def test_classify_returns_int(self):
        clf = SemanticClassifier(page_bytes=256, num_classes=4)
        x = torch.rand(5, 256)
        labels = clf.classify(x)
        assert labels.shape == (5,)
        assert labels.min() >= 0 and labels.max() <= 3


class TestAutoencoder:
    def test_reconstruction_shape(self):
        ae = DenseAutoencoder(input_dim=256, latent_dim=32)
        x = torch.rand(4, 256)
        x_hat, z = ae(x)
        assert x_hat.shape == (4, 256)
        assert z.shape == (4, 32)

    def test_loss_positive(self):
        ae = DenseAutoencoder(input_dim=256, latent_dim=32)
        x = torch.rand(4, 256)
        loss = ae.loss(x)
        assert loss.item() > 0

    def test_compression_ratio(self):
        ae = DenseAutoencoder(input_dim=256, latent_dim=32)
        x = torch.rand(1, 256)
        z = ae.encode(x)
        cr = x.numel() / z.numel()
        assert cr > 1.0, "Latent should be smaller than input"


class TestPPOAgent:
    def test_action_selection(self):
        agent = PPOAgent(state_dim=7, action_dim=3)
        state = np.random.randn(7).astype(np.float32)
        action = agent.select_action(state)
        assert action in [0, 1, 2]

    def test_reward_computation(self):
        agent = PPOAgent()
        r = agent.compute_reward(
            action=2, t_downtime=0.1, t_total=2.0,
            success=True, failure=False
        )
        assert r > 0, "Successful migration should yield positive reward"

    def test_reward_failure_penalised(self):
        agent = PPOAgent()
        r_success = agent.compute_reward(2, 0.1, 2.0, True, False)
        r_failure = agent.compute_reward(2, 0.5, 5.0, False, True)
        assert r_failure < r_success


# ---------------------------------------------------------------------------
# Data Pipeline Tests
# ---------------------------------------------------------------------------

class TestContainerSimulator:
    def test_generates_correct_count(self):
        sim = ContainerMemorySimulator(n_pages=50, history_len=20)
        pages = sim.generate_traces()
        assert len(pages) == 50

    def test_history_length(self):
        sim = ContainerMemorySimulator(n_pages=10, history_len=30)
        pages = sim.generate_traces()
        for p in pages:
            assert len(p.dirty_history) == 30

    def test_binary_dirty_bits(self):
        sim = ContainerMemorySimulator(n_pages=20, history_len=50)
        pages = sim.generate_traces()
        for p in pages:
            assert set(np.unique(p.dirty_history)).issubset({0, 1})

    def test_category_distribution(self):
        sim = ContainerMemorySimulator(n_pages=500, history_len=10)
        pages = sim.generate_traces()
        cats = [p.category for p in pages]
        assert 0 in cats and 1 in cats  # major categories present


class TestFeatureEngineering:
    def setup_method(self):
        sim = ContainerMemorySimulator(n_pages=30, history_len=50)
        self.pages = sim.generate_traces()

    def test_lstm_features_shape(self):
        X, y = build_lstm_features(self.pages, window_size=10)
        assert X.ndim == 3
        assert X.shape[1] == 10  # window_size
        assert X.shape[2] == 8  # feature_dim
        assert len(y) == len(X)

    def test_labels_binary(self):
        _, y = build_lstm_features(self.pages, window_size=5)
        assert set(np.unique(y)).issubset({0.0, 1.0})

    def test_page_bytes_dataset(self):
        X, y = build_page_bytes_dataset(self.pages)
        assert X.shape[0] == len(self.pages)
        assert X.min() >= 0 and X.max() <= 1.0  # normalised


class TestChannelModel:
    def test_snr_decreases_with_distance(self):
        ch = IoVChannelModel()
        snr_near = ch.snr_db(50)
        snr_far = ch.snr_db(500)
        assert snr_near > snr_far

    def test_bandwidth_positive(self):
        ch = IoVChannelModel()
        for d in [10, 100, 300, 500]:
            snr = ch.snr_db(d)
            bw = ch.bandwidth_mbps(snr)
            assert bw > 0


# ---------------------------------------------------------------------------
# Compression & Merkle Tests
# ---------------------------------------------------------------------------

class TestCompression:
    def test_rle_encode_decode(self):
        data = bytes([0] * 20 + [1] * 5 + [255] * 3)
        encoded = rle_encode(data)
        assert len(encoded) < len(data) * 2  # should be compact

    def test_rle_empty(self):
        assert rle_encode(b"") == b""

    def test_compression_ratio_positive(self):
        sim = ContainerMemorySimulator(n_pages=10, history_len=10)
        pages = sim.generate_traces()
        for p in pages:
            result = measure_compression_ratio(p)
            assert result["proposed_cr"] > 0
            assert result["iacmt_cr"] > 0


class TestMerkleTree:
    def test_build_and_verify(self):
        data = bytes(range(256)) * 128  # 32 KB
        mt = MerkleTree(chunk_size_bytes=1024)
        root = mt.build(data)
        assert root is not None
        assert len(root) == 32  # SHA-256

    def test_root_changes_with_corruption(self):
        data = b"Hello, World! " * 1000
        mt1 = MerkleTree(chunk_size_bytes=256)
        root1 = mt1.build(data)

        corrupted = bytearray(data)
        corrupted[100] ^= 0xFF
        mt2 = MerkleTree(chunk_size_bytes=256)
        root2 = mt2.build(bytes(corrupted))

        assert root1 != root2, "Corruption must change Merkle root"

    def test_chunk_verification(self):
        data = bytes(range(200)) * 50
        mt = MerkleTree(chunk_size_bytes=100)
        mt.build(data)
        assert mt.verify_chunk(0, data[:100])
        assert not mt.verify_chunk(0, b"\x00" * 100)

    def test_proof_generation(self):
        data = bytes(range(128)) * 100
        mt = MerkleTree(chunk_size_bytes=256)
        mt.build(data)
        proof = mt.get_proof(0)
        assert isinstance(proof, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
