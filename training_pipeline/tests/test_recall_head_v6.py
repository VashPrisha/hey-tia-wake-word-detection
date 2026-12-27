"""Numerical and acceptance-gate contracts for Recall Head V6; no training run."""
from __future__ import annotations

import copy
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from train_recall_head_v6 import acceptance_gates, loss_for_batch, loss_mask


class RecallHeadV6Tests(unittest.TestCase):
    def test_full_negative_coverage_preserves_row_mass(self):
        ends = torch.arange(16, 33) * 1280
        target, weight = loss_mask(torch.tensor([35000, -1]), ends, 1, 4.0)
        self.assertEqual(tuple(weight.shape), (2, 17))
        self.assertTrue(torch.all(weight[1] > 0))
        self.assertAlmostEqual(float(weight[1].sum()), 32.0, places=5)
        self.assertTrue(torch.all(weight[0, :-8] == 0))
        self.assertTrue(torch.all(target[1] == 0))

    def test_recall_regression_cannot_pass_for_confuser_gain(self):
        baseline = {
            "positive": {"rate": 0.99},
            "azure|positive": {"rate": 0.99},
            "livekit|positive": {"rate": 0.99},
            "new_samples|positive": {"rate": 0.99},
            "personal|positive": {"rate": 0.8},
            "additional_real|positive": {"rate": 0.9},
            "adversarial": {"rate": 0.3},
            "speech": {"rate": 0.01},
        }
        candidate = copy.deepcopy(baseline)
        candidate["positive"]["rate"] = 0.95
        candidate["adversarial"]["rate"] = 0.1
        reasons = acceptance_gates(baseline, candidate, baseline, baseline)
        self.assertIn("clean overall positive recall", reasons)

    def test_equal_recall_and_lower_confusers_is_eligible(self):
        baseline = {
            "positive": {"rate": 0.99},
            "azure|positive": {"rate": 0.99},
            "livekit|positive": {"rate": 0.99},
            "new_samples|positive": {"rate": 0.99},
            "personal|positive": {"rate": 0.8},
            "additional_real|positive": {"rate": 0.9},
            "adversarial": {"rate": 0.3},
            "speech": {"rate": 0.01},
        }
        candidate = copy.deepcopy(baseline)
        candidate["adversarial"]["rate"] = 0.2
        self.assertEqual(
            acceptance_gates(baseline, candidate, baseline, candidate), []
        )

    def test_microbatch_gradient_matches_whole_batch(self):
        class Encoder(torch.nn.Module):
            def forward(self, value):
                return value

            def frame_end_samples(self, count):
                return (np.arange(count) + 1) * 1280

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = Encoder()
                self.head = torch.nn.Linear(3, 17)

            def head_windows(self, value, last=None):
                return self.head(value)

        torch.manual_seed(17)
        whole = TinyModel()
        teacher = copy.deepcopy(whole)
        chunked = copy.deepcopy(whole)
        config = SimpleNamespace(
            n_pos=2,
            n_adv=2,
            neg_weight=(1.0, 4.0),
            steps=5000,
            kd_temp=2.0,
            kd_weight=1.0,
        )
        audio = torch.randn(8, 3)
        ends = torch.tensor([35000, 33000, -1, -1, -1, -1, -1, -1])
        whole_loss, _ = loss_for_batch(
            whole, teacher, audio, ends, config, 7, microbatch=8, backward=True
        )
        chunked_loss, _ = loss_for_batch(
            chunked, teacher, audio, ends, config, 7, microbatch=3, backward=True
        )
        torch.testing.assert_close(whole_loss, chunked_loss, atol=1e-6, rtol=1e-6)
        for first, second in zip(whole.parameters(), chunked.parameters()):
            torch.testing.assert_close(first.grad, second.grad, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
