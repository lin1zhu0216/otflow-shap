import unittest

import torch

from experiments.approximation_stability.gaussian.ot_oracle import GaussianOTOracle
from experiments.approximation_stability.gaussian.run_paper_gaussian import curvature, evaluate
from experiments.approximation_stability.gaussian.toy_distributions import GaussianPair


class GaussianTest(unittest.TestCase):
    def test_constant_acceleration(self):
        for k in (4, 8):
            t = torch.linspace(0, 1, k + 1)
            path = t.square().view(-1, 1, 1)
            self.assertAlmostEqual(curvature(path), 4 * (k-1)/k)

    def test_reflow_can_reuse_teacher_pairs(self):
        from experiments.approximation_stability.gaussian.rf_train_toy import ToyMLP, train_rf
        from experiments.approximation_stability.gaussian.reflow_toy import generate_reflow_pairs
        from experiments.approximation_stability.gaussian.toy_distributions import make_2d_pair
        pair = make_2d_pair()
        teacher = ToyMLP(2, hidden=8, n_layers=1)
        pairs = generate_reflow_pairs(teacher, pair, n_pairs=12, steps=3, device="cpu")
        self.assertFalse(pairs[1].requires_grad)
        _, losses = train_rf(pair, ToyMLP(2, hidden=8, n_layers=1), n_iters=2,
                             batch_size=4, device="cpu", coupling_data=pairs, verbose=False)
        self.assertEqual(len(losses), 2)

    def test_translation(self):
        class Translation(torch.nn.Module):
            def __init__(self, speed):
                super().__init__()
                self.speed = speed

            def forward(self, x, t):
                return torch.tensor([self.speed, 0.]).expand_as(x)

        pair = GaussianPair(2, [0, 0], [[1, 0], [0, 1]], [1, 0], [[1, 0], [0, 1]])
        oracle = GaussianOTOracle(pair)
        x0 = torch.randn(24, 2, generator=torch.Generator().manual_seed(7))
        models = {"same": Translation(1.), "double": Translation(2.)}
        metrics = evaluate(oracle, models, x0, 4, .3, "cpu")
        self.assertAlmostEqual(metrics["same"]["action_gap"], 0., places=5)
        self.assertAlmostEqual(metrics["same"]["rfe"], 0., places=5)
        self.assertLess(metrics["same"]["rae"], 1e-4)
        self.assertAlmostEqual(metrics["double"]["rfe"], 1., places=5)
        self.assertAlmostEqual(metrics["double"]["action_gap"], 3., places=5)


if __name__ == "__main__":
    unittest.main()
