"""CPU-only tests. No data downloads, checkpoints, training or cached experiment results."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

import run_paper
from core import paths as p
from core.field import RectifiedField
from experiments import metrics


class Drift(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x, t):
        return self.value * (x + .4) + t.view(-1, 1, 1, 1) / 999.


class TestPaper(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.x = torch.rand(1, 3, 8, 8)
        self.y = torch.tensor([0])
        self.linear = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(192, 2)).eval()

    def test_linear_score_and_endpoint(self):
        engine = RectifiedField(Drift(.3), self.linear)
        for solver in ("rk45", "euler"):
            path, raw = p.transport_path(engine, self.x, 5, solver)
            self.assertTrue(torch.equal(path[-1], self.x))
            if solver == "euler":
                self.assertGreater((raw - self.x).abs().max().item(), 1e-4)
            expected = (self.x-path[0]) * self.linear[1].weight[0].reshape_as(self.x)
            for rule in ("left", "midpoint", "trapezoid"):
                attr = p.attribute(self.linear, path, self.y, rule)
                torch.testing.assert_close(attr, expected)
                delta = p.score(self.linear, self.x, self.y)-p.score(self.linear, path[0], self.y)
                torch.testing.assert_close(attr.sum(), delta[0])

    def test_otflow_shap_ig_version_without_forward_flow(self):
        for solver in ("rk45", "euler"):
            with self.subTest(solver=solver):
                field = RectifiedField(Drift(.3))
                path, _ = p.transport_path(field, self.x, 5, solver)
                with patch.object(p, "solve_ivp", wraps=p.solve_ivp) as solve, \
                     patch.object(field, "get_drift", wraps=field.get_drift) as drift:
                    baseline = p.flow_baseline(field, self.x, steps=5, solver=solver)
                    ig = p.linear_path(baseline, self.x, steps=10)
                    attr = p.attribute(self.linear, ig, self.y)
                if solver == "rk45":
                    self.assertEqual(solve.call_count, 1)
                    self.assertEqual(solve.call_args.args[1], (1., 0.))
                else:
                    self.assertEqual(drift.call_count, 5)
                torch.testing.assert_close(baseline, path[0])
                torch.testing.assert_close(ig[5], (path[0] + self.x) / 2)
                torch.testing.assert_close(ig[-1], self.x)
                expected = (self.x - path[0]) * self.linear[1].weight[0].reshape_as(self.x)
                torch.testing.assert_close(attr, expected)

    def test_metrics(self):
        z = torch.zeros_like(self.x)
        path = p.linear_path(z, self.x, 4)
        torch.testing.assert_close(metrics.action(path), metrics.norms(self.x).square())
        class Field:
            def __init__(self, v):
                self.v = v

            def get_drift(self, x, t):
                return self.v
        gps, fce = metrics.path_metrics(Field(self.x), path)
        torch.testing.assert_close(gps, torch.ones_like(gps))
        torch.testing.assert_close(fce, torch.zeros_like(fce))
        torch.testing.assert_close(metrics.field_error(Field(3*self.x), Field(self.x), path), torch.tensor([2.]))
        attr = z.clone()
        attr[:, 0, :, 4:] = 1.
        satv, eas = metrics.spatial_metrics(z, attr)
        self.assertAlmostEqual(float(satv), 8.)
        self.assertAlmostEqual(float(eas), 0.)
        _, eas = metrics.spatial_metrics(attr, attr)
        self.assertAlmostEqual(float(eas), 1.)
        m = metrics.stability([attr[0]]*3)
        self.assertAlmostEqual(m["ssim"], 1.)
        self.assertAlmostEqual(m["pixel_var"], 0.)

    def test_all_studies(self):
        class Diffusion:
            def invert(self, x, steps):
                return x * .2

            def generate_trajectory(self, z, steps):
                return list(p.linear_path(z, z * 5, steps))

        classifier = torch.nn.Sequential(torch.nn.Conv2d(3, 3, 1), torch.nn.ReLU(inplace=True), self.linear)
        samples = [(1, self.x, self.y), (3, self.x*.7, self.y)]
        def load(path):
            return RectifiedField(Drift(float(path.name) / 10), classifier)

        for name, dataset, count, rows in [("table1", "cub", 1, 4), ("table2", "cub", 6, 4),
                                            ("table3", "cifar", 1, 12), ("table5", "cifar", 1, 6),
                                            ("figure5", "cub", 4, 6)]:
            with self.subTest(study=name), TemporaryDirectory() as temp:
                out = Path(temp)/name
                args = run_paper.parse_args([name, "--dataset", dataset, "--data", temp,
                    "--classifier", "classifier", "--steps", "4", "--intervals", "2", "4",
                    "--flows", *[str(i+1) for i in range(count)], "--output", str(out),
                    "--ddim", "ddim", "--visualize", "1", "--device", "cpu"])
                run_paper.run(args, samples, load, Diffusion() if name == "table3" else None)
                with (out/"per_image.csv").open() as stream:
                    data = list(csv.DictReader(stream))
                self.assertEqual(len(data), rows)
                self.assertTrue((out/"summary.csv").exists())
                if name == "figure5":
                    self.assertTrue((out/"pearson.json").exists())
                if name == "table5":
                    expected = {"IG", "1-RF", "OTFlow-SHAP (IG version)"}
                    self.assertEqual({row["method"] for row in data}, expected)
                    with (out/"summary.csv").open() as stream:
                        self.assertEqual({row["method"] for row in csv.DictReader(stream)}, expected)
                if name == "table3":
                    self.assertEqual(len(set(r["method"] for r in data)), 6)

    def test_invalid_loads_are_not_ignored(self):
        def fail(_):
            raise FileNotFoundError("missing weights")
        with self.assertRaises(FileNotFoundError):
            run_paper.convergence([], fail, "ref", ["first", "second"], 2, "rk45")


if __name__ == "__main__":
    unittest.main()
