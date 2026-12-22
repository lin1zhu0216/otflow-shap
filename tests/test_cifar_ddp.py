"""Lightweight checks for the four-rank CIFAR-10 trainer. No dataset or CUDA required."""
import csv
from contextlib import redirect_stderr
from io import StringIO
from itertools import islice
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from training.flow.cifar_reports import History, PREVIEWS, SNAPSHOTS, draw, frechet
from training.flow.train_cifar_ddp import BATCH, LOCAL, STEPS, WORLD, get_config, parse_args, rank_batches


class TestCifarDDP(unittest.TestCase):
    def test_training_schedule(self):
        args = ["--data", "data", "--output", "runs/cifar-ddp"]
        self.assertEqual((WORLD, LOCAL, BATCH, STEPS), (4, 128, 512, 100000))
        self.assertEqual(parse_args(args).until, STEPS)
        self.assertEqual(parse_args(args + ["--until", "50000"]).until, 50000)
        for invalid in ("0", "100001"):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(args + ["--until", invalid])
        cfg = get_config()
        self.assertEqual((cfg.training.n_iters, cfg.training.batch_size), (STEPS, BATCH))
        self.assertEqual(SNAPSHOTS, {10000, 50000, STEPS})
        self.assertTrue(SNAPSHOTS < PREVIEWS)
        self.assertEqual(max(PREVIEWS), STEPS)

    def test_partition_and_resume(self):
        per_epoch = 50000 // BATCH
        shards = [torch.stack(list(islice(rank_batches(50000, r, 0, "cpu"), per_epoch+2)))
                  for r in range(WORLD)]
        epoch = torch.cat(shards, dim=1)[:per_epoch]
        self.assertEqual(tuple(epoch.shape), (97, 512))
        self.assertEqual(epoch.unique().numel(), 97 * 512)
        for rank, shard in enumerate(shards):
            for start in [30, per_epoch-1, per_epoch]:
                stream = rank_batches(50000, rank, start, "cpu")
                self.assertTrue(torch.equal(torch.stack(list(islice(stream, 2))), shard[start:start+2]))

    def test_resume_log(self):
        with tempfile.TemporaryDirectory() as path:
            out = Path(path)
            h = History(out, {}, 0)
            h.log(10, [1.] * 10, 512, False)
            h.log(20, [2.] * 10, 512, False)
            h.log(30, [3.] * 10, 512, True)
            h.log(40, [9.] * 10, 512, False)
            h = History(out, {}, 30)
            h.log(40, [4.] * 10, 512, True)
            with (out/"loss.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([int(row["step"]) for row in rows], list(range(1, 41)))
            self.assertEqual([float(row["loss"]) for row in rows], h.losses)
            with (out/"metrics.csv").open() as f:
                self.assertEqual([float(r["mean_loss"]) for r in csv.DictReader(f)], [1., 2., 3., 4.])
            summary = (out/"REPORT.md").read_text()
            self.assertIn("| 40 | 2.500000 |", summary)
            self.assertIn("40 / 100,000", summary)
            self.assertGreater((out/"curves.png").stat().st_size, 1000)
            with self.assertRaises(ValueError):
                h.log(41, [float("nan")], 512, False)

    def test_distance(self):
        real = np.zeros(2), np.array([[2., 1.], [1., 3.]])
        fake = np.ones(2), np.diag([4., 1.])
        # For a 2x2 product, the squared trace of its square root is
        # tr(AB) + 2 sqrt(det(A) det(B)).
        self.assertAlmostEqual(frechet(real, fake), 12-2*np.sqrt(11+2*np.sqrt(20)), places=5)
        self.assertEqual(frechet(real, fake), frechet(fake, real))
        self.assertEqual(frechet(real, real), 0.)

    def test_sampling(self):
        times = []

        def velocity(x, t):
            times.append(t[0].item())
            return torch.ones_like(x)

        result = draw(velocity, torch.full((2, 3, 32, 32), -.999))
        self.assertEqual(len(times), 50)
        self.assertAlmostEqual(times[0], .999, places=5)
        self.assertAlmostEqual(times[-1], 999., places=4)
        self.assertLessEqual((result.float() - 127.5).abs().max().item(), .5)


if __name__ == "__main__":
    unittest.main()
