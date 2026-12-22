"""CPU checks for time conditioning and resumable training. No dataset needed."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from training.flow.rf_inference import VelocityField
from training.flow.train_1rf import CachedBatches, EpochOrder
from training.flow.plot_1rf import make_charts, read_history


class MockFlow(torch.nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.embedding_type = embedding
        self.config = SimpleNamespace(data=SimpleNamespace(image_size=4))

    def forward(self, x, code):
        return code.reshape(-1, 1, 1, 1).expand_as(x)


class TestRelease(unittest.TestCase):
    def test_time_conventions(self):
        x = torch.zeros(2, 3, 4, 4)
        t = torch.tensor([0., 1.])
        for kind in ("positional", "fourier"):
            field = VelocityField(MockFlow(kind))
            expected = 999 * t if kind == "positional" else 0.999 * (999 * (0.001 + 0.999*t))
            torch.testing.assert_close(field(x, t)[:, 0, 0, 0], expected)
            torch.testing.assert_close(field(x, 0.5), field(x, torch.full((2,), 0.5)))
            with self.assertRaises(ValueError):
                field(x[..., :2], 0.5)

    def test_cached_shuffle_and_restart(self):
        images = torch.arange(19, dtype=torch.uint8).reshape(19, 1, 1, 1).expand(19, 3, 2, 2)
        dataset = torch.utils.data.TensorDataset(images, torch.arange(19))

        def stream(step):
            return iter(CachedBatches(dataset, 2, 8, 42, step, 0))

        source = stream(0)
        batches = [next(source)[0] for _ in range(13)]
        indices = torch.cat(batches)[:, 0, 0, 0].tolist()
        for start in range(0, 19*5, 19):
            self.assertEqual(sorted(indices[start:start+19]), list(range(19)))
        for start in (2, 3, 7, 11):
            other = stream(start)
            for batch in batches[start:]:
                torch.testing.assert_close(batch, next(other)[0])

    def test_metric_formats_and_restart(self):
        with TemporaryDirectory() as dirname:
            folder = Path(dirname)
            log = folder / "metrics.jsonl"
            log.write_text(
                '{"step":1,"mean_loss":1.1,"seconds_per_step":0.5}\n'
                '{"step":3,"mean_loss":1.3,"images_per_second":10}\n'
                '{"step":2,"mean_loss":0.9,"images_per_second":12}\n'
                '{"step":3,"mean_loss":0.8,"images_per_second":11}\n'
            )
            rows = read_history(log, 8)
            self.assertEqual(rows, [(1, 1.1, 16.), (2, 0.9, 12.), (3, 0.8, 11.)])
            self.assertEqual(read_history(log, 8, 2), rows[:2])
            info = dict(dataset="cifar10", seed=42, batch_size=8, steps=100)
            make_charts(folder, info, rows)
            self.assertEqual((folder/"metrics.csv").read_text().splitlines()[-1], "3,0.8,11.0")
            self.assertTrue((folder/"curves.png").read_bytes().startswith(b"\x89PNG"))

    def test_resume_mid_epoch(self):
        for count, batch in ((50000, 128), (5994, 64), (24183, 16)):
            source = EpochOrder(count, batch, 42, 0)
            list(source)
            expected = list(source)
            resumed = EpochOrder(count, batch, 42, count // batch + 5)
            self.assertEqual(list(resumed), expected[5*batch:])
            self.assertEqual(list(resumed), list(source))


if __name__ == "__main__":
    unittest.main()
