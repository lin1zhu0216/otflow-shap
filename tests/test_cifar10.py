"""Fast checks of release sampling, scoring and transport without external files."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cifar10.release import select
from core import paths
from core.field import RectifiedField
from experiments.benchmarks.cifar10 import deletion


class TestCIFAR(unittest.TestCase):
    def test_draw_before_confidence_filter_and_keep_wrong_predictions(self):
        data = np.zeros((10000, 32, 32, 3), dtype=np.uint8)
        draw = np.random.default_rng(42).permutation(len(data))[:500]
        data[draw[0]] = 255
        data[draw[1]] = 255
        labels = np.zeros(len(data), dtype=int)
        labels[draw[1]] = 1
        class Dataset:
            def __len__(self):
                return len(self.data)

        fake = Dataset()
        fake.data = data
        fake.targets = labels

        def classifier(x):
            z = (x[:, 0, 0, 0] + 1) * 2
            return torch.stack((z * 0, z), 1)
        with patch("cifar10.release.CIFAR10", return_value=fake) as dataset:
            images, predictions, indices = select(".", classifier, "cpu")
        dataset.assert_called_once_with(root=".", train=False, download=False)
        self.assertEqual(len(images), 2)
        # Preserve release batching. Correct predictions precede errors.
        np.testing.assert_array_equal(indices, draw[[1, 0]])
        self.assertEqual(predictions.tolist(), [1, 1])

    def test_black_and_blur_auc(self):
        x = torch.ones(1, 3, 32, 32)
        y = torch.tensor([0])
        def classifier(z):
            return z.mean((2, 3))
        scores = deletion(classifier, x, y, x)
        # Uniform white stays white under blur. Black deletion moves 1 to -1.
        torch.testing.assert_close(scores["del_blur"], torch.ones(1))
        self.assertLess(abs(float(scores["del_zero"])), 0.002)

    def test_flow_and_attribution_shapes(self):
        x = torch.zeros(2, 3, 8, 8)
        field = RectifiedField(lambda z, t: torch.ones_like(z))
        path, raw = paths.transport_path(field, x, 4)
        torch.testing.assert_close(raw, x)
        torch.testing.assert_close(path[0], x-1)
        self.assertEqual(tuple(path.shape), (5, *x.shape))
        attr = paths.attribute(lambda z: z.sum((2, 3)), path, torch.tensor([0, 2]))
        torch.testing.assert_close(attr.sum((1, 2, 3)), torch.tensor([64., 64.]))
