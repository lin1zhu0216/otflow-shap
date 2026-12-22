from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from core.paths import score
from skimage.metrics import structural_similarity
from scipy.stats import spearmanr


def norms(x):
    return x.flatten(1).norm(dim=1)


def action(path):
    steps = len(path) - 1
    return steps * path.diff(dim=0).flatten(2).square().sum((0, 2))


@torch.no_grad()
def path_metrics(engine, path):
    steps = len(path) - 1
    gps = path.diff(dim=0).flatten(2).norm(dim=2).sum(0) / norms(path[-1] - path[0]).clamp_min(1e-12)
    fce = sum(norms((y - x) * steps - engine.get_drift(x, k / steps)).square()
              for k, (x, y) in enumerate(zip(path, path[1:]))) / steps
    return gps, fce


@torch.no_grad()
def field_error(engine, reference, path):
    """Section 5.4. Evaluate both velocities at the candidate's path states."""
    diff = ref = 0.
    for k, x in enumerate(path[:-1]):
        t = k / (len(path) - 1)
        v = reference.get_drift(x, t)
        diff = diff + norms(engine.get_drift(x, t) - v).square()
        ref = ref + norms(v).square()
    return diff.sqrt() / (ref.sqrt() + 1e-12)


def normalize(m):
    lo = m.amin((-2, -1), keepdim=True)
    return (m - lo) / (m.amax((-2, -1), keepdim=True) - lo).clamp_min(1e-12)


def spatial_metrics(image, attr):
    """Appendix E.3–4. Forward differences with zero derivative on the outer edge."""
    def differences(x):
        return F.pad(x.diff(dim=-1), (0, 1)), F.pad(x.diff(dim=-2), (0, 0, 0, 1))

    dx, dy = differences(image)
    edge = (dx.square() + dy.square()).sum(1).sqrt()
    dx, dy = differences(normalize(attr.sum(1)))
    strength = dx.abs() + dy.abs()
    satv = (strength * torch.exp(-10 * edge)).sum((1, 2))
    eas = (strength * edge).sum((1, 2)) / (strength.sum((1, 2)) + 1e-12)
    return satv, eas


def stability(maps):
    """One image, three seeds. Normalized signed maps, SSIM with a 7x7 uniform window."""
    data = normalize(torch.stack(maps).sum(1)).cpu().double().numpy()
    if min(data.shape[-2:]) < 7:
        raise ValueError("SSIM requires images of at least 7x7")
    similarities, ranks = [], []
    for a, b in combinations(data, 2):
        similarities.append(structural_similarity(a, b, data_range=1.0))
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            raise ValueError("Rank correlation is undefined for a constant map")
        ranks.append(spearmanr(a.ravel(), b.ravel())[0])
    return dict(pixel_var=data.var(0).mean(), ssim=np.mean(similarities), rank=np.mean(ranks))


@torch.no_grad()
def perturbation(classifier, image, labels, attr, steps=20, magnitude=False):
    """Progressively replace whole RGB pixels. Higher insertion AUC is better."""
    from torchvision.transforms.functional import gaussian_blur

    rank = attr.sum(1).flatten(1)
    if magnitude:
        rank = rank.abs()
    order = rank.argsort(dim=1, descending=True)
    n = order.shape[1]
    sigma = min(5., (min(image.shape[-2:]) - 1) / 3)
    blurred = gaussian_blur(image, 2 * int(3 * sigma) + 1, sigma)
    black = torch.full_like(image, -1.)
    result = {}
    for key, start, end in (("del_black", image, black), ("del_blur", image, blurred),
                            ("insertion", black, image)):
        current = start.clone().contiguous()
        values = [score(classifier, current, labels)]
        for j in range(steps):
            indices = order[:, j*n//steps:(j+1)*n//steps].unsqueeze(1).expand(-1, image.size(1), -1)
            current.flatten(2).scatter_(2, indices, end.flatten(2).gather(2, indices))
            values.append(score(classifier, current, labels))
        result[key] = torch.trapz(torch.stack(values), dx=1 / steps, dim=0)
    return result
