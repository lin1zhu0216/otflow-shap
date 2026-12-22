import numpy as np
import torch


def explain_function(x, lam=0.3):
    val = torch.sin(x).sum(dim=-1)
    d = x.shape[-1]
    for i in range(d):
        for j in range(i + 1, d):
            val = val + lam * x[..., i] * x[..., j]
    return val


def explain_function_grad(x, lam=0.3):
    d = x.shape[-1]
    g = torch.cos(x).clone()
    for i in range(d):
        cross = torch.zeros_like(x[..., i])
        for j in range(d):
            if j != i:
                cross = cross + x[..., j]
        g[..., i] = g[..., i] + lam * cross
    return g


def compute_knn_overlap(traj, knn_k=10):
    x_end = traj[-1]
    n = x_end.shape[0]
    steps = traj.shape[0] - 1

    dists_end = torch.cdist(x_end, x_end)
    _, nn_end = dists_end.topk(knn_k + 1, largest=False, dim=1)
    nn_end = nn_end[:, 1:]

    overlaps = {}
    for t_idx_frac in [0.0, 0.5]:
        t_idx = int(t_idx_frac * steps)
        x_t = traj[t_idx]
        dists_t = torch.cdist(x_t, x_t)
        _, nn_t = dists_t.topk(knn_k + 1, largest=False, dim=1)
        nn_t = nn_t[:, 1:]
        overlap_per_sample = []
        for i in range(n):
            s_end = set(nn_end[i].tolist())
            s_t = set(nn_t[i].tolist())
            overlap_per_sample.append(len(s_end & s_t) / knn_k)
        overlaps[f't={t_idx_frac:.1f}'] = float(np.mean(overlap_per_sample))
    return overlaps
