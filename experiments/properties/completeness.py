"""Table 1. Completeness residuals and uncorrected endpoint diagnostics."""
import torch

from core import paths as p
from experiments import metrics


@torch.no_grad()
def completeness(samples, engine, intervals, solver):
    rows = []
    for key, x, y in samples:
        for k in intervals:
            path, raw = p.transport_path(engine, x, k, solver)
            f = engine.classifier
            delta = p.score(f, x, y) - p.score(f, path[0], y)
            phi = p.attribute(f, path, y)
            error = phi.sum() - delta
            rows.append(dict(sample=key, method=str(k), mae=error.abs().item(),
                             abs_delta=delta.abs().item(), endpoint_l2=metrics.norms(raw-x).item(),
                             endpoint_score=(p.score(f, raw, y)-p.score(f, x, y)).abs().item()))
    return rows
