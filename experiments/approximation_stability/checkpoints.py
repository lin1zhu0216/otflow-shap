"""Figure 5. Compare field and attribution errors with the final checkpoint."""
from collections import defaultdict

import numpy as np

from scipy.stats import pearsonr

from core import paths as p
from experiments import metrics


def convergence(samples, load, reference, checkpoints, steps, solver):
    if len(set(checkpoints)) < 2 or reference in checkpoints:
        raise ValueError("Use at least two earlier checkpoints and a separate reference")
    ref = load(reference)
    reference_attrs = {}
    for key, x, y in samples:
        path, _ = p.transport_path(ref, x, steps, solver)
        reference_attrs[key] = p.attribute(ref.classifier, path, y).cpu()
    rows = []
    for ckpt in checkpoints:
        engine = load(ckpt)
        for key, x, y in samples:
            path, _ = p.transport_path(engine, x, steps, solver)
            target = reference_attrs[key].to(x)
            attr = p.attribute(engine.classifier, path, y)
            rows.append(dict(sample=key, method=str(ckpt),
                             efield=metrics.field_error(engine, ref, path).item(),
                             rae=(metrics.norms(attr-target)/(metrics.norms(target)+1e-12)).item()))
        del engine
    return rows


def correlations(rows):
    def pearson(group):
        x, y = zip(*[(r["efield"], r["rae"]) for r in group])
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            return None
        return float(pearsonr(x, y)[0])
    groups = defaultdict(list)
    for row in rows:
        groups[row["sample"]].append(row)
    per_sample = {key: pearson(values) for key, values in groups.items()}
    defined = [x for x in per_sample.values() if x is not None]
    return dict(global_r=pearson(rows), per_sample=per_sample,
                median_r=float(np.median(defined)) if defined else None)
