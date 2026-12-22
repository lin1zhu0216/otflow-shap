"""Table 2 and Figure 6. Compare action and attribution stability across flow seeds."""
from collections import defaultdict

import numpy as np

from core import paths as p
from experiments import metrics


def stability(samples, load, groups, steps, solver, visualize):
    rows = []
    for name, weights in groups.items():
        if len(weights) != 3 or len(set(weights)) != 3:
            raise ValueError("Provide three distinct seeds per group")
        maps, actions = defaultdict(list), defaultdict(list)
        for weight in weights:
            engine = load(weight)
            for key, x, y in samples:
                path, _ = p.transport_path(engine, x, steps, solver)
                attr = p.attribute(engine.classifier, path, y)
                maps[key].append(attr[0].cpu())
                actions[key].append(metrics.action(path).item())
            del engine
        for key, x, _ in samples:
            rows.append(dict(sample=key, method=name, action=np.mean(actions[key]),
                             **{f"action_{i+1}": v for i, v in enumerate(actions[key])},
                             **metrics.stability(maps[key])))
            visualize(key, name, x, {f"seed {i+1}": a[None] for i, a in enumerate(maps[key])})
    return rows
