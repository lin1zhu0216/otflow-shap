"""Deletion Zero and Blur with the sampling and batching used for the HF model card."""
from contextlib import nullcontext
import csv

import torch
from torch import nn
from torchvision.transforms.functional import gaussian_blur

from core import paths
from core.field import RectifiedField


@torch.no_grad()
def deletion(classifier, image, target, attribution):
    rank = attribution.sum(1).flatten(1).argsort(dim=1, descending=True)
    scores = {}
    for name, bg in (("del_zero", -torch.ones_like(image)),
                     ("del_blur", gaussian_blur(image, 31, 5.0))):
        x = image.clone().contiguous()
        values = [classifier(x).gather(1, target[:, None]).squeeze(1)]
        for j in range(20):
            indices = rank[:, j * 1024 // 20:(j + 1) * 1024 // 20]
            indices = indices.unsqueeze(1).expand(-1, 3, -1)
            x.flatten(2).scatter_(2, indices, bg.flatten(2).gather(2, indices))
            values.append(classifier(x).gather(1, target[:, None]).squeeze(1))
        if not torch.equal(x, bg):
            raise RuntimeError("The deletion sequence did not reach its endpoint.")
        scores[name] = torch.trapezoid(torch.stack(values, dim=1), dx=0.05, dim=1)
    return scores


def evaluate(images, targets, indices, classifier, flow, output=None, score="logit"):
    if score not in ("logit", "probability"):
        raise ValueError(f"Unknown deletion score: {score}")
    # Attribution always targets the logit. Only the deletion scoring function changes.
    scorer = classifier if score == "logit" else nn.Sequential(classifier, nn.Softmax(dim=1)).eval()
    print(f"Deletion score: {score}")
    field = RectifiedField(flow)
    totals = {}
    stream = output.open("x", newline="") if output is not None else nullcontext()
    with stream as file:
        if file is not None:
            writer = csv.DictWriter(file, fieldnames=["dataset_index", "method", "del_zero", "del_blur"])
            writer.writeheader()
        for start in range(0, len(images), 10):
            x = images[start:start+10]
            y = targets[start:start+10]
            z_path, _ = paths.transport_path(field, x, 50)
            methods = {"Standard IG": paths.linear_path(-torch.ones_like(x), x, 50),
                       "OTFlow-SHAP": z_path}
            for name, path in methods.items():
                attr = paths.attribute(classifier, path, y, rule="left")
                scores = deletion(scorer, x, y, attr)
                if not all(torch.isfinite(v).all() for v in scores.values()):
                    raise ValueError("Nonfinite deletion AUC")
                for k, values in scores.items():
                    totals.setdefault(name, {}).setdefault(k, []).append(values.double().cpu())
                if file is not None:
                    for i in range(len(x)):
                        writer.writerow(dict(dataset_index=indices[start+i], method=name,
                                             **{k: v[i].item() for k, v in scores.items()}))
            if file is not None:
                file.flush()
            print(f"Evaluated {start + len(x)}/{len(images)} images", flush=True)
    for name, metrics in totals.items():
        print(name)
        for key, label in (("del_zero", "Deletion Zero"), ("del_blur", "Deletion Blur")):
            values = torch.cat(metrics[key])
            std = f"{values.std().item():.4f}" if len(values) > 1 else "n/a"
            print(f"  {label}  {values.mean().item():.4f} ± {std}  (n={len(values)})")
