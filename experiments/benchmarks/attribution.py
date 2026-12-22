"""Optional full benchmark and endpoint ablation for Tables 3 and 5."""
import torch

from core import paths as p
from experiments import metrics


def guided_backprop(classifier, image, labels):
    # Positive upstream gradients only. ReLU itself filters negative activations.
    def guide(module, inputs, output):
        if output.requires_grad:
            output.register_hook(lambda grad: grad.clamp_min(0))
    relus = [mod for mod in classifier.modules() if isinstance(mod, torch.nn.ReLU)]
    if not relus:
        raise ValueError("Guided Backprop requires explicit ReLU modules")
    settings = [mod.inplace for mod in relus]
    handles = []
    try:
        for mod in relus:
            mod.inplace = False
            handles.append(mod.register_forward_hook(guide))
        return p.gradient(classifier, image, labels)
    finally:
        for mod, inplace in zip(relus, settings):
            mod.inplace = inplace
        for handle in handles:
            handle.remove()


def baselines(classifier, x, y, backgrounds, draws=30):
    smooth, shap = torch.zeros_like(x), torch.zeros_like(x)
    for _ in range(draws):
        smooth += p.gradient(classifier, x + .15 * (x.max()-x.min()) * torch.randn_like(x), y)
        z = backgrounds[torch.randint(len(backgrounds), ()).item()]
        point = torch.lerp(z, x, torch.rand((), device=x.device))
        shap += (x - z) * p.gradient(classifier, point, y)
    return {"SmoothGrad": smooth / draws, "GradientSHAP": shap / draws,
            "GuidedBackprop": guided_backprop(classifier, x, y)}


def benchmark(samples, engine, steps, solver, visualize, ddim=None, auc_steps=20):
    """Table 5 if no DDIM is supplied, otherwise Table 3."""
    f = engine.classifier
    rows = []
    backgrounds = [x for _, x, _ in samples]
    for key, x, y in samples:
        rf, raw = p.transport_path(engine, x, steps, solver)
        paths = {"1-RF": rf, "IG": p.linear_path(torch.full_like(x, -1), x, steps)}
        if ddim is None:
            paths["OTFlow-SHAP (IG version)"] = p.linear_path(rf[0], x, steps)
            maps = {}
        else:
            z = ddim.invert(x, steps=steps)
            diffusion = torch.stack(ddim.generate_trajectory(z, steps=steps)).to(x)
            if len(diffusion) != steps + 1:
                raise ValueError("Use a DDIM grid with K+1 states")
            diffusion[-1].copy_(x)
            paths["DDIM"] = diffusion
            maps = baselines(f, x, y, backgrounds)
        for name, path in paths.items():
            maps[name] = p.attribute(f, path, y)
        for name, attr in maps.items():
            if not torch.isfinite(attr).all():
                raise ValueError(f"Nonfinite attribution for {name} on {key}")
            values = metrics.perturbation(f, x, y, attr, steps=auc_steps)
            if ddim is not None:
                values["satv"], values["eas"] = metrics.spatial_metrics(x, attr)
                if name in paths:
                    values["gps"], values["fce"] = metrics.path_metrics(engine, paths[name])
            if name == "1-RF":
                values["raw_endpoint_l2"] = metrics.norms(raw - x)
            rows.append(dict(sample=key, method=name, **{k: v.item() for k, v in values.items()}))
        visualize(key, "maps", x, maps)
    return rows
