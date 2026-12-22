"""OTFlow-SHAP, Algorithm 1. Each path contains K+1 states."""
import numpy as np
import torch
from scipy.integrate import solve_ivp


def _integrate(engine, initial, times, solver, *, endpoint_only=False):
    """Integrate on a time grid, optionally retaining only the final state."""
    if solver == "euler":
        x = initial
        states = [x]
        for a, b in zip(times, times[1:]):
            x = x + float(b - a) * engine.get_drift(x, float(a))
            if not endpoint_only:
                states.append(x)
        return x if endpoint_only else torch.stack(states)
    if solver != "rk45":
        raise ValueError(solver)

    def velocity(t, flat):
        x = torch.as_tensor(flat, device=initial.device, dtype=initial.dtype).view_as(initial)
        drift = engine.get_drift(x, float(t)).cpu().numpy().reshape(-1)
        if not np.isfinite(drift).all():
            raise ValueError(f"Nonfinite flow at t={t}")
        return drift

    sol = solve_ivp(velocity, (times[0], times[-1]), initial.cpu().numpy().reshape(-1),
                    t_eval=times[-1:] if endpoint_only else times, method="RK45", rtol=1e-5, atol=1e-5)
    if not sol.success:
        raise RuntimeError(sol.message)
    states = torch.as_tensor(sol.y.T.copy(), dtype=initial.dtype, device=initial.device)
    return states.reshape_as(initial) if endpoint_only else states.reshape(-1, *initial.shape)


@torch.no_grad()
def flow_baseline(engine, image, steps=50, solver="rk45"):
    """Invert each image from t=1 to t=0 without computing a forward trajectory."""
    if steps < 1:
        raise ValueError("steps must be positive")
    times = np.linspace(0., 1., steps + 1)[::-1]
    baseline = _integrate(engine, image, times, solver, endpoint_only=True)
    if not torch.isfinite(baseline).all():
        raise ValueError("Non-finite flow baseline")
    return baseline


@torch.no_grad()
def transport_path(engine, image, steps, solver="rk45"):
    """Use the same field in both directions. Keep the uncorrected endpoint for diagnostics."""
    z = flow_baseline(engine, image, steps, solver)
    path = _integrate(engine, z, np.linspace(0., 1., steps + 1), solver)
    if not torch.isfinite(path).all():
        raise ValueError("Non-finite flow trajectory")
    raw_end = path[-1].clone()
    path[-1].copy_(image)
    return path, raw_end


def linear_path(start, end, steps):
    t = torch.linspace(0., 1., steps + 1, device=end.device, dtype=end.dtype)
    return torch.lerp(start, end, t.reshape(-1, *([1] * end.ndim)))


def score(classifier, image, labels):
    return classifier(image).gather(1, labels[:, None]).squeeze(1)


@torch.enable_grad()
def gradient(classifier, x, labels):
    x = x.detach().requires_grad_(True)
    return torch.autograd.grad(score(classifier, x, labels).sum(), x)[0]


def attribute(classifier, path, labels, rule="left"):
    """Eq. 11 by default. Midpoint uses the segment midpoint."""
    total = torch.zeros_like(path[0])
    if rule not in ("left", "midpoint", "trapezoid"):
        raise ValueError(rule)
    if rule == "trapezoid":
        prev = gradient(classifier, path[0], labels)
    for x, y in zip(path, path[1:]):
        if rule == "trapezoid":
            cur = gradient(classifier, y, labels)
            g = (prev + cur) / 2
            prev = cur
        else:
            g = gradient(classifier, x if rule == "left" else (x + y) / 2, labels)
        total += g * (y - x)
    return total
