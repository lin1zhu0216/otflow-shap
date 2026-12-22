"""Appendix F.2–3. Train toy flows using the original code and evaluate the paper formulas."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.approximation_stability.gaussian.attribution_eval import compute_knn_overlap, explain_function_grad
from experiments.approximation_stability.gaussian.ot_oracle import GaussianOTOracle
from experiments.approximation_stability.gaussian.plot_toy import plot_2d_trajectories, plot_density_evolution
from experiments.approximation_stability.gaussian.reflow_toy import run_reflow
from experiments.approximation_stability.gaussian.rf_train_toy import generate_ode_trajectory
from experiments.approximation_stability.gaussian.rf_train_toy import train_strong_1rf
from experiments.approximation_stability.gaussian.toy_distributions import make_2d_pair, make_nd_pair


def curvature(path):
    steps = len(path) - 1
    acceleration = path.diff(n=2, dim=0) * steps**2
    return acceleration.square().sum(-1).sum(0).mean().item() / steps


def attribution(path, lam):
    return (explain_function_grad(path[:-1], lam) * path.diff(dim=0)).sum(0)


@torch.no_grad()
def evaluate(oracle, models, x0, steps, lam, device):
    ideal = oracle.ode_trajectory(x0, steps)
    phi_ref = attribution(ideal, lam)
    w2 = oracle.W2sq
    results = {}
    for name, model in {"OT": None, **models}.items():
        if model is None:
            path = ideal
            gap = rfe = rae = 0.
        else:
            path = generate_ode_trajectory(model, x0, steps, device).cpu()
            action = path.diff(dim=0).square().sum((0, 2)).mean().item() * steps
            gap = (action - w2) / (w2 + 1e-12)
            # Both fields are evaluated at the same learned states, including k=0.
            numerator = torch.zeros(len(x0))
            denominator = torch.zeros_like(numerator)
            for k, x in enumerate(path[:-1]):
                t = k / steps
                target = oracle.velocity_at_xt(x, t)
                predicted = model(x.to(device), torch.full((len(x),), t, device=device)).cpu()
                numerator += (predicted - target).square().sum(-1)
                denominator += target.square().sum(-1)
            rfe = (numerator.sqrt() / (denominator.sqrt() + 1e-12)).mean().item()
            rae = ((attribution(path, lam) - phi_ref).norm(dim=-1)
                   / (phi_ref.norm(dim=-1) + 1e-12)).mean().item()
        overlap = compute_knn_overlap(path, knn_k=10)
        results[name] = dict(action_gap=gap, rfe=rfe, rae=rae, curvature=curvature(path),
                             knn_0=overlap["t=0.0"], knn_half=overlap["t=0.5"])
    return results


def plot_diagnostic(summary, output):
    fig, (scatter, bars) = plt.subplots(1, 2, figsize=(11, 4))
    for name, stats in summary.items():
        scatter.errorbar(stats["rfe"], stats["rae"], xerr=stats["rfe_std"],
                         yerr=stats["rae_std"], fmt="o", label=name)
    scatter.set(xlabel="Relative field error", ylabel="Relative attribution error")
    scatter.legend()
    idx = np.arange(len(summary))
    for offset, key, label in [(-.18, "knn_0", "t = 0"), (.18, "knn_half", "t = 0.5")]:
        bars.bar(idx + offset, [m[key] for m in summary.values()], width=.36, label=label)
    bars.set_xticks(idx, list(summary), rotation=15)
    bars.set(ylabel="10-nearest-neighbor overlap", ylim=(0, 1))
    bars.legend()
    fig.tight_layout()
    fig.savefig(output / "figure4.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, default=10)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--n-iters-strong", type=int, default=15000, help="0 disables strong 1-RF")
    parser.add_argument("--lam", type=float, default=.3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.samples <= 10 or args.seeds < 1 or args.steps < 2:
        parser.error("Use >10 samples, at least one seed and at least two intervals")
    args.output.mkdir(parents=True, exist_ok=False)
    pair = make_2d_pair() if args.dim == 2 else make_nd_pair(args.dim, args.seed)
    oracle = GaussianOTOracle(pair)
    runs = {}
    for i in range(args.seeds):
        seed = args.seed + 111*i
        np.random.seed(seed)
        torch.manual_seed(seed)
        x0 = pair.sample_p0(args.samples)
        flows, _ = run_reflow(pair, K=3, n_iters_1rf=args.iterations, n_iters_reflow=args.iterations,
                              n_pairs=5000, batch_size=512, device=args.device)
        models = {f"{i+1}-RF": m for i, m in enumerate(flows)}
        if args.dim == 2 and i == 0:
            plot_2d_trajectories(oracle, flows, pair, steps=args.steps, device=args.device,
                                 save_path=args.output/"figure3_paths.pdf")
            plot_density_evolution(oracle, flows, pair, steps=args.steps, device=args.device,
                                   save_path=args.output/"figure3_density.pdf")
        if args.n_iters_strong and args.dim > 2:
            models["strong 1-RF"] = train_strong_1rf(pair, args.device, args)
        runs[seed] = evaluate(oracle, models, x0, args.steps, args.lam, args.device)
    summary = {}
    for method, fields in runs[args.seed].items():
        summary[method] = {}
        for key in fields:
            values = [run[method][key] for run in runs.values()]
            summary[method][key] = float(np.mean(values))
            summary[method][key+"_std"] = float(np.std(values))
    record = dict(arguments=vars(args), W2_squared=oracle.W2sq, per_seed=runs, summary=summary)
    (args.output/"results.json").write_text(json.dumps(record, indent=2, default=str, allow_nan=False))
    if args.dim > 2:
        plot_diagnostic(summary, args.output)


if __name__ == "__main__":
    main()
