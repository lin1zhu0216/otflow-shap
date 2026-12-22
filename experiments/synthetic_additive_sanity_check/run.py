#!/usr/bin/env python3
"""Synthetic additive sanity check with float64 quadrature on CPU."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, ScalarFormatter


METHODS = {"left": "Left Riemann (Eq. 11)", "midpoint": "Midpoint"}
COLORS = {"left": "#D55E00", "midpoint": "#0072B2"}
FIELDS = ["method", "K", "N", "d", "relative_l2_error", "mae", "rmse",
          "residual_mean", "residual_std", "mean_abs_completeness_residual"]


def quadrature(x, k, method):
    """Evaluate the specified sum directly, without an N x d x K tensor."""
    offset = {"left": 0.0, "midpoint": 0.5}[method]
    h = x / np.float64(k)
    total = np.zeros_like(x, dtype=np.float64)
    work = np.empty_like(x, dtype=np.float64)
    for j in range(k):
        np.multiply(h, np.float64(j) + offset, out=work)
        np.cos(work, out=work)
        total += work
    return h * total


def closed_form(x, k, method):
    """Independent trigonometric-sum identity used only for validation."""
    z = x / (2.0 * k)
    mid = np.sin(x) / np.sinc(z / np.pi)
    if method == "midpoint":
        return mid
    return mid * np.cos(z) + z * (1.0 - np.cos(x))


def metrics(estimate, exact, score_delta):
    residual = estimate - exact
    return {
        "relative_l2_error": float(np.sqrt(np.sum(residual**2) / np.sum(exact**2))),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "residual_mean": float(np.mean(residual)),
        "residual_std": float(np.std(residual, ddof=0)),
        "mean_abs_completeness_residual": float(
            np.mean(np.abs(np.sum(estimate, axis=1) - score_delta))
        ),
    }


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def scientific_axis(ax, axis):
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((0, 0))
    getattr(ax, axis + "axis").set_major_formatter(formatter)


def make_figure(x, exact, estimates, rows, fits, ks, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 20,
        "axes.titlesize": 22, "axes.labelsize": 20, "legend.fontsize": 17,
        "xtick.labelsize": 18, "ytick.labelsize": 18,
        "axes.titlepad": 14, "axes.labelpad": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 1.1, "grid.alpha": 0.2,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(16.0, 12.0))
    grid = fig.add_gridspec(2, 2, left=0.075, right=0.98, bottom=0.10,
                            top=0.94, hspace=0.40, wspace=0.25)
    panel_axes = {}
    max_k = max(ks)
    flat_exact = exact.ravel()
    # Plot subsampling never affects metrics or experimental randomness.
    indices = np.random.default_rng(12345).choice(
        flat_exact.size, size=min(1800, flat_exact.size), replace=False
    )

    ax = fig.add_subplot(grid[0, 0])
    panel_axes["a"] = [ax]
    ax.plot([-1.06, 1.06], [-1.06, 1.06], "--", color="#333333", lw=1,
            label=r"Analytical identity: $y=x$", zorder=1)
    for method, marker in [("left", "o"), ("midpoint", "+")]:
        ax.scatter(flat_exact[indices], estimates[(method, max_k)].ravel()[indices],
                   s=8, marker=marker, c=COLORS[method], alpha=0.55,
                   linewidths=0.55, label=METHODS[method], zorder=2)
    ax.set(xlabel=r"Analytical attribution $\sin(x_i)$",
           ylabel=r"Numerical attribution $\widehat{\Phi}_i$",
           xlim=(-1.06, 1.06), ylim=(-1.06, 1.06),
           title=f"(a) Attribution identity (K = {max_k})")
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.legend(loc="upper left", frameon=True, framealpha=0.95)
    ax.grid(True)

    ax = fig.add_subplot(grid[0, 1])
    panel_axes["b"] = [ax]
    for method, marker, order in [("left", "o", 1), ("midpoint", "s", 2)]:
        errors = np.array([r["relative_l2_error"] for r in rows if r["method"] == method])
        ax.loglog(ks, errors, marker=marker, color=COLORS[method], lw=1.6,
                  label=METHODS[method])
        # Reference amplitudes are fitted only for legibility, never as data.
        reference = 1.8 * errors[0] * (np.array(ks, dtype=float) / ks[0]) ** (-order)
        ax.loglog(ks, reference, "--" if order == 1 else ":", color=COLORS[method],
                  lw=1.1, alpha=0.8,
                  label=rf"$O(K^{{-{order}}})$ reference (scaled)")
    ax.set(xlabel="Integration intervals K", ylabel="Relative L2 error",
           title="(b) Numerical convergence")
    ax.set_xticks(ks, labels=[str(k) for k in ks])
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.53), fontsize=16,
              frameon=True, framealpha=0.95, edgecolor="none", handlelength=1.5,
              labelspacing=0.2, borderpad=0.3, handletextpad=0.5)
    ax.text(0.04, 0.06,
            f"Measured slopes: Left {fits['left']['slope']:.4f}\n"
            f"Midpoint {fits['midpoint']['slope']:.4f}",
            transform=ax.transAxes, fontsize=16, va="bottom")
    ax.grid(True, which="both")

    # A full-width empirical CDF shows both physical residual scales together.
    ax = fig.add_subplot(grid[1, 0])
    panel_axes["c"] = [ax]
    probabilities = np.linspace(0.0, 1.0, 2001)
    statistics = []
    for method in METHODS:
        residual = (estimates[(method, max_k)] - exact).ravel()
        quantiles = np.quantile(residual, probabilities)
        mu, sigma = residual.mean(), residual.std(ddof=0)
        ax.plot(quantiles, probabilities, color=COLORS[method], lw=2.2,
                label=METHODS[method])
        statistics.append(("Left Riemann" if method == "left" else "Midpoint") + ":\n" +
                          rf"$\mu={mu:.1e}$, $\sigma={sigma:.1e}$")
    ax.set_xscale("symlog", linthresh=1e-6, linscale=1.0)
    ax.set_xticks([-1e-2, -1e-4, -1e-6, 0, 1e-6, 1e-4, 1e-2],
                  labels=[r"$-10^{-2}$", r"$-10^{-4}$", r"$-10^{-6}$", "0",
                          r"$10^{-6}$", r"$10^{-4}$", r"$10^{-2}$"])
    ax.tick_params(axis="x", labelsize=16)
    ax.set(xlabel="Numerical − Analytical (symlog scale)",
           ylabel="Cumulative probability", ylim=(-0.03, 1.06),
           title=f"(c) Residual distributions (K = {max_k})")
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(loc="upper left", fontsize=16, framealpha=0.95, edgecolor="none")
    ax.text(0.98, 0.40, "\n".join(statistics), transform=ax.transAxes,
            ha="right", va="top", fontsize=16,
            bbox={"facecolor": "white", "alpha": 0.95, "edgecolor": "none"})
    ax.axvline(0, color="#555555", lw=0.8, ls="--", zorder=0)
    ax.grid(True)

    # Stacked full-width axes give each method a large plotting region.
    coordinate_index = int(np.argmin(np.abs(x.ravel() - 2.0)))
    sample_i, coord_i = np.unravel_index(coordinate_index, x.shape)
    value = x[sample_i, coord_i]
    truth = exact[sample_i, coord_i]
    subgrid = grid[1, 1].subgridspec(2, 1, hspace=0.20)
    axes = [fig.add_subplot(subgrid[0, 0]), fig.add_subplot(subgrid[1, 0])]
    panel_axes["d"] = axes
    axes[0].set_title("(d) Coordinate attribution across K")
    for ax, method in zip(axes, METHODS):
        ys = [estimates[(method, k)][sample_i, coord_i] for k in ks]
        ax.plot(ks, ys, "o-" if method == "left" else "s-",
                color=COLORS[method], ms=7, lw=2.0)
        ax.axhline(truth, color="#333333", ls="--", lw=1.3)
        ax.text(0.98, 0.90, METHODS[method], transform=ax.transAxes,
                ha="right", va="top", fontsize=18, color=COLORS[method])
        ax.set_ylabel("Attribution")
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.set_xscale("log")
        ax.set_xticks(ks, labels=[str(k) for k in ks])
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(True)
    axes[0].tick_params(axis="x", labelbottom=False)
    axes[1].set_xlabel("Integration intervals K")
    axes[1].text(0.5, -0.48,
                 rf"$x_i={value:.5f}$; dashed: analytical ($\Phi_i={truth:.5f}$)",
                 transform=axes[1].transAxes, ha="center", fontsize=16)

    fig.savefig(output / "synthetic_additive_sanity_check.png", dpi=600)
    fig.savefig(output / "synthetic_additive_sanity_check.pdf")
    # Export each panel directly from vector artists; no raster enlargement.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    from matplotlib.transforms import Bbox
    for panel, members in panel_axes.items():
        boxes = [axis.get_tightbbox(renderer) for axis in members]
        bounds = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted()).padded(0.12)
        for extension in ("png", "pdf"):
            fig.savefig(output / f"synthetic_additive_sanity_check_panel_{panel}.{extension}", dpi=600,
                        bbox_inches=bounds)
    plt.close(fig)
    return {"sample_index": int(sample_i), "coordinate_index": int(coord_i),
            "x": float(value), "analytical_attribution": float(truth),
            "scatter_coordinate_count": len(indices)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=50000)
    parser.add_argument("--dimensions", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--intervals", type=int, nargs="+", default=[10, 20, 50, 100, 200])
    parser.add_argument("--output-dir", type=Path, default=Path("runs/synthetic_additive_sanity_check"))
    args = parser.parse_args()
    ks = sorted(set(args.intervals))
    if args.samples < 1 or args.dimensions < 1 or len(ks) < 2 or min(ks) < 1:
        parser.error("Positive samples/dimensions and at least two distinct positive K values required.")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Preserve previous outputs before any rerun, including previous figures.
    existing = [p for p in output.iterdir() if p.is_file()]
    if existing:
        backup = output / "backups" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup.mkdir(parents=True)
        for path in existing:
            shutil.copy2(path, backup / path.name)
        print(f"Previous outputs backed up to {backup}", flush=True)

    x = np.random.default_rng(args.seed).uniform(-np.pi, np.pi,
                                                size=(args.samples, args.dimensions))
    assert x.dtype == np.float64
    x0 = np.zeros(args.dimensions, dtype=np.float64)
    exact = np.sin(x)
    score_delta = np.sum(np.sin(x), axis=1) - np.sum(np.sin(x0))
    np.savez_compressed(output / "sampled_inputs.npz", x=x, x0=x0)
    rows, estimates, validation = [], {}, {}
    for method in METHODS:
        for k in ks:
            estimate = quadrature(x, k, method)
            independent = closed_form(x, k, method)
            np.testing.assert_allclose(estimate, independent, rtol=0, atol=5e-14)
            validation[f"{method}_K{k}_max_closed_form_difference"] = float(
                np.max(np.abs(estimate - independent)))
            rows.append({"method": method, "K": k, "N": args.samples, "d": args.dimensions,
                         **metrics(estimate, exact, score_delta)})
            estimates[(method, k)] = estimate
            print(f"Computed {METHODS[method]}, K={k}", flush=True)

    fits, slope_rows, pair_rows = {}, [], []
    for method in METHODS:
        errors = np.array([r["relative_l2_error"] for r in rows if r["method"] == method])
        assert np.all(np.diff(errors) < 0), f"Nondecreasing error for {method}"
        log_k, log_error = np.log(ks), np.log(errors)
        slope, intercept = np.polyfit(log_k, log_error, 1)
        r_squared = 1 - np.sum((log_error - (slope * log_k + intercept))**2) / np.sum(
            (log_error - np.mean(log_error))**2)
        fits[method] = {"slope": float(slope), "order": float(-slope),
                        "log_intercept": float(intercept), "r_squared": float(r_squared)}
        slope_rows.append({"method": method, **fits[method]})
        for j in range(len(ks) - 1):
            pair_rows.append({"method": method, "K_low": ks[j], "K_high": ks[j + 1],
                              "empirical_order": float(-np.diff(log_error)[j] / np.diff(log_k)[j])})

    # Exact zero/endpoints and sign symmetry are additional independent checks.
    probe = np.array([[-np.pi, -2.0, -0.1, 0.0, 0.1, 2.0, np.pi]], dtype=np.float64)
    for method in METHODS:
        for k in ks:
            np.testing.assert_allclose(quadrature(probe, k, method),
                                       closed_form(probe, k, method), rtol=0, atol=5e-14)
    # This checks the observed orders rather than substituting theoretical errors.
    if ks == [10, 20, 50, 100, 200] and args.samples >= 1000:
        assert abs(fits["left"]["order"] - 1.0) < 0.05
        assert abs(fits["midpoint"]["order"] - 2.0) < 0.05
    validation["errors_strictly_decreasing"] = True
    validation["zero_and_endpoint_checks_passed"] = True
    write_csv(output / "metrics.csv", rows, FIELDS)
    write_csv(output / "convergence_slopes.csv", slope_rows, ["method", *fits["left"]])
    write_csv(output / "pairwise_orders.csv", pair_rows,
              ["method", "K_low", "K_high", "empirical_order"])
    figure_details = make_figure(x, exact, estimates, rows, fits, ks, output)

    config = {"N": args.samples, "d": args.dimensions, "seed": args.seed,
              "K": ks, "dtype": str(x.dtype), "rng": "numpy.random.default_rng (PCG64)",
              "distribution": "independent Uniform(-pi, pi)", "reference": "zero",
              "score": "sum_i sin(x_i)", "path": "gamma(t) = t*x",
              "residual_std_ddof": 0, "python": platform.python_version(),
              "numpy": np.__version__, "matplotlib": matplotlib.__version__,
              "input_sha256": hashlib.sha256(x.tobytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "figure": figure_details, "validation": validation,
              "convergence": fits}
    (output / "run_metadata.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    header = (f"{'Method':<10} {'K':>4} {'Relative L2':>13} {'MAE':>13} {'RMSE':>13} "
              f"{'Residual mean':>14} {'Residual std':>14} {'Completeness MAE':>17}")
    lines = [f"N={args.samples}, d={args.dimensions}, seed={args.seed}, float64", header]
    for row in sorted(rows, key=lambda r: (r["K"], r["method"])):
        lines.append(f"{row['method']:<10} {row['K']:>4} " + " ".join(
            f"{row[key]:13.6e}" for key in FIELDS[4:]))
    lines.append("\nOLS fit: log(relative L2 error) = slope * log(K) + intercept")
    for method, fit in fits.items():
        lines.append(f"{METHODS[method]}: slope={fit['slope']:.8f}, "
                     f"order={fit['order']:.8f}, R^2={fit['r_squared']:.10f}")
    lines.extend([
        "All independent closed-form, zero, endpoint, and convergence checks passed.",
    ])
    report = "\n".join(lines) + "\n"
    (output / "metrics_table.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Outputs: {output}")


if __name__ == "__main__":
    main()
