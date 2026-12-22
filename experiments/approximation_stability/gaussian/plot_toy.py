import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.colors import LinearSegmentedColormap
import torch


def _confidence_ellipse(mu, Sigma, ax, n_std=2, **kwargs):
    vals, vecs = np.linalg.eigh(Sigma)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    w, h = 2 * n_std * np.sqrt(vals)
    ell = Ellipse(xy=mu, width=w, height=h, angle=angle, **kwargs)
    ax.add_patch(ell)


def plot_2d_trajectories(oracle, models, pair, n_traj=30, steps=100,
                         save_path='figures/trajectories_2d.pdf', device='cuda'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    from experiments.approximation_stability.gaussian.rf_train_toy import generate_ode_trajectory

    x0 = pair.sample_p0(n_traj)
    ot_traj = oracle.ode_trajectory(x0, steps=steps).numpy()

    n_models = len(models)
    fig, axes = plt.subplots(1, n_models + 1, figsize=(5 * (n_models + 1), 5))
    if n_models == 0:
        axes = [axes]

    colors_rf = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6']
    titles = ['OT Oracle'] + [f'{k+1}-RF' for k in range(n_models)]

    for ax_idx, ax in enumerate(axes):
        _confidence_ellipse(pair.mu0, pair.Sigma0, ax, n_std=2,
                           facecolor='#3498db', alpha=0.15, edgecolor='#3498db')
        _confidence_ellipse(pair.mu1, pair.Sigma1, ax, n_std=2,
                           facecolor='#e74c3c', alpha=0.15, edgecolor='#e74c3c')

        if ax_idx == 0:
            for i in range(n_traj):
                ax.plot(ot_traj[:, i, 0], ot_traj[:, i, 1], 'k-', alpha=0.4, linewidth=0.8)
                ax.plot(ot_traj[0, i, 0], ot_traj[0, i, 1], 'bo', markersize=3)
                ax.plot(ot_traj[-1, i, 0], ot_traj[-1, i, 1], 'ro', markersize=3)
        else:
            model = models[ax_idx - 1]
            rf_traj = generate_ode_trajectory(model, x0, steps=steps, device=device).cpu().numpy()
            c = colors_rf[(ax_idx - 1) % len(colors_rf)]
            for i in range(n_traj):
                ax.plot(rf_traj[:, i, 0], rf_traj[:, i, 1], color=c, alpha=0.4, linewidth=0.8)
                ax.plot(rf_traj[0, i, 0], rf_traj[0, i, 1], 'bo', markersize=3)
                ax.plot(rf_traj[-1, i, 0], rf_traj[-1, i, 1], 'ro', markersize=3)

        ax.set_title(titles[ax_idx], fontsize=14)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=1200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_density_evolution(oracle, models, pair, n_samples=10000, steps=100,
                           num_marginals=5, save_path='figures/density_evolution.pdf',
                           device='cuda'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    from experiments.approximation_stability.gaussian.rf_train_toy import generate_ode_trajectory

    ts = np.linspace(0.0, 1.0, num_marginals)
    n_rows = 1 + len(models)
    fig, axes = plt.subplots(n_rows, num_marginals,
                             figsize=(4 * num_marginals, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    x0 = pair.sample_p0(n_samples)
    ot_traj = oracle.ode_trajectory(x0, steps=steps)

    all_pts = []
    all_pts.append(ot_traj.numpy())
    for model in models:
        rf_traj = generate_ode_trajectory(model, x0, steps=steps, device=device).cpu().numpy()
        all_pts.append(rf_traj)

    all_concat = np.concatenate([a.reshape(-1, 2) for a in all_pts], axis=0)
    pad = 1.0
    x_min, x_max = all_concat[:, 0].min() - pad, all_concat[:, 0].max() + pad
    y_min, y_max = all_concat[:, 1].min() - pad, all_concat[:, 1].max() + pad

    row_labels = ['OT Oracle'] + [f'{k+1}-RF' for k in range(len(models))]

    for row_idx, traj_data in enumerate(all_pts):
        for col_idx, t_val in enumerate(ts):
            ax = axes[row_idx, col_idx]
            step_idx = int(t_val * steps)
            step_idx = min(step_idx, traj_data.shape[0] - 1)
            pts = traj_data[step_idx]

            ax.hist2d(pts[:, 0], pts[:, 1], bins=80,
                     range=[[x_min, x_max], [y_min, y_max]],
                     cmap='viridis', density=True)
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])

            if row_idx == 0:
                ax.set_title(f'$t={t_val:.2f}$', fontsize=14)
            if col_idx == 0:
                ax.set_ylabel(row_labels[row_idx], fontsize=13)

    plt.suptitle('Marginal Density Evolution: OT vs RF', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=1200, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")
