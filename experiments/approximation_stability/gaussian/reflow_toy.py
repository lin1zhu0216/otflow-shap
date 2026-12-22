import torch
from experiments.approximation_stability.gaussian.rf_train_toy import ToyMLP, train_rf, generate_ode_trajectory


def generate_reflow_pairs(model, pair, n_pairs=10000, steps=100, device='cuda'):
    x0 = pair.sample_p0(n_pairs).to(device)
    traj = generate_ode_trajectory(model, x0, steps=steps, device=device)
    x1_hat = traj[-1].cpu()
    return x0.cpu(), x1_hat


def reflow_step(pair, model_prev, n_pairs=10000, n_iters=5000,
                batch_size=512, lr=1e-3, device='cuda', verbose=True):
    x0, x1_hat = generate_reflow_pairs(model_prev, pair, n_pairs, device=device)
    coupling_data = (x0, x1_hat)
    new_model = ToyMLP(pair.d)
    new_model, losses = train_rf(
        pair, new_model, n_iters=n_iters, batch_size=batch_size,
        lr=lr, device=device, coupling_data=coupling_data, verbose=verbose
    )
    return new_model, losses


def run_reflow(pair, K=3, n_pairs=10000, n_iters_1rf=5000, n_iters_reflow=5000,
               batch_size=512, lr=1e-3, device='cuda', verbose=True):
    if verbose:
        print("=== Training 1-RF ===")
    model_1rf, losses_1rf = train_rf(
        pair, n_iters=n_iters_1rf, batch_size=batch_size, lr=lr,
        device=device, verbose=verbose
    )
    models = [model_1rf]
    all_losses = [losses_1rf]

    for k in range(2, K + 1):
        if verbose:
            print(f"=== Reflow step {k} ===")
        model_k, losses_k = reflow_step(
            pair, models[-1], n_pairs=n_pairs, n_iters=n_iters_reflow,
            batch_size=batch_size, lr=lr, device=device, verbose=verbose
        )
        models.append(model_k)
        all_losses.append(losses_k)

    return models, all_losses
