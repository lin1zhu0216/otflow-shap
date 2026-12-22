import torch
import torch.nn as nn
import math


class ToyMLP(nn.Module):
    def __init__(self, d, hidden=256, n_layers=4):
        super().__init__()
        layers = [nn.Linear(d + 1, hidden), nn.SiLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers.append(nn.Linear(hidden, d))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        if t.dim() == 0:
            t = t.expand(x.shape[0])
        inp = torch.cat([x, t.unsqueeze(-1)], dim=-1)
        return self.net(inp)


def train_rf(pair, model=None, n_iters=5000, batch_size=512, lr=1e-3,
             device='cuda', coupling_data=None, verbose=True):
    if model is None:
        model = ToyMLP(pair.d)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_iters)
    losses = []

    for it in range(n_iters):
        if coupling_data is not None:
            idx = torch.randint(0, coupling_data[0].shape[0], (batch_size,))
            x0 = coupling_data[0][idx].to(device)
            x1 = coupling_data[1][idx].to(device)
        else:
            x0 = pair.sample_p0(batch_size).to(device)
            x1 = pair.sample_p1(batch_size).to(device)

        t = torch.rand(batch_size, device=device)
        t_expand = t.unsqueeze(-1)
        x_t = t_expand * x1 + (1 - t_expand) * x0
        target = x1 - x0

        pred = model(x_t, t)
        loss = torch.mean((pred - target) ** 2)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        if verbose and (it + 1) % 1000 == 0:
            print(f"  iter {it+1}/{n_iters}, loss={loss.item():.6f}")

    model.eval()
    return model, losses


@torch.no_grad()
def generate_ode_trajectory(model, x0, steps=100, device='cuda'):
    model.eval()
    x0 = x0.to(device)
    dt = 1.0 / steps
    traj = [x0.clone()]
    x = x0.clone()
    for i in range(steps):
        t_val = i / steps
        t = torch.full((x.shape[0],), t_val, device=device)
        v = model(x, t)
        x = x + v * dt
        traj.append(x.clone())
    return torch.stack(traj, dim=0)


def train_strong_1rf(pair, device, args):
    model = ToyMLP(pair.d, hidden=384, n_layers=5)
    model, losses = train_rf(pair, model, n_iters=args.n_iters_strong,
                             batch_size=1024, lr=5e-4, device=device)
    return model
