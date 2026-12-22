import torch
import numpy as np
from scipy.linalg import sqrtm as scipy_sqrtm, inv as scipy_inv


class GaussianOTOracle:
    def __init__(self, pair):
        S0 = pair.Sigma0
        S1 = pair.Sigma1
        S0_half = scipy_sqrtm(S0)
        S0_inv_half = scipy_inv(S0_half)
        inner = S0_half @ S1 @ S0_half
        inner_half = scipy_sqrtm(inner)
        A = S0_inv_half @ inner_half @ S0_inv_half
        self.A = torch.tensor(np.real(A), dtype=torch.float32)
        self.mu0 = torch.tensor(pair.mu0, dtype=torch.float32)
        self.mu1 = torch.tensor(pair.mu1, dtype=torch.float32)
        self.W2sq = pair.W2_squared()
        self.d = pair.d

    def transport_map(self, x0):
        return self.mu1 + (x0 - self.mu0) @ self.A.T

    def velocity(self, x0):
        return self.transport_map(x0) - x0

    def ode_trajectory(self, x0, steps=100):
        v = self.velocity(x0)
        ts = torch.linspace(0, 1, steps + 1).unsqueeze(-1)
        if x0.dim() == 1:
            x0 = x0.unsqueeze(0)
            v = v.unsqueeze(0)
        traj = x0.unsqueeze(0) + ts.unsqueeze(1) * v.unsqueeze(0)
        return traj

    def velocity_at_xt(self, x_t, t):
        if isinstance(t, (int, float)):
            t = torch.tensor(t, dtype=torch.float32)
        A = self.A.to(x_t.device)
        mu0 = self.mu0.to(x_t.device)
        mu1 = self.mu1.to(x_t.device)
        AmI = A - torch.eye(self.d, device=x_t.device)
        v_const = mu1 - mu0
        det = torch.eye(self.d, device=x_t.device) + t.view(-1, 1, 1) * AmI.unsqueeze(0) if t.dim() > 0 else (torch.eye(self.d, device=x_t.device) + t * AmI)
        if t.dim() == 0 or (t.dim() == 1 and t.shape[0] == 1):
            t_scalar = t.item() if isinstance(t, torch.Tensor) else t
            M = torch.eye(self.d, device=x_t.device) + t_scalar * AmI
            M_inv = torch.inverse(M)
            x0_recovered = mu0 + (x_t - mu0 - t_scalar * v_const) @ M_inv.T
            return self.velocity(x0_recovered)
        else:
            results = []
            for i in range(x_t.shape[0]):
                ti = t[i].item()
                M = torch.eye(self.d, device=x_t.device) + ti * AmI
                M_inv = torch.inverse(M)
                x0_r = mu0 + (x_t[i:i+1] - mu0 - ti * v_const) @ M_inv.T
                results.append(self.velocity(x0_r))
            return torch.cat(results, dim=0)

    def kinetic_action(self, x0_batch):
        v = self.velocity(x0_batch)
        return torch.mean(torch.sum(v ** 2, dim=-1)).item()
