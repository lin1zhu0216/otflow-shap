import torch
import numpy as np
from scipy.linalg import sqrtm as scipy_sqrtm


class GaussianPair:
    def __init__(self, d, mu0, Sigma0, mu1, Sigma1):
        self.d = d
        self.mu0 = np.array(mu0, dtype=np.float64)
        self.mu1 = np.array(mu1, dtype=np.float64)
        self.Sigma0 = np.array(Sigma0, dtype=np.float64)
        self.Sigma1 = np.array(Sigma1, dtype=np.float64)

    def sample_p0(self, n):
        samples = np.random.multivariate_normal(self.mu0, self.Sigma0, n)
        return torch.tensor(samples, dtype=torch.float32)

    def sample_p1(self, n):
        samples = np.random.multivariate_normal(self.mu1, self.Sigma1, n)
        return torch.tensor(samples, dtype=torch.float32)

    def W2_squared(self):
        S0_half = scipy_sqrtm(self.Sigma0)
        inner = S0_half @ self.Sigma1 @ S0_half
        S_inner_half = scipy_sqrtm(inner)
        mean_term = np.sum((self.mu1 - self.mu0) ** 2)
        cov_term = np.trace(self.Sigma0 + self.Sigma1 - 2 * S_inner_half)
        return float(np.real(mean_term + cov_term))


def make_2d_pair():
    return GaussianPair(
        d=2,
        mu0=[0.0, 0.0],
        Sigma0=[[1.0, 0.5], [0.5, 1.0]],
        mu1=[5.0, 4.0],
        Sigma1=[[2.0, -0.8], [-0.8, 1.0]],
    )


def make_nd_pair(d, seed=42):
    rng = np.random.RandomState(seed)
    mu0 = np.zeros(d)
    mu1 = rng.randn(d) * 2.0

    def _random_spd(rng, d):
        A = rng.randn(d, d)
        Q, _ = np.linalg.qr(A)
        eigvals = rng.uniform(0.5, 3.0, d)
        return Q @ np.diag(eigvals) @ Q.T

    Sigma0 = _random_spd(rng, d)
    Sigma1 = _random_spd(rng, d)
    return GaussianPair(d, mu0, Sigma0, mu1, Sigma1)
