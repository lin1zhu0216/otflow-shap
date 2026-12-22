import argparse
import torch
import yaml
import numpy as np

from training.diffusion.models.diffusion import Model


def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
    return a


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace

class DDIMIntegrator:
    """
    Adapter for DDIM to match FlowShapleyIntegrator API.
    Handles ODE Inversion and Attribution (Integrated Gradients along Curved Path).
    """
    def __init__(self, config_path, ckpt_path, classifier_wrapper=None, device='cuda', strict=False, uniform_grid=False):
        """
        Args:
            config_path: Path to cifar10.yml
            ckpt_path: Path to DDIM weights (ema_cifar10.pth)
            classifier_wrapper: Wrapper around the classifier for attribution.
        """
        self.device = device
        self.classifier = classifier_wrapper

        # 1. Load Config
        with open(config_path, "r") as f:
            config_dict = yaml.safe_load(f)
        self.config = dict2namespace(config_dict)

        # 2. Init Model
        self.model = Model(self.config)
        self.model.to(self.device)
        self.model.eval() # Always eval

        # 3. Load Checkpoint
        print(f"Loading DDIM weights from {ckpt_path}...")
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        # Handle DataParallel if needed or direct load
        if isinstance(ckpt, list):
            # DDIM Repo format: [state_dict, optim, epoch, step, ema_state_dict]
            # We prefer EMA weights (index 4) if available and populated, else Model (index 0)
            if len(ckpt) >= 5 and isinstance(ckpt[4], dict) and len(ckpt[4]) > 0:
                print("DDIM Adapter: Loading EMA weights from list checkpoint.")
                state_dict = ckpt[4]
            else:
                print("DDIM Adapter: Loading standard weights from list checkpoint.")
                state_dict = ckpt[0]

            # Remove module. prefix if present (DDIM repo often adds it)
            if all(k.startswith('module.') for k in state_dict.keys()):
                 state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

        elif 'state_dict' in ckpt:
            # removing 'module.' if present from DataParallel
            state_dict = {k.replace('module.', ''): v for k, v in ckpt['state_dict'].items()}
        else:
            state_dict = ckpt

        if strict and all(k.startswith("module.") for k in state_dict):
            state_dict = {k[7:]: value for k, value in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=strict)
        self.strict_grid = uniform_grid

        # 4. Precompute Betas/Alphas
        self.betas = get_beta_schedule(
            self.config.diffusion.beta_schedule,
            self.config.diffusion.beta_start,
            self.config.diffusion.beta_end,
            self.config.diffusion.num_diffusion_timesteps
        )
        self.betas = torch.from_numpy(self.betas).float().to(self.device)
        self.num_timesteps = self.betas.shape[0]

    def get_seq(self, steps):
        """
        Get time sequence [0, 20, ..., 980, 999].
        """
        if self.strict_grid:
            if not 0 < steps < self.num_timesteps:
                raise ValueError("Invalid DDIM interval count")
            return np.linspace(0, self.num_timesteps - 1, steps + 1).round().astype(int).tolist()
        seq = list(range(0, self.num_timesteps, self.num_timesteps // steps))
        if seq[-1] != self.num_timesteps - 1:
            seq.append(self.num_timesteps - 1)
        return seq

    def invert(self, x_data, steps=50, return_trajectory=False):
        """
        Invert Image -> Noise using DDIM ODE Reverse.
        """
        seq = self.get_seq(steps)
        # Sequence: t_0, t_1, ..., t_N
        # Invert: t_i -> t_{i+1}

        x = x_data.detach().clone()
        if return_trajectory:
            traj = [x.detach().cpu()]

        with torch.no_grad():
            for i in range(len(seq) - 1):
                t_idx = seq[i]
                next_t_idx = seq[i+1]

                t = (torch.ones(x.shape[0]) * t_idx).to(self.device)
                next_t = (torch.ones(x.shape[0]) * next_t_idx).to(self.device)

                at = compute_alpha(self.betas, t.long())
                at_next = compute_alpha(self.betas, next_t.long())

                xt = x
                et = self.model(xt, t)

                # Equation 12 inverted
                x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
                xt_next = at_next.sqrt() * x0_t + (1 - at_next).sqrt() * et

                x = xt_next

                if return_trajectory:
                    traj.append(x.detach().cpu())

        if return_trajectory:
            return x, traj
        return x

    def generate_trajectory(self, z_init, steps=50):
        """
        New Method: Generate trajectory without computing gradients.
        Fast forward DDIM generation.
        """
        seq = self.get_seq(steps)
        x = z_init.detach().clone()
        trajectory = [x.detach().cpu()]

        with torch.no_grad():
             for i in range(len(seq) - 1, 0, -1):
                t_idx = seq[i]
                prev_t_idx = seq[i-1]
                t = (torch.ones(x.shape[0]) * t_idx).to(self.device)

                at = compute_alpha(self.betas, t.long())
                et = self.model(x, t.float())
                x0_t = (x - et * (1 - at).sqrt()) / at.sqrt()

                if prev_t_idx >= 0:
                    prev_t = (torch.ones(x.shape[0]) * prev_t_idx).to(self.device)
                    at_prev = compute_alpha(self.betas, prev_t.long())
                    xt_prev = at_prev.sqrt() * x0_t + (1 - at_prev).sqrt() * et
                else:
                    xt_prev = x0_t

                x = xt_prev
                trajectory.append(x.detach().cpu())

        return trajectory

def get_beta_schedule(beta_schedule, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)
    if beta_schedule == "quad":
        betas = (np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_diffusion_timesteps, dtype=np.float64) ** 2)
    elif beta_schedule == "linear":
        betas = np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":
        betas = 1.0 / np.linspace(num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    return betas
