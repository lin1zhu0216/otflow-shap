"""Train the noise predictor used for deterministic DDIM paths in Table 3."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
import yaml

from training.diffusion.ddim import dict2namespace, get_beta_schedule
from training.diffusion.functions import get_optimizer
from training.diffusion.functions.losses import noise_estimation_loss
from training.diffusion.models.diffusion import Model
from training.diffusion.models.ema import EMAHelper
from training.images import LabelledImages, preprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cifar", "celeba"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.steps < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("Use positive steps and batch size")
    torch.manual_seed(args.seed)
    filename = "cifar10.yml" if args.dataset == "cifar" else "celeba_hq_256.yml"
    path = Path(__file__).parent / "configs" / filename
    cfg = dict2namespace(yaml.safe_load(path.read_text()))
    transform = preprocess(cfg.data.image_size, train=True)
    if args.dataset == "cifar":
        data = CIFAR10(args.data, train=True, transform=transform)
    else:
        data = LabelledImages(args.data, transform, ("train",))
    loader = DataLoader(data, batch_size=args.batch_size or cfg.training.batch_size,
                        num_workers=cfg.data.num_workers, shuffle=True)
    model = Model(cfg).to(args.device).train()
    optimizer = get_optimizer(cfg, model.parameters())
    ema = EMAHelper(cfg.model.ema_rate)
    ema.register(model)
    schedule = cfg.diffusion
    betas = torch.tensor(get_beta_schedule(schedule.beta_schedule, schedule.beta_start,
                                         schedule.beta_end, schedule.num_diffusion_timesteps),
                         dtype=torch.float32, device=args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    step = 0
    while step < args.steps:
        for x, _ in loader:
            x = x.to(args.device)
            noise = torch.randn_like(x)
            # Antithetic timestep sampling as in the original DDIM training loop.
            t = torch.randint(len(betas), (len(x)//2 + 1,), device=x.device)
            t = torch.cat([t, len(betas) - t - 1])[:len(x)]
            loss = noise_estimation_loss(model, x, t, noise, betas)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            step += 1
            if step == 1 or step % 100 == 0:
                print(f"step={step} loss={loss.item():.6g}", flush=True)
            if step % cfg.training.snapshot_freq == 0 or step == args.steps:
                torch.save(ema.state_dict(), args.output / f"ema_{step:06d}.pth")
            if step == args.steps:
                break


if __name__ == "__main__":
    main()
