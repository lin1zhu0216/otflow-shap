"""Generate paired samples and train a second rectified flow on CIFAR-10 or CUB."""
import argparse
from pathlib import Path

import torch

from training.flow.losses import get_rectified_flow_loss_fn
from training.flow.sde_lib import RectifiedFlow
from training.flow.train_1rf import load_flow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True, help="First-round EMA export")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.pairs, args.batch_size, args.steps) < 1:
        parser.error("Use positive counts")
    torch.manual_seed(args.seed)
    model = load_flow(args.teacher, args.device, allow_partial=True)
    if model.config.data.image_size != 32:
        parser.error("Provide a 32x32 CIFAR-10 or CUB teacher")
    args.output.mkdir(parents=True, exist_ok=False)
    process = RectifiedFlow(reflow_flag=True, reflow_t_schedule="uniform", reflow_loss="l2")
    # Keep one fixed set of teacher pairs on the CPU for all updates.
    z = torch.randn(args.pairs, 3, 32, 32)
    targets = torch.empty_like(z)
    for start in range(0, args.pairs, args.batch_size):
        batch = z[start:start+args.batch_size].to(args.device)
        targets[start:start+len(batch)] = process.ode(batch, model).cpu()
        print(f"Generated {start+len(batch)}/{len(z)} teacher pairs", flush=True)

    # Start the student from the teacher weights once all pairs are fixed.
    cfg = model.config.optim
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(cfg.beta1, 0.999),
                                 eps=cfg.eps, weight_decay=cfg.weight_decay)
    objective = get_rectified_flow_loss_fn(process, train=True, reduce_mean=True)
    for step in range(1, args.steps + 1):
        ids = torch.randint(args.pairs, (args.batch_size,))
        pair = z[ids].to(args.device), targets[ids].to(args.device)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, pair)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print(f"step={step} loss={loss.item():.6g}", flush=True)
        if step % 5000 == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "step": step, "seed": args.seed},
                       args.output / f"rf2_{step:06d}.pth")


if __name__ == "__main__":
    main()
