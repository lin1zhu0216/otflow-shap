"""Train one unconditional 1-RF with the same NCSN++ models as run_paper.

Use --until to stop early and resume the same run later. No TensorFlow,
download, second flow, classifier, or label-conditioned loss is involved.
"""
import argparse
import copy
import csv
import importlib
import json
import os
from pathlib import Path
import signal
import time

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10, ImageFolder
from torchvision.transforms.functional import pil_to_tensor

from training.flow.losses import get_rectified_flow_loss_fn
from training.flow.models.ncsnpp import NCSNpp
from training.flow.sde_lib import RectifiedFlow
from training.flow.plot_1rf import make_charts, read_history


# Name, batch size, optimizer steps, EMA decay.
RUNS = {
    "cifar10": ("cifar10_rf_gaussian_ddpmpp", 128, 200000, 0.9999),
    "cub200": ("cub200_rf_finetune_32", 64, 150000, 0.9999),
    "celeba256": ("celeba_hq_pytorch_rf_gaussian", 16, 100000, 0.999),
}


class FaceTrain(Dataset):
    def __init__(self, root):
        with (root / "labels.csv").open(newline="") as stream:
            self.paths = [root / "images" / r["filename"] for r in csv.DictReader(stream)
                          if r["split"] == "train"]
        if len(set(self.paths)) != 24183 or len(self.paths) != 24183:
            raise ValueError("Expected 24,183 distinct CelebA-HQ training images")

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return pil_to_tensor(image.convert("RGB")), 0

    def __len__(self):
        return len(self.paths)


def training_data(root, dataset):
    if dataset == "cifar10":
        return CIFAR10(root / "cifar10", train=True, download=False, transform=pil_to_tensor)
    path = root / "otflow" / ("CUB200_32" if dataset == "cub200" else "celeba_256")
    if dataset == "celeba256":
        return FaceTrain(path)
    birds = ImageFolder(path / "train", transform=pil_to_tensor)
    if len(birds.classes) != 200 or len(birds) != 5994:
        raise ValueError("Expected the official CUB-200 training split")
    return birds


class EpochOrder:
    """A deterministic shuffled order, including mid-epoch resume."""
    def __init__(self, count, batch, seed, step):
        self.count, self.batch, self.seed = count, batch, seed
        self.epoch, self.offset = divmod(step, count // batch)

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.count, generator=rng).tolist()
        skip = self.offset * self.batch
        self.epoch += 1
        self.offset = 0
        return iter(order[skip:])


class CachedBatches:
    """Keep the original uint8 training split in host RAM to avoid repeated disk I/O."""

    def __init__(self, dataset, size, batch, seed, step, workers):
        self.batch = batch
        self.seed = seed
        self.step = step
        self.images = torch.empty((len(dataset), 3, size, size), dtype=torch.uint8)
        offset = 0
        source = DataLoader(dataset, batch_size=128, num_workers=workers,
                            generator=torch.Generator().manual_seed(seed))
        for pixels, _ in source:
            if pixels.shape[1:] != (3, size, size) or pixels.dtype != torch.uint8:
                raise ValueError(f"Unexpected image batch: {pixels.shape} {pixels.dtype}")
            self.images[offset:offset+len(pixels)].copy_(pixels)
            offset += len(pixels)
        if offset != len(dataset):
            raise ValueError("Incomplete training split")
        print(f"Cached {offset} training images in host RAM", flush=True)

    def __iter__(self):
        # Continue a single shuffled stream across epoch boundaries. Keeping the
        # tail matters when a batch represents a large share of the CUB split.
        count = len(self.images)
        epoch, offset = divmod(self.step * self.batch, count)
        pending = torch.empty(0, dtype=torch.long)
        while True:
            order = torch.randperm(count, generator=torch.Generator().manual_seed(self.seed + epoch))
            order = torch.cat((pending, order[offset:]))
            end = len(order) // self.batch * self.batch
            for ids in order[:end].split(self.batch):
                if len(ids):
                    self.step += 1
                    yield self.images.index_select(0, ids), None
            pending = order[end:]
            epoch += 1
            offset = 0


def atomic_save(payload, path):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_flow(path, device="cpu", *, allow_partial=False):
    """Read an exported file. Match run_paper's raw model format."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    name = data["dataset"]
    if data["rf_config"] != RUNS[name][0] or not (allow_partial or data["complete"]):
        raise ValueError(f"Wrong RF configuration or unfinished checkpoint: {path}")
    config = importlib.import_module("training.flow.configs.rectified_flow." + data["rf_config"]).get_config()
    config.device = torch.device(device)
    model = NCSNpp(config)
    model.load_state_dict(data["model"], strict=True)
    return model.eval().to(device)


def export_and_check(model, info, step, path):
    # Reconstruct a fresh model and compare the drift before publishing the file.
    tmp = path.with_suffix(".checking")
    torch.save({**info, "model": model.state_dict(), "step": step,
                "complete": step == info["steps"], "weights": "ema"}, tmp)
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []), torch.no_grad():
        other = load_flow(tmp, device, allow_partial=True)
        size = info["image_size"]
        x = torch.linspace(-1, 1, 3 * size * size, device=device).reshape(1, 3, size, size)
        for t in (0.001, 0.5, 1.0):
            code = x.new_full((1,), 999 * t)
            y = other(x, code)
            if y.shape != x.shape or not torch.isfinite(y).all():
                raise RuntimeError(f"Invalid drift at {t}")
            torch.testing.assert_close(y, model(x, code), rtol=1e-4, atol=1e-5)
    os.replace(tmp, path)
    print(f"Verified EMA export {path} at step {step}", flush=True)


def train(args):
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("Run training on a CUDA compute node")
    torch.manual_seed(args.seed)
    key, batch, steps, decay = RUNS[args.dataset]
    if args.batch_size is not None:
        batch = args.batch_size
    stop = steps if args.until is None else args.until
    if args.init_cifar and args.dataset != "cub200":
        raise ValueError("--init-cifar only applies to CUB-200")
    if any(not 1 <= k <= steps for k in args.export_steps):
        raise ValueError(f"--export-steps must be in [1, {steps}]")
    if not 1 <= stop <= steps:
        raise ValueError("--until must be between 1 and the full training length")
    cfg = importlib.import_module("training.flow.configs.rectified_flow." + key).get_config()
    size = cfg.data.image_size
    cfg.device = device
    data = training_data(args.data, args.dataset)
    if batch < 1 or batch > len(data):
        raise ValueError("Use a batch size between 1 and the number of training images")
    out = args.output / args.dataset
    out.mkdir(exist_ok=True, parents=True)
    resume = out / "resume.pt"
    release = out / f"{args.dataset}_1rf.pth"
    info = dict(dataset=args.dataset, rf_config=key, image_size=size, train_count=len(data),
                batch_size=batch, steps=steps, seed=args.seed, ema_decay=decay,
                lr=cfg.optim.lr, warmup=cfg.optim.warmup, grad_clip=cfg.optim.grad_clip,
                init="cifar10_1rf" if args.dataset == "cub200" else "random",
                normalization="RGB in [-1,1]", time_condition="999*t, t in [0.001,1]",
                precision="bf16" if torch.cuda.is_bf16_supported() else "float32")
    if args.dataset == "cub200" and args.init_cifar:
        info["init"] = str(args.init_cifar)
    if args.cache_data:
        info["sampler"] = "continuous_shuffled_stream"
    config_file = out / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != info:
        raise ValueError("Configuration changed. Choose a new output directory.")
    config_file.write_text(json.dumps(info, indent=2) + "\n")
    print(torch.cuda.get_device_name(device), info, flush=True)
    model = NCSNpp(cfg)
    if not resume.exists() and args.dataset == "cub200":
        initial = args.init_cifar or args.output / "cifar10" / "cifar10_1rf.pth"
        source = torch.load(initial, map_location="cpu", weights_only=True)
        if source["dataset"] != "cifar10" or source["weights"] != "ema":
            raise ValueError("CUB fine-tuning requires a CIFAR-10 EMA export")
        model.load_state_dict(source["model"], strict=True)
        del source
        print("Initialized CUB from", initial, flush=True)
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.optim.lr, betas=(cfg.optim.beta1, 0.999),
                           weight_decay=cfg.optim.weight_decay, eps=cfg.optim.eps, fused=True)
    step = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config"] != info:
            raise ValueError("Wrong resume checkpoint")
        model.load_state_dict(state["model"], strict=True)
        ema.load_state_dict(state["ema"], strict=True)
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
        print(f"Resumed step {step}", flush=True)
    if step >= stop:
        if step == steps and not release.exists():
            export_and_check(ema, info, step, release)
        return
    if args.cache_data:
        loader = CachedBatches(data, size, batch, args.seed, step, args.workers)
    else:
        sampler = EpochOrder(len(data), batch, args.seed, step)
        loader = DataLoader(data, batch_size=batch, sampler=sampler, drop_last=True,
                            num_workers=args.workers, persistent_workers=args.workers > 0,
                            pin_memory=True, generator=torch.Generator().manual_seed(args.seed))
    flow = RectifiedFlow(init_type=cfg.sampling.init_type, noise_scale=cfg.sampling.init_noise_scale)
    objective = get_rectified_flow_loss_fn(flow, train=True, reduce_mean=cfg.training.reduce_mean)
    # Frozen Fourier frequencies are buffers in effect. Never average those parameters.
    pairs = [(dst, src.detach()) for dst, src in zip(ema.parameters(), model.parameters())
             if src.requires_grad]
    outputs, inputs = zip(*pairs)
    stopping = False

    def request_save(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGUSR1, request_save)
    signal.signal(signal.SIGTERM, request_save)
    rows = read_history(out / "metrics.jsonl", batch, last_step=step)
    start = time.monotonic()
    count, total = 0, 0.0
    with (out / "metrics.jsonl").open("a", buffering=1) as log:
        while step < stop:
            for pixels, _ in loader:
                if pixels.shape[1:] != (3, size, size) or pixels.dtype != torch.uint8:
                    raise RuntimeError(f"Unexpected data {pixels.shape} {pixels.dtype}")
                x = pixels.to(device, non_blocking=True).float().div_(127.5).sub_(1)
                if cfg.data.random_flip:
                    mask = torch.rand(batch, 1, 1, 1, device=device) < 0.5
                    x = torch.where(mask, x.flip(-1), x)
                opt.zero_grad(set_to_none=True)
                opt.param_groups[0]["lr"] = cfg.optim.lr * min((step+1)/cfg.optim.warmup, 1.)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=info["precision"] == "bf16"):
                    loss = objective(model, x)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip,
                                               error_if_nonfinite=True)
                opt.step()
                step += 1
                torch._foreach_lerp_(outputs, inputs, 1 - min(decay, (1+step)/(10+step)))
                count += 1
                total += loss.detach().item()
                report = step in (1, 2, 3, 5, 10, 25, 50) or step % 100 == 0
                finishing = step == stop or stopping
                if report or finishing:
                    torch.cuda.synchronize(device)
                    elapsed = time.monotonic() - start
                    record = dict(step=step, mean_loss=total/count, images_per_second=batch*count/elapsed)
                    print(json.dumps(record, allow_nan=False), file=log)
                    print(json.dumps(record), "peak_GiB", round(torch.cuda.max_memory_allocated()/2**30, 2),
                          "reserved_GiB", round(torch.cuda.memory_reserved()/2**30, 2), flush=True)
                    rows.append((step, record["mean_loss"], record["images_per_second"]))
                    if step >= 5 or finishing:
                        make_charts(out, info, rows)
                    count, total = 0, 0.0
                if step in args.export_steps:
                    export_and_check(ema, info, step, out / f"ema_{step:06d}.pth")
                if step == 25 or step % 1000 == 0 or finishing:
                    atomic_save(dict(config=info, step=step, model=model.state_dict(),
                                     ema=ema.state_dict(), optimizer=opt.state_dict(),
                                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()),
                                resume)
                    print("Saved training state", step, flush=True)
                if report:
                    start = time.monotonic()
                if finishing:
                    torch.cuda.empty_cache()
                    export_and_check(ema, info, step, release if step == steps else out / "partial.pth")
                    if step < stop:
                        raise SystemExit(75)
                    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=RUNS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--init-cifar", type=Path, help="CIFAR-10 EMA export for CUB fine-tuning")
    parser.add_argument("--export-steps", type=int, nargs="+", default=[],
                        help="Also write numbered EMA exports for the checkpoint study")
    parser.add_argument("--until", type=int, help="Absolute step for a resumable partial run")
    parser.add_argument("--batch-size", type=int, help="Override the physical batch per optimizer step")
    parser.add_argument("--cache-data", action="store_true", help="Cache training pixels on the host and keep epoch tails")
    train(parser.parse_args())
