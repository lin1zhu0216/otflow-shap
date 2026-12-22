"""CIFAR-10 DDP reporting, fixed-noise grids and pytorch-fid Inception pool3."""
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torchvision.utils import save_image

FINAL_STEP = 100000
SNAPSHOTS = {10000, 50000, FINAL_STEP}
PREVIEWS = SNAPSHOTS | {1000, 5000, 25000, 75000}
FID_HASH = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"


def validate_fid_setup():
    from pytorch_fid.inception import FID_WEIGHTS_URL
    weights = Path(torch.hub.get_dir())/"checkpoints"/FID_WEIGHTS_URL.split("/")[-1]
    if not weights.is_file() or hashlib.sha256(weights.read_bytes()).hexdigest() != FID_HASH:
        raise ValueError(f"Prepare the correct pytorch-fid weights at {weights}")


def atomic_text(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def continue_csv(path, header, step):
    rows = []
    if path.exists():
        with path.open() as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != header.split(","):
                raise ValueError(f"Unexpected columns in {path}")
            if step:
                for row in reader:
                    rows.append(row)
                    if int(row["step"]) >= step:
                        break
    if step and (not rows or int(rows[-1]["step"]) != step):
        raise ValueError(f"Missing log at checkpoint {step}: {path}")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header.split(","))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)
    return rows


class History:
    def __init__(self, out, info, step):
        self.out, self.info = out, info
        self.title = "CIFAR-10"
        self.total = info.get("steps", FINAL_STEP)
        self.batch = info.get("batch_size", 512)
        self.local = info.get("local_batch_size", 128)
        self.segment_start = step
        self.started_at = time.monotonic()
        records = continue_csv(out/"loss.csv", "step,loss", step)
        self.losses = [float(r["loss"]) for r in records]
        if len(records) != step or any(int(r["step"]) != i for i, r in enumerate(records, 1)):
            raise ValueError("Per-update loss history and model step disagree")
        continue_csv(out/"metrics.csv", "step,mean_loss,images_per_second", step)

    def log(self, step, losses, rate, finish):
        first = step-len(losses)+1
        if first != len(self.losses)+1 or not all(map(math.isfinite, losses)):
            raise ValueError(f"Invalid losses ending at {step}")
        self.losses.extend(losses)
        with (self.out/"loss.csv").open("a") as stream:
            for i, loss in enumerate(losses, first):
                stream.write(f"{i},{loss:.10g}\n")
        mean = float(np.mean(losses))
        with (self.out/"metrics.csv").open("a") as stream:
            stream.write(f"{step},{mean:.9g},{rate:.4f}\n")
        print(f"step={step} train_loss={mean:.7f} window={len(losses)} images/s={rate:.1f}", flush=True)
        if step in (10, 30, 50) or step % 100 == 0 or finish:
            self.plot(step)
            self.write_summary(step, rate)

    def plot(self, step):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.ticker import StrMethodFormatter
        fig = Figure(figsize=(11, 6), dpi=135, facecolor="white")
        FigureCanvasAgg(fig)
        fig.text(.10, .925, f"{self.title}    /    1-RF training loss", fontsize=18,
                 weight="bold", color="#12283d")
        fig.text(.10, .866, f"4 GPUs    ·    {self.local} per GPU    ·    Global batch {self.batch}    ·    "
                 f"Step {step:,} of {self.total:,}", color="#526579", fontsize=11)
        all_y = np.asarray(self.losses, dtype=np.float64)
        recent = min(step, max(10, min(5000, step//4)))
        for i, length in enumerate([step, recent]):
            ax = fig.add_axes([.10, .536-i*.40, .85, .225])
            raw = all_y[-length:]
            width = max(1, math.ceil(length/2200))
            starts = np.arange(0, length, width)
            ends = np.minimum(starts+width, length)
            points = np.add.reduceat(raw, starts)/(ends-starts)
            ax.plot(ends+step-length, points, color="#a6c5e1", lw=1.1)
            roll = min(100, max(1, length//5))
            y = np.cumsum(np.r_[0., raw])
            smooth = (y[ends]-y[np.maximum(ends-roll, 0)])/np.minimum(ends, roll)
            ax.plot(ends+step-length, smooth, color="#145ba9", lw=1.6)
            ax.set_title(("Full run" if i == 0 else f"Last {length:,} updates") +
                         f"    /    {roll}-step moving average", loc="left", fontsize=11, pad=9)
            ax.set_title(f"{smooth[-1]:.6f}", loc="right", fontsize=12, color="#145ba9", pad=9)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e2ecf6")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.tick_params(length=0, labelsize=9, colors="#526579")
            ax.margins(x=.01)
        ax.set_xlabel("Optimizer step", color="#526579")
        tmp = self.out/"curves.tmp.png"
        fig.savefig(tmp)
        os.replace(tmp, self.out/"curves.png")
        fig.clear()

    def write_summary(self, step, rate):
        total = self.total
        lines = [f"# {self.title} 1-RF", "", f"Step **{step:,} / {total:,}** · 4 × {self.local} images per update",
                 "", time.strftime("Updated %Y-%m-%d %H:%M:%S %Z") +
                 f' · Slurm job {os.getenv("SLURM_JOB_ID", "n/a")}', "",
                 f"Mean training loss over the last {min(100,step)} steps "
                 f"**{np.mean(self.losses[-100:]):.6f}**."]
        advanced = step-self.segment_start
        if advanced >= 500 and step < total:
            elapsed = time.monotonic()-self.started_at
            seconds = elapsed/advanced
            hours = (total-step)*seconds/3600
            lines += ["", f"**Estimated training time left {hours:.2f} h** "
                      f"({4*hours:.1f} GPU-hours on four GPUs).",
                      f"Measured {elapsed:.1f} s for {advanced:,} updates in this segment "
                      f"({seconds:.4f} s/step including reporting so far). "
                      "Excludes queue time. Future FID evaluations may increase this estimate."]
        lines.extend(["", "![Training loss](curves.png)", "",
                      "| Through step | Mean loss, last 100 updates or fewer |",
                      "| ---: | ---: |"])
        ticks = {1, 10, 30, 50, 100, 200, 500, step} | PREVIEWS
        ticks.update(range(1000, min(step, 10000)+1, 1000))
        ticks.update(range(15000, step+1, 5000))
        ticks.update(range(max(100, step//100*100-900), step+1, 100))
        for t in sorted(t for t in ticks if t <= step):
            lines.append(f"| {t:,} | {np.mean(self.losses[max(0,t-100):t]):.6f} |")
        lines.extend(["", "[All update losses](loss.csv) · [Interval means and throughput](metrics.csv)",
                      "", "## EMA diagnostics", "",
                      "| Update | Held-out MSE | FID-10k | Samples |",
                      "| ---: | ---: | ---: | --- |"])
        for f in sorted((self.out/"reports").glob("step_*.json")):
            r = json.loads(f.read_text())
            if r["step"] <= step:
                lines.append(f'| {r["step"]:,} | {r["heldout_mse"]:.6f} | {r.get("fid_10k","—")} | '
                             f'[Grid]({r["grid"]}) |')
        if step == total and (self.out/f"reports/step_{total:06d}.json").exists():
            lines += ["", f"[Final EMA weights]({self.info.get('dataset', 'cifar10')}_1rf.pth)"]
        if rate:
            lines += ["", f"Latest training interval averaged {rate:,.1f} images/s."]
        atomic_text(self.out/"REPORT.md", "\n".join(lines)+"\n")

    def report(self, step, result, probe):
        result.update(step=step, mean_loss_last_100=float(np.mean(self.losses[-100:])),
                      mean_loss_last_1000=float(np.mean(self.losses[-1000:])))
        path = self.out/"reports"/("probe.json" if probe else f"step_{step:06d}.json")
        atomic_text(path, json.dumps(result, indent=2, allow_nan=False)+"\n")
        print(f"Evaluation at step {step}", result, flush=True)
        self.write_summary(step, None)


def frechet(real, fake):
    """Stable symmetric form of the Gaussian Fréchet distance in float64."""
    mu, cov = real
    nu, other = fake
    eig, vectors = np.linalg.eigh(cov)
    root = (vectors * np.sqrt(np.maximum(eig, 0))) @ vectors.T
    mid = root @ other @ root
    cross = np.linalg.eigvalsh((mid + mid.T)*0.5)
    score = (mu-nu) @ (mu-nu) + np.trace(cov) + np.trace(other) - 2*np.sqrt(np.maximum(cross, 0)).sum()
    if not np.isfinite(score) or score < -1e-5:
        raise ValueError(f"Invalid FID {score}")
    return round(max(0., float(score)), 5)


def moments(extractor, batches, count, device, rank):
    """Combine the first and second raw feature moments from all ranks."""
    total = torch.zeros(2048, device=device, dtype=torch.float64)
    outer = torch.zeros(2048, 2048, device=device, dtype=torch.float64)
    seen = 0
    for pixels in batches:
        features = extractor(pixels.float()/255.)[0].flatten(1).double()
        total.add_(features.sum(0))
        outer.addmm_(features.T, features)
        seen += len(features)
    # Verify the feature count across all ranks before computing the covariance.
    n = torch.tensor(seen, device=device, dtype=torch.long)
    dist.all_reduce(n)
    if n.item() != count:
        raise ValueError(f"Received {n.item()} features across ranks, expected {count}")
    dist.reduce(total, dst=0)
    dist.reduce(outer, dst=0)
    if rank == 0:
        cov = (outer-torch.outer(total, total)/count)/(count-1)
        return (total/count).cpu().numpy(), cov.cpu().numpy()


def draw(model, z, intervals=25):
    """Heun integration from 0.001 to 1.0, with 50 network evaluations by default."""
    x = z
    dt = .999/intervals
    for i in range(intervals):
        t = .001+dt*i
        v = model(x, x.new_full((len(x),), t*999))
        w = model(x+dt*v, x.new_full((len(x),), min(t+dt,1.)*999))
        x = x+.5*dt*(v+w)
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite generated images")
    return (x.clamp(-1, 1)*127.5+127.5).round().byte()


def evaluate_fid(out, model, images, rank, device, probe):
    from pytorch_fid.inception import InceptionV3
    extractor = InceptionV3([3], use_fid_inception=True).to(device).eval()
    cache = out/"reference_cifar10_train50k_pool3.npz"
    world = dist.get_world_size()
    exists = torch.tensor([int(cache.is_file())], device=device)
    dist.broadcast(exists, src=0)
    if not exists.item():
        ref = moments(extractor, images[rank::world].split(128), 50000, device, rank)
        if rank == 0:
            tmp = cache.with_suffix(".tmp.npz")
            np.savez(tmp, mu=ref[0], sigma=ref[1])
            os.replace(tmp, cache)
            print("Cached reference features for 50,000 training images", flush=True)
    elif rank == 0:
        with np.load(cache) as data:
            ref = data["mu"], data["sigma"]
    dist.barrier()
    rng = torch.Generator(device=device).manual_seed(74000+rank)

    count = 128 if probe else 10000

    def generated():
        remaining = count // world
        while remaining:
            n = min(125, remaining)
            yield draw(model, torch.randn((n, 3, 32, 32), device=device, generator=rng),
                       intervals=2 if probe else 25)
            remaining -= n

    stats = moments(extractor, generated(), count, device, rank)
    scores = {}
    if rank == 0:
        score = frechet(ref, stats)
        if probe:
            scores["fid_pipeline_finite"] = bool(math.isfinite(score))
        else:
            scores["fid_10k"] = score
    dist.barrier()
    return scores


@torch.no_grad()
def evaluate(out, step, model, images, heldout, rank, device, probe):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(10500+rank)
    x = heldout[rank*256:(rank+1)*256].float()/127.5-1
    z = torch.randn(x.shape, device=device, generator=rng)
    t = torch.rand(len(x),1,1,1, device=device, generator=rng)*.999+.001
    v = model(t*x+(1-t)*z, t.flatten()*999)
    error = (v-(x-z)).square().mean()
    dist.all_reduce(error)
    name = "probe" if probe else f"step_{step:06d}"
    result = dict(heldout_mse=error.item()/dist.get_world_size(),
                  grid=f"samples/{name}.png", sampler="Heun", grid_nfe=50)
    if rank == 0:
        gen = torch.Generator(device=device).manual_seed(2873)
        samples = draw(model, torch.randn(64, 3, 32, 32, generator=gen, device=device))
        save_image(samples.float()/255, out/result["grid"], nrow=8, padding=1)
    dist.barrier()
    if probe or step == FINAL_STEP:
        result.update(evaluate_fid(out, model, images, rank, device, probe))
    return result
