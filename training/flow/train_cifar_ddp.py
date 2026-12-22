"""Single-node, 4-GPU CIFAR-10 1-RF. Start with torchrun --nproc-per-node=4."""
import argparse
import copy
import datetime
import json
import os
from pathlib import Path
import signal
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.datasets import CIFAR10

from training.flow.configs.rectified_flow.cifar10_rf_gaussian_ddpmpp import get_config as base_config
from training.flow.losses import get_rectified_flow_loss_fn
from training.flow.models.ncsnpp import NCSNpp
from training.flow.sde_lib import RectifiedFlow
from training.flow.train_1rf import atomic_save, export_and_check
from training.flow.cifar_reports import FINAL_STEP, PREVIEWS, SNAPSHOTS, History, evaluate, validate_fid_setup

WORLD, BATCH, STEPS = 4, 512, FINAL_STEP
LOCAL = BATCH // WORLD
SEED = 42


def get_config():
    cfg = base_config()
    cfg.training.batch_size = BATCH
    cfg.training.n_iters = STEPS
    return cfg


class DeviceFlow(RectifiedFlow):
    def get_z0(self, batch, train=True):
        return torch.randn_like(batch) * self.noise_scale


def rank_batches(size, rank, first, device):
    """Shuffle globally, dropping only the incomplete global batch each epoch."""
    per_epoch = size // BATCH
    epoch, offset = divmod(first, per_epoch)
    while True:
        rng = torch.Generator().manual_seed(SEED + epoch)
        ids = torch.randperm(size, generator=rng)[:per_epoch * BATCH]
        local = ids.view(per_epoch, WORLD, LOCAL)[offset:, rank].contiguous().to(device)
        yield from local.unbind()
        epoch, offset = epoch + 1, 0


def save_resume(path, info, net, ema, opt, step, device):
    rng = torch.cuda.get_rng_state(device).to(device)
    states = [torch.empty_like(rng) for _ in range(WORLD)]
    dist.all_gather(states, rng)
    if dist.get_rank() == 0:
        atomic_save(dict(config=info, step=step, model=net.state_dict(), ema=ema.state_dict(),
                         optimizer=opt.state_dict(), rng=[r.cpu() for r in states]), path)
        print(f"Saved resume step {step}", flush=True)
    dist.barrier()


def main(args):
    rank = dist.get_rank()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    if dist.get_world_size() != WORLD or torch.cuda.device_count() != WORLD:
        raise ValueError("This run requires four visible GPUs and four ranks on one node")
    cfg = get_config()
    cfg.device = device
    torch.manual_seed(SEED)
    out = args.output
    info = dict(dataset="cifar10", rf_config="cifar10_rf_gaussian_ddpmpp", image_size=32,
                world_size=WORLD, batch_size=BATCH, local_batch_size=LOCAL, steps=STEPS,
                seed=SEED, ema_decay=0.9999, lr=cfg.optim.lr, warmup=cfg.optim.warmup,
                grad_clip=cfg.optim.grad_clip, train_count=50000, init="random",
                normalization="RGB in [-1,1]", time_condition="999*t, t in [0.001,1]",
                precision="bf16", sampler="global permutation, drop_last", optimizer="Adam")
    if rank == 0:
        for directory in ("checkpoints", "samples", "reports"):
            (out/directory).mkdir(parents=True, exist_ok=True)
        config_file = out/"config.json"
        if config_file.exists() and json.loads(config_file.read_text()) != info:
            raise RuntimeError("Run directory belongs to another configuration")
        config_file.write_text(json.dumps(info, indent=2)+"\n")
        print(info, flush=True)
        validate_fid_setup()
    dist.barrier()

    def pixels(train):
        data = CIFAR10(args.data/"cifar10", train=train, download=False).data
        if data.shape != (50000 if train else 10000, 32, 32, 3):
            raise ValueError("Unexpected CIFAR split")
        return torch.from_numpy(data).permute(0, 3, 1, 2).contiguous().to(device)

    images, heldout = pixels(True), pixels(False)
    net = NCSNpp(cfg).to(device)
    model = DDP(net, device_ids=[device.index], broadcast_buffers=False,
                gradient_as_bucket_view=True, static_graph=True)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.optim.lr, betas=(cfg.optim.beta1, 0.999),
                           weight_decay=cfg.optim.weight_decay, eps=cfg.optim.eps, fused=True)
    source = [p.detach() for p in net.parameters() if p.requires_grad]
    target = [e for p, e in zip(net.parameters(), ema.parameters()) if p.requires_grad]
    objective = get_rectified_flow_loss_fn(DeviceFlow(), True, reduce_mean=True)
    torch.manual_seed(SEED + 10000 + rank)
    resume = out/"resume.pt"
    step = 0
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if state["config"] != info:
            raise ValueError("Mismatched checkpoint")
        net.load_state_dict(state["model"], strict=True)
        ema.load_state_dict(state["ema"], strict=True)
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        torch.cuda.set_rng_state(state["rng"][rank], device)
        del state
    print(f"rank={rank} cuda={device.index} {torch.cuda.get_device_name(device)} "
          f"local_batch={LOCAL} global_batch={BATCH} start={step} until={args.until}", flush=True)
    order = rank_batches(len(images), rank, step, device)
    history = History(out, info, step) if rank == 0 else None
    stop = torch.zeros((), device=device, dtype=torch.int32)
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def milestone(index, probe=False):
        with torch.random.fork_rng(devices=[device.index]):
            if rank == 0 and (index in SNAPSHOTS or probe):
                name = "probe.pth" if probe else f"ema_{index:06d}.pth"
                dest = out/"cifar10_1rf.pth" if index == STEPS else out/"checkpoints"/name
                export_and_check(ema, info, index, dest)
            dist.barrier()
            result = evaluate(out, index, ema, images, heldout, rank, device, probe)
            if rank == 0:
                history.report(index, result, probe)
            dist.barrier()

    if step in PREVIEWS:
        pending = torch.tensor([int(not (out/f"reports/step_{step:06d}.json").exists())], device=device)
        dist.broadcast(pending, src=0)
        if pending.item():
            milestone(step)
    if step >= args.until:
        return
    dist.barrier()
    start = time.monotonic()
    loss_buffer = []
    while step < args.until:
        ids = next(order)
        if step == 0:
            all_ids = [torch.empty_like(ids) for _ in range(WORLD)]
            dist.all_gather(all_ids, ids)
            if torch.cat(all_ids).unique().numel() != BATCH:
                raise RuntimeError("Ranks read overlapping examples")
            if rank == 0:
                print("Verified 4 shards x 128 distinct samples = 512", flush=True)
        x = images.index_select(0, ids).float().div_(127.5).sub_(1)
        mask = torch.rand(LOCAL, 1, 1, 1, device=device) < 0.5
        x = torch.where(mask, x.flip(-1), x)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = cfg.optim.lr * min((step+1)/cfg.optim.warmup, 1.)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = objective(model, x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.optim.grad_clip, error_if_nonfinite=True)
        opt.step()
        step += 1
        torch._foreach_lerp_(target, source, 1 - min(info["ema_decay"], (1+step)/(10+step)))
        loss_buffer.append(loss.detach())
        if step > 10 and step % 10 and step != args.until:
            continue
        if stopping:
            stop.fill_(1)
        dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        values = torch.stack(loss_buffer)
        dist.all_reduce(values)
        means = (values / WORLD).tolist()
        duration = time.monotonic()-start
        finish = bool(stop.item()) or step == args.until
        if rank == 0:
            history.log(step, means, BATCH*len(means)/duration, finish)
        loss_buffer.clear()
        if step % 1000 == 0 or finish:
            save_resume(resume, info, net, ema, opt, step, device)
        if step in PREVIEWS:
            milestone(step)
        elif finish and args.probe:
            milestone(step, True)
        if finish:
            if stop.item() and step < args.until:
                raise SystemExit(75)
            return
        if step % 100 == 0 or step <= 10:
            dist.barrier()
        start = time.monotonic()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--until", type=int, default=STEPS,
                        help="Stop at this absolute update for a resumable run (default: %(default)s)")
    parser.add_argument("--probe", action="store_true", help="Exercise sample and FID paths at the cutoff")
    args = parser.parse_args(argv)
    if not 0 < args.until <= STEPS:
        parser.error(f"--until must be within 1..{STEPS}")
    return args


if __name__ == "__main__":
    args = parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=35))
    try:
        main(args)
    finally:
        dist.destroy_process_group()
