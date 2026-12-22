"""Run image studies with user-supplied checkpoints. See experiments/README.md."""
import argparse
import csv
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, models

from core.field import RectifiedField
from training.images import LabelledImages, preprocess
from experiments.properties.completeness import completeness
from experiments.properties.seed_stability import stability
from experiments.approximation_stability.checkpoints import convergence, correlations
from experiments.benchmarks.attribution import benchmark

CONFIGS = {"cub": "cub200_rf_finetune_32", "cifar": "cifar10_rf_gaussian_ddpmpp",
           "celeba": "celeba_hq_pytorch_rf_gaussian"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["table1", "table2", "table3", "table5", "figure5"])
    parser.add_argument("--dataset", choices=CONFIGS, required=True)
    parser.add_argument("--data", type=Path, required=True, help="ImageFolder test split or CIFAR-10 root")
    parser.add_argument("--classifier", type=Path, required=True, help="ResNet18 state dict")
    parser.add_argument("--classifier-size", type=int, help="Resize before classification only")
    parser.add_argument("--flows", type=Path, nargs="+", required=True,
                        help="Table 2: three 1-RF then three 2-RF. Figure 5: earlier checkpoints then reference")
    parser.add_argument("--rf-config", help="Module name under training.flow.configs.rectified_flow")
    parser.add_argument("--ema", action="store_true", help="Require EMA weights from RF checkpoints")
    parser.add_argument("--ddim", type=Path, help="DDIM weights for Table 3")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--intervals", type=int, nargs="+", default=[10, 20, 50, 100, 200])
    parser.add_argument("--solver", choices=["rk45", "euler"], default="rk45")
    parser.add_argument("--num-images", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--visualize", type=int, default=4, help="Number of example maps to export")
    args = parser.parse_args(argv)
    if args.visualize < 0:
        parser.error("--visualize cannot be negative")
    if min(args.num_images, args.steps, *args.intervals) <= 0:
        parser.error("Image and interval counts must be positive")
    if args.study == "figure5":
        if len(args.flows) < 3:
            parser.error("Figure 5 needs two or more earlier checkpoints plus a reference")
    elif len(args.flows) != (6 if args.study == "table2" else 1):
        parser.error("Table 2 takes six flows. Tables 1, 3 and 5 take one.")
    if len(set(f.resolve() for f in args.flows)) != len(args.flows):
        parser.error("Repeated flow checkpoint")
    if args.study in ("table1", "table2", "figure5") and args.dataset != "cub":
        parser.error("Use --dataset cub for CUB studies")
    if args.study == "table3" and (args.dataset == "cub" or args.ddim is None):
        parser.error("Table 3 needs CIFAR or CelebA and --ddim")
    if args.study == "table3" and args.num_images < 2:
        parser.error("GradientSHAP needs at least two background images")
    if args.study == "table5" and args.dataset != "cifar":
        parser.error("Table 5 uses CIFAR")
    if args.output.exists():
        parser.error("Output already exists. Choose a new directory.")
    return args


def state_dict(checkpoint):
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    return {key.removeprefix("module."): value for key, value in state.items()}


def load_engine(args, classifier, weight):
    from training.flow.models.ncsnpp import NCSNpp
    module = importlib.import_module("training.flow.configs.rectified_flow." + (args.rf_config or CONFIGS[args.dataset]))
    config = module.get_config()
    config.device = torch.device(args.device)
    model = NCSNpp(config)
    checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict(checkpoint), strict=True)
    if args.ema and checkpoint.get("weights") != "ema":
        if "ema" not in checkpoint:
            raise ValueError(f"No EMA state in {weight}")
        ema = checkpoint["ema"]
        if "shadow_params" in ema:
            shadow = ema["shadow_params"]
            params = [v for v in model.parameters() if v.requires_grad]
            if len(params) != len(shadow) or any(v.shape != s.shape for v, s in zip(params, shadow)):
                raise ValueError(f"EMA mismatch in {weight}")
            with torch.no_grad():
                for v, s in zip(params, shadow):
                    v.copy_(s)
        else:
            model.load_state_dict(state_dict(ema), strict=True)
    return RectifiedField(model.eval().to(args.device), classifier)


def load_ddim(args, classifier):
    from training.diffusion.ddim import DDIMIntegrator
    root = Path(__file__).resolve().parent / "training/diffusion"
    name = "cifar10.yml" if args.dataset == "cifar" else "celeba_hq_256.yml"
    return DDIMIntegrator(root / "configs" / name, args.ddim, classifier, args.device,
                          strict=True, uniform_grid=True)


def inputs(args):
    size = 256 if args.dataset == "celeba" else 32
    transform = preprocess(size)
    if args.dataset == "cifar" and (args.data / "cifar-10-batches-py").is_dir():
        dataset = datasets.CIFAR10(args.data, train=False, transform=transform)
    elif (args.data / "labels.csv").is_file():
        dataset = LabelledImages(args.data, transform)
    else:
        dataset = datasets.ImageFolder(args.data, transform=transform)
    state = state_dict(torch.load(args.classifier, map_location="cpu", weights_only=True))
    state = {k.removeprefix("backbone."): v for k, v in state.items()}
    if args.dataset == "cifar" and state["conv1.weight"].shape[-1] == 3:
        # The published classifier has a CIFAR stem and its own channel statistics.
        from cifar10.release import CIFARClassifier
        classifier = CIFARClassifier(path=args.classifier)
        if args.classifier_size not in (None, 32):
            raise ValueError("The released CIFAR classifier takes 32x32 images")
    else:
        classifier = models.resnet18(weights=None, num_classes=len(dataset.classes))
        classifier.load_state_dict(state, strict=True)
    if args.classifier_size and args.classifier_size != size:
        classifier = torch.nn.Sequential(torch.nn.Upsample(size=(args.classifier_size,)*2,
                                                           mode="bicubic", align_corners=False), classifier)
    classifier = classifier.to(args.device).eval()
    samples = []
    threshold = .6 if args.dataset == "cub" else .8
    for i in np.random.default_rng(args.seed).permutation(len(dataset)):
        image, label = dataset[int(i)]
        x = image[None].to(args.device)
        with torch.no_grad():
            prob, pred = classifier(x).softmax(1).max(dim=1)
        if pred.item() == label and prob.item() > threshold:
            samples.append((int(i), x, pred))
        if len(samples) == args.num_images:
            return classifier, samples
    raise ValueError(f"Only {len(samples)} images met the classification and confidence criteria")


def summarize(rows):
    summaries = []
    for method in dict.fromkeys(r["method"] for r in rows):
        group = [r for r in rows if r["method"] == method]
        result = dict(method=method, n=len(group))
        for key in sorted(group[0].keys() - {"method", "sample"}):
            values = [r[key] for r in group]
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid values for {method} / {key}")
            result[key+"_mean"] = np.mean(values)
            if len(group) > 1:
                result[key+"_std"] = np.std(values, ddof=1)
        if "mae" in group[0]:
            result["relative_error"] = result["mae_mean"] / (result["abs_delta_mean"] + 1e-12)
            if len(group) > 1:
                result["sem"] = result["mae_std"] / np.sqrt(len(group))
        summaries.append(result)
    return summaries


def save_csv(path, rows):
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args, samples, load, ddim=None):
    import matplotlib.pyplot as plt

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    ids = {key: int(y.item()) for key, _, y in samples}
    (out/"run.json").write_text(json.dumps(dict(arguments=vars(args), labels=ids), default=str, indent=2))
    selected = set(list(ids)[:args.visualize])

    def visualize(key, name, x, maps):
        if key not in selected:
            return
        fig, axes = plt.subplots(1, len(maps)+1, figsize=(3*(len(maps)+1), 3), squeeze=False)
        image = ((x[0].cpu().permute(1, 2, 0) + 1)/2).clamp(0, 1).numpy()
        axes[0, 0].imshow(image)
        axes[0, 0].set_title("Input")
        for ax, (label, attr) in zip(axes[0, 1:], maps.items()):
            ax.imshow(image)
            ax.imshow(attr[0].sum(0).abs().cpu().numpy(), cmap="inferno", alpha=.6)
            ax.set_title(label)
        for ax in axes[0]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"{key}_{name}.png")
        plt.close(fig)

    flows, steps, solver = args.flows, args.steps, args.solver
    if args.study == "table1":
        rows = completeness(samples, load(flows[0]), args.intervals, solver)
    elif args.study == "table2":
        groups = {"1-RF": flows[:3], "2-RF": flows[3:]}
        rows = stability(samples, load, groups, steps, solver, visualize)
    elif args.study == "figure5":
        rows = convergence(samples, load, flows[-1], flows[:-1], steps, solver)
        stats = correlations(rows)
        (out/"pearson.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    else:
        if args.study == "table3" and ddim is None:
            raise ValueError("Missing DDIM baseline")
        rows = benchmark(samples, load(flows[0]), steps, solver, visualize, ddim)
    summary = summarize(rows)
    save_csv(out/"per_image.csv", rows)
    save_csv(out/"summary.csv", summary)
    if args.study in ("table2", "figure5"):
        fig, ax = plt.subplots()
        if args.study == "table2":
            for group in groups:
                subset = [r for r in rows if r["method"] == group]
                a, b = [r["action"] for r in subset], [r["ssim"] for r in subset]
                points = ax.scatter(a, b, label=group, alpha=.65)
                ax.scatter(np.mean(a), np.mean(b), marker="*", s=200, color=points.get_facecolors()[0])
            ax.legend()
            ax.set(xlabel="Kinetic action", ylabel="Pairwise SSIM")
        else:
            for key in ids:
                subset = [r for r in rows if r["sample"] == key]
                ax.plot([r["efield"] for r in subset], [r["rae"] for r in subset], "o-", alpha=.5)
            ax.set(xlabel="Relative field mismatch", ylabel="Relative attribution error")
        fig.savefig(out/("figure6.pdf" if args.study == "table2" else "figure5.pdf"), bbox_inches="tight")
        plt.close(fig)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    for path in [args.classifier, *args.flows, *([args.ddim] if args.study == "table3" else [])]:
        if not path.is_file():
            raise FileNotFoundError(path)
    classifier, samples = inputs(args)
    ddim = load_ddim(args, classifier) if args.study == "table3" else None
    run(args, samples, lambda weight: load_engine(args, classifier, weight), ddim)


if __name__ == "__main__":
    main()
