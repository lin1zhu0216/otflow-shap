"""Explain one CIFAR-10 test image with the public flow and ResNet-18."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision.datasets import CIFAR10

from cifar10.release import add_arguments, load_models
from core import paths
from core.field import RectifiedField


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--index", type=int, default=0, help="Index in the original CIFAR-10 test split")
    parser.add_argument("--steps", type=int, default=50, help="Number of attribution intervals")
    parser.add_argument("--output", type=Path, default=Path("runs/explanation.png"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    dataset = CIFAR10(args.data, train=False, download=args.download)
    if not 0 <= args.index < len(dataset):
        parser.error("Choose an index in the CIFAR-10 test split")
    flow, classifier = load_models(args.device, args.weights)
    image = dataset.data[args.index]
    x = torch.from_numpy(image).permute(2, 0, 1)[None].to(args.device).float() / 127.5 - 1
    target = classifier(x).argmax(1)
    path, _ = paths.transport_path(RectifiedField(flow), x, args.steps)
    attribution = paths.attribute(classifier, path, target)
    heat = attribution[0].sum(0).cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), layout="constrained")
    axes[0].imshow(image)
    axes[0].set_title(f"Prediction · {dataset.classes[target.item()]}")
    bound = max(float(abs(heat).max()), 1e-12)
    im = axes[1].imshow(heat, cmap="RdBu_r", vmin=-bound, vmax=bound)
    axes[1].set_title("OTFlow-SHAP")
    fig.colorbar(im, ax=axes[1], shrink=0.8, label="Signed contribution")
    for ax in axes:
        ax.axis("off")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
