"""Evaluate the two released methods on the fixed CIFAR-10 test draw."""
import argparse
from pathlib import Path

import torch

from cifar10.release import add_arguments, load_models, select
from core.field import RectifiedField
from experiments.benchmarks.cifar10 import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--score", choices=("logit", "probability"), default="logit")
    parser.add_argument("--check-only", action="store_true", help="Verify weights, test selection and flow output")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N retained images")
    parser.add_argument("--output", type=Path, help="Optional new CSV for per-image scores")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    torch.manual_seed(42)
    model, classifier = load_models(args.device, args.weights)
    x, y, ids = select(args.data, classifier, args.device, args.download)
    with torch.no_grad():
        drift = RectifiedField(model).get_drift(x[:1], 0.5)
        if drift.shape != x[:1].shape or not torch.isfinite(drift).all():
            raise ValueError("Invalid flow output")
    print("Both checkpoints and the test selection passed.")
    if not args.check_only:
        if args.output is not None:
            args.output.parent.mkdir(exist_ok=True, parents=True)
        if args.limit is not None:
            x, y, ids = x[:args.limit], y[:args.limit], ids[:args.limit]
        evaluate(x, y, ids, classifier, model, args.output, args.score)


if __name__ == "__main__":
    main()
