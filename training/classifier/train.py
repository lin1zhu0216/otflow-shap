"""Fit a ResNet-18 on an ImageFolder or CSV dataset. Select by validation accuracy."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

from training.images import LabelledImages, preprocess


def datasets(root, size):
    if (root / "labels.csv").is_file():
        train = LabelledImages(root, preprocess(size, True), ("train",))
        val = LabelledImages(root, preprocess(size), ("val", "validation"))
        targets = [y for _, y in train.items]
    else:
        train = ImageFolder(root / "train", preprocess(size, True))
        val = ImageFolder(root / "val", preprocess(size))
        targets = train.targets
    if train.classes != val.classes:
        raise ValueError("Training and validation class mappings differ")
    counts = torch.bincount(torch.tensor(targets), minlength=len(train.classes))
    if (counts == 0).any():
        raise ValueError("Each class needs at least one training image")
    return train, val, counts.float().reciprocal()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for best.pth and history.csv")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.size, args.batch_size, args.epochs) <= 0:
        parser.error("Use positive size, batch size and epoch count")
    torch.manual_seed(args.seed)
    train, val, weights = datasets(args.data, args.size)
    loaders = [DataLoader(ds, batch_size=args.batch_size, shuffle=(ds is train),
                          num_workers=args.workers) for ds in (train, val)]
    model = resnet18(weights=None, num_classes=len(train.classes)).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss(weight=weights.to(args.device))
    args.output.mkdir(parents=True, exist_ok=False)
    best = -1
    with (args.output / "history.csv").open("x") as log:
        print("epoch,split,loss,accuracy", file=log)
        for epoch in range(1, args.epochs + 1):
            for split, loader in zip(("train", "val"), loaders):
                model.train(split == "train")
                correct = total_loss = 0
                for x, y in loader:
                    x, y = x.to(args.device), y.to(args.device)
                    with torch.set_grad_enabled(model.training):
                        logits = model(x)
                        loss = criterion(logits, y)
                        if model.training:
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            optimizer.step()
                    total_loss += loss.item() * len(y)
                    correct += (logits.detach().argmax(1) == y).sum().item()
                n = len(loader.dataset)
                acc = correct / n
                print(f"{epoch},{split},{total_loss/n:.6f},{acc:.6f}", file=log, flush=True)
                print(f"Epoch {epoch} {split} accuracy {acc:.4f}")
                if split == "val" and acc > best:
                    best = acc
                    torch.save(model.state_dict(), args.output / "best.pth")


if __name__ == "__main__":
    main()
