"""Load the public CIFAR-10 checkpoints and select the evaluation images."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torchvision.datasets import CIFAR10
from torchvision.models import resnet18

from training.flow.models.ncsnpp import NCSNpp

REPOSITORY = "Vieeeen/otflow-shap-cifar10-1rf-100k"
REVISION = "c790b725377bdcb91b5949aba9d6604f7054d892"
CONFIG = json.loads(Path(__file__).with_name("model_config.json").read_text())


def checkpoint(weights, name):
    if weights is not None:
        return Path(weights) / name
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=REPOSITORY, filename=name, revision=REVISION))


def check_file(path, expected):
    with open(path, "rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def load_flow(device="cpu", weights=None):
    info = CONFIG["flow"]
    path = checkpoint(weights, info["file"])
    check_file(path, info["sha256"])
    saved = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("step", "weights", "rf_config"):
        if saved[key] != info[key]:
            raise ValueError(f"Unexpected checkpoint field {key}")
    cfg = SimpleNamespace(**{
        key: SimpleNamespace(**options)
        for key, options in CONFIG["architecture"].items()
    })
    cfg.device = torch.device(device)
    if cfg.model.fir or cfg.model.embedding_type != "positional":
        raise ValueError("This loader is specific to the released CIFAR-10 EMA.")
    net = NCSNpp(cfg)
    net.load_state_dict(saved["model"], strict=True)
    return net.to(device).eval().requires_grad_(False)


class CIFARClassifier(nn.Module):
    """ResNet-18 with the preprocessing used by the released classifier."""
    def __init__(self, weights=None, *, path=None):
        super().__init__()
        cfg = CONFIG["classifier"]
        path = path if path is not None else checkpoint(weights, cfg["local_file"])
        check_file(path, cfg["sha256"])
        self.net = resnet18(weights=None, num_classes=cfg["classes"])
        self.net.conv1 = nn.Conv2d(3, 64, **cfg["conv1"])
        self.net.maxpool = nn.Identity()
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        for key in ("mean", "std"):
            self.register_buffer(key, torch.tensor(cfg[key]).reshape(1, 3, 1, 1))

    def forward(self, x):
        return self.net(((x + 1) * 0.5 - self.mean) / self.std)


@torch.no_grad()
def select(data_dir, classifier, device, download=False):
    """Draw first, then filter by confidence. Keep the predicted class as the target."""
    data = CIFAR10(root=data_dir, train=False, download=download)
    if len(data) != 10000:
        raise ValueError("Expected the standard CIFAR-10 test split.")
    ids = np.random.default_rng(42).permutation(len(data))[:500]
    x = torch.from_numpy(data.data[ids]).permute(0, 3, 1, 2).contiguous().to(device).float()/127.5 - 1
    logits = torch.cat([classifier(batch) for batch in x.split(256)])
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite classifier logits")
    conf, pred = logits.softmax(1).max(dim=1)
    keep = (conf > 0.8).cpu().numpy()
    if not keep.any():
        raise ValueError("No image passed the confidence threshold.")
    # Keep model batches stable. Correctness affects order only, never eligibility.
    correct = pred.cpu().numpy() == np.asarray(data.targets)[ids]
    order = np.concatenate([np.flatnonzero(keep & correct), np.flatnonzero(keep & ~correct)])
    print(f"Selected {len(order)} of {len(ids)} test images.")
    return x[order], pred[order], ids[order]



def load_models(device, weights=None):
    flow = load_flow(device, weights)
    classifier = CIFARClassifier(weights).to(device).eval().requires_grad_(False)
    return flow, classifier


def add_arguments(parser):
    parser.add_argument("--weights", type=Path, help="Local HF directory. Defaults to the pinned Hub revision.")
    parser.add_argument("--data", type=Path, default=Path("data/cifar10"), help="Parent of cifar-10-batches-py")
    parser.add_argument("--download", action="store_true", help="Download CIFAR-10 with torchvision")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
