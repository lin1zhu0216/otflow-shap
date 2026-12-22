"""Use an exported OTFlow-SHAP 1-RF as a time-dependent velocity field."""
import argparse

import torch

from core.field import RectifiedField
from training.flow.train_1rf import load_flow


class VelocityField(torch.nn.Module):
    """Call with an NCHW state and scalar or per-image times in [0, 1]."""

    def __init__(self, model):
        super().__init__()
        self.model = model.eval()
        self.image_size = model.config.data.image_size

    def forward(self, x, t):
        if x.ndim != 4 or x.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f"Expected N x 3 x {self.image_size} x {self.image_size} states")
        t = torch.as_tensor(t, dtype=torch.float32, device=x.device)
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        if t.shape != (x.shape[0],):
            raise ValueError("Provide one scalar time or one time per image")
        return RectifiedField(self.model).get_drift(x, t)


def load_velocity(path, device="cpu"):
    """Load a training or final EMA export in evaluation mode on the chosen device."""
    return VelocityField(load_flow(path, device, allow_partial=True)).eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    field = load_velocity(args.checkpoint, args.device)
    with torch.inference_mode():
        x = torch.zeros(1, 3, field.image_size, field.image_size, device=args.device)
        for t in (0., 0.5, 1.):
            velocity = field(x, t)
            if velocity.shape != x.shape or not torch.isfinite(velocity).all():
                raise RuntimeError(f"Unexpected velocity for t={t}")
        print("OK", tuple(x.shape), args.device)
