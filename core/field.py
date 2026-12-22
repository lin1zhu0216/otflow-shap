"""Adapt a time-conditioned NCSN++ to unit-time transport."""

import torch


class RectifiedField:
    def __init__(self, flow_model, classifier=None):
        self.flow_model = flow_model
        self.classifier = classifier

    def get_drift(self, x, t):
        # Fourier conditioning uses log time. Apply the chain rule on [eps, 1].
        scale = 1.0
        if getattr(self.flow_model, "embedding_type", "positional") == "fourier":
            scale = 0.999
            t = 0.001 + scale * t
        times = torch.ones(x.shape[0], device=x.device) * t
        value = self.flow_model(x, times * 999)
        return value if scale == 1.0 else scale * value
