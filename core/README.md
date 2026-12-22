# OTFlow-SHAP with your own models

The mathematical steps live in [paths.py](paths.py). The [NCSN++ adapter](field.py) translates the network's time convention into a velocity field. No training script is needed for attribution.

Given an input image at time 1, `transport_path` integrates the field backward to time 0 and then forward on a grid with K intervals. It keeps the uncorrected final state for diagnostics and replaces only the last state with the input. For each interval, `attribute` multiplies the target score gradient by the pixel displacement and sums these products across the path.

## Minimal example

Run from the repository root with PyTorch tensors `x` of shape `[B, C, H, W]` and a differentiable classifier that returns `[B, classes]` logits. The example uses a PyTorch velocity model that accepts time in [0, 1].

```python
import torch
from core.paths import attribute, transport_path

flow.eval()
classifier.eval()

class Field:
    def get_drift(self, x, t):
        times = x.new_full((len(x),), float(t))
        return flow(x, times)

with torch.no_grad():
    target = classifier(x).argmax(dim=1)

path, raw_end = transport_path(Field(), x, steps=50)
phi = attribute(classifier, path, target)
heatmap = phi.sum(dim=1)
```

The shape of `path` is `[K+1, B, C, H, W]`. The shape of `phi` matches `x`. The reference for the explanation is `path[0]`. To explain a specific class, supply one integer class index per input as a `torch.long` tensor on the same device.

## OTFlow-SHAP (IG version)

> [!NOTE]
> Our method replaces a hand-specified reference-and-path rule with a distribution-level optimal-transport coupling. Under quadratic transport, this coupling supplies an input-conditioned reference endpoint, while the ideal characteristic is the corresponding straight displacement interpolation. Rectified Flow and Reflow provide a scalable approximation to this coupling and its endpoint-conditioned transport.

In this variant, invert each input image once to obtain its baseline, then run Integrated Gradients (IG) along the straight line from that baseline to the image. The [Table 5 experiment](../experiments/benchmarks/attribution.py) compares this path with the learned flow trajectory using the same endpoints.

With `Field`, `x`, `classifier`, and `target` defined as above, replace the call to `transport_path` and the attribution lines with the following code.

```python
from core.paths import attribute, flow_baseline, linear_path

baseline = flow_baseline(Field(), x)
ig_path = linear_path(baseline, x, steps=50)
ig_phi = attribute(classifier, ig_path, target)
ig_heatmap = ig_phi.sum(dim=1)
```

If you already computed the OTFlow-SHAP path, use `baseline = path[0]` to reuse the exact same reference. If you saved the baseline separately, pass it directly to `linear_path`. IG still evaluates classifier gradients along the straight line, but it skips the forward flow solve.

## Model compatibility

- Choose a flow trained on the target distribution. Its output must represent the velocity from noise at time 0 toward data at time 1. If its time convention runs backward, reverse the time argument and negate the velocity.
- Keep the input and the path in the same coordinates. Wrap classifier preprocessing in differentiable PyTorch operations. The released CIFAR-10 flow uses RGB in [−1, 1]. Its [classifier wrapper](../cifar10/release.py) applies the separate channel normalization.
- The released NCSN++ model expects `999 * t`. Use `RectifiedField(flow)` from `core.field` in place of `Field()` for that model. A latent-space flow also needs a differentiable mapping into the classifier input space. The attribution coordinates then belong to the latent representation.
- RK45 is the default solver. `solver="euler"` uses a fixed grid. The default integration rule is `"left"`. `"midpoint"` and `"trapezoid"` are available for numerical checks.

For a fully runnable example, see [explain.py](../explain.py).
