# Experiments

Run all commands from the repository root. Files under `runs/` are local outputs. Use new output directories for the image and Gaussian studies.

## CIFAR-10 release

[The release evaluation](benchmarks/cifar10.py) uses the [two public checkpoints](https://huggingface.co/Vieeeen/otflow-shap-cifar10-1rf-100k) and reports two deletion metrics for Standard IG and OTFlow-SHAP. Follow the [checkpoint download instructions](../README.md#cifar-10-checkpoints-on-hugging-face) to place the files in `weights/`, or omit `--weights weights` for automatic downloads.

```bash
python evaluate.py --weights weights --download --check-only
python evaluate.py --weights weights
python evaluate.py --weights weights --score probability
```

1. Use NumPy's `default_rng(42)` to permute the 10,000 test indices. Keep the first 500, then filter by maximum softmax confidence strictly above 0.8. Correct predictions precede errors for stable batching. Correctness never determines eligibility.
2. Hold the original predicted class fixed. Standard IG starts from a black image. OTFlow-SHAP inverts the input and integrates along the forward path. Both methods use gradients of the class logit and 50 left-endpoint intervals.
3. Rank pixels by the descending signed sum across RGB channels. Replace all three channels together over 20 steps. Zero uses a black pixel, represented by −1 in the flow input space. Blur uses a 31 × 31 Gaussian kernel with sigma 5.
4. Compute the trapezoidal area under the target score curve including both endpoints. Report mean and sample standard deviation over images. Only the probability mode applies softmax at each deletion step.

Use `--limit 10` to test one batch. The adaptive solver integrates a batch jointly. Changes in batch size, device and floating-point precision can affect numerical results.

## Paper map

These scripts implement the studies using available or newly supplied models. The original paper checkpoints are unavailable. The image studies use their own selection rules and checkpoint inputs.

| Paper | Study | Source |
| --- | --- | --- |
| Algorithm 1 and Eq. 11 | Inversion, endpoint correction and path integral | [Core](../core/paths.py) |
| Table 1 | Completeness vs. integration intervals | [Completeness](properties/completeness.py) |
| Table 2 and Figure 6 | Action and attribution stability across seeds | [Seed stability](properties/seed_stability.py) |
| Table 3 and Figures 1, 7–10 | Six methods, metrics and example maps | [Image benchmarks](benchmarks/attribution.py) |
| Figure 2 | Synthetic additive sanity check | [Run script](synthetic_additive_sanity_check/run.py) |
| Figures 3–4 and Table 4 | Gaussian OT, action, field and attribution errors | [Gaussian studies](approximation_stability/gaussian/run_paper_gaussian.py) |
| Figure 5 | Earlier checkpoints against one reference | [Checkpoint study](approximation_stability/checkpoints.py) |
| Table 5 | Optional endpoint ablation | [Ablation](benchmarks/attribution.py) |

### Synthetic additive sanity check

The default run uses 50,000 samples in ten dimensions and compares both estimators with the exact contribution `sin(x_i)` for each coordinate.

```bash
python experiments/synthetic_additive_sanity_check/run.py
```

New runs save plots and error metrics in `runs/synthetic_additive_sanity_check/`. See `convergence_slopes.csv` for the measured orders.

### Gaussian transport

```bash
python -m experiments.approximation_stability.gaussian.run_paper_gaussian --dim 2 --seeds 1 --output runs/figure3
python -m experiments.approximation_stability.gaussian.run_paper_gaussian --dim 10 --seeds 5 --output runs/table4
```

The Gaussian studies train small flows and compare them with analytical OT. The ten-dimensional study includes a stronger 1-RF control. For a CPU smoke test, append `--iterations 2 --n-iters-strong 2 --samples 20 --steps 4 --seeds 1 --device cpu` to the ten-dimensional command, replacing the original seed count.

### Image studies

Replace the example paths below with your data and model files. The [training guide](../training/README.md) describes the expected formats. The public CIFAR-10 flow and classifier are sufficient for Table 5. Table 3 additionally requires a trained DDIM checkpoint. The remaining studies need separate CUB models.

```bash
python run_paper.py table1 --dataset cub --data data/otflow/CUB200_32/test --classifier weights/cub.pth --flows weights/rf2.pth --output runs/table1
python run_paper.py table2 --dataset cub --data data/otflow/CUB200_32/test --classifier weights/cub.pth --flows weights/rf1_a.pth weights/rf1_b.pth weights/rf1_c.pth weights/rf2_a.pth weights/rf2_b.pth weights/rf2_c.pth --output runs/table2
python run_paper.py figure5 --dataset cub --data data/otflow/CUB200_32/test --classifier weights/cub.pth --flows weights/early.pth weights/middle.pth weights/late.pth weights/reference.pth --output runs/figure5
python run_paper.py table3 --dataset cifar --data data/cifar10 --classifier weights/classifier/pytorch_model.bin --flows weights/ema_100000.pth --ddim weights/cifar_ddim.pth --output runs/table3_cifar
python run_paper.py table3 --dataset celeba --data data/otflow/celeba_256 --classifier weights/faces.pth --flows weights/faces_rf.pth --ddim weights/faces_ddim.pth --output runs/table3_faces
python run_paper.py table5 --dataset cifar --data data/cifar10 --classifier weights/classifier/pytorch_model.bin --flows weights/ema_100000.pth --output runs/table5
```

- The image runner shuffles with seed 42 and selects the first 50 **correct** predictions above the confidence threshold by default. Thresholds are 0.6 on CUB and 0.8 on CIFAR-10 and CelebA-HQ. Use `--num-images` and `--seed` to choose your own sample count and seed.
- Use three independent seeds per RF round for Table 2. For Figure 5, use chronological checkpoints from one training run, placing the reference last. Both fields are evaluated at the candidate trajectory states. The output includes global and per-image correlations.
- Flow inputs are 32 × 32 for CIFAR-10 and CUB, and 256 × 256 for CelebA-HQ. Pass `--classifier-size 256` if your CUB classifier requires a larger input. Use `--ema` for a training checkpoint containing a separate EMA state. Standalone EMA exports load directly.
- The six Table 3 methods are SmoothGrad, Guided Backprop, GradientSHAP, Standard IG, DDIM and 1-RF. Table 5 compares Standard IG, 1-RF, and [OTFlow-SHAP (IG version)](../core/README.md#otflow-shap-ig-version). The IG version follows a straight line between the endpoints of the 1-RF path. These paper studies include insertion and other diagnostics. The public `evaluate.py` command stays limited to the two deletion metrics.
- Each run writes `run.json`, `per_image.csv` and `summary.csv` plus applicable plots. The scripts generate new example maps. The original panel image IDs are unavailable.
