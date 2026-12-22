<h1 align="center">From Baselines to Transport Geodesics:<br>Axiomatic Attribution via Optimal Generative Flows</h1>

<p align="center">
  Cenwei Zhang<sup>1,∗</sup>&emsp;
  Lin Zhu<sup>2,∗,†</sup>&emsp;
  Manxi Lin<sup>3</sup>&emsp;
  Lei You<sup>4,†,‡</sup>
</p>

<p align="center">
  <sup>1</sup>The Chinese University of Hong Kong&emsp;
  <sup>2</sup>Aalto University&emsp;
  <sup>3</sup>Technical University of Denmark<br>
  <sup>4</sup>The Maersk Mc-Kinney Moller Institute, University of Southern Denmark
</p>

<p align="center">
  <sub>∗ Equal contribution.&emsp; † Work done while at Technical University of Denmark.&emsp; ‡ Corresponding author.</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2603.05093"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv paper"></a>
</p>

## Abstract

Feature attributions often hide a critical modeling choice: they explain a prediction along a counterfactual path from a reference state to an input. Different baselines, interpolations, and generative trajectories define different paths and can therefore produce different explanations. We study this path ambiguity as a modeling problem. Our central question is whether the path can be chosen by a distribution-level transport process, rather than by a hand-designed interpolation or by the sensitivity geometry of the model being explained. We separate attribution into fixed-path credit allocation and path selection. For a fixed path, we prove that the Aumann–Shapley line integral is the unique attribution rule under fixed-path axioms and coordinate-trace separability. For path selection, we minimize kinetic action over flows that transport a reference distribution to the data distribution, yielding a transport-geodesic attribution principle. We instantiate this framework using Rectified Flow and derive stability bounds quantifying how vector-field approximation errors affect the resulting attributions. Experiments show that Reflow improves cross-seed attribution stability, while learned transport paths yield spatially coherent explanations with competitive deletion faithfulness among the evaluated path-based methods.

```math
\mathrm{Attr}(f,\boldsymbol{x}) =
\underbrace{
  {\color{#3478D4}\boxed{\;\Phi(f,\gamma_{\boldsymbol{x}})\;}}
}_{\substack{\text{Aumann-Shapley}\\\text{credit allocation}}}
\quad\text{with}\quad
\underbrace{
  {\color{#BD6317}\boxed{
    \begin{gathered}
      \;(\rho^\star,\boldsymbol{v}^\star) \in
      \arg\min_{(\rho,\boldsymbol{v}):p_0\to p_1}
      \mathcal{A}(\rho,\boldsymbol{v}),\; \\
      \gamma_{\boldsymbol{x}} = \mathrm{Char}_{\boldsymbol{x}}(\boldsymbol{v}^\star)
    \end{gathered}
  }}
}_{\substack{\text{transport-geodesic}\\\text{path selection}}}
\,.
```

[Datasets](#dataset-downloads) · [Hugging Face checkpoints](https://huggingface.co/Vieeeen/otflow-shap-cifar10-1rf-100k) · [Core algorithm](core/README.md) · [OTFlow-SHAP (IG version)](core/README.md#otflow-shap-ig-version) · [Paper experiments](experiments/README.md#paper-map) · [Training](training/README.md)

## Quick start on CIFAR-10

Run these commands from the repository root with Python 3.12. Both models are ready to use.

```bash
python -m pip install -r requirements.txt
python explain.py --download --index 0
```

The first run downloads CIFAR-10 into `data/cifar10/` and fetches both checkpoints from Hugging Face. The scripts use CUDA when available and otherwise run on CPU.

Open **`runs/explanation.png`** to see the image, the predicted class, and the attribution map. Red marks positive contributions to the predicted class logit and blue marks negative ones. Use `--index` to choose another test image and `--output` to save a new plot.

If you already have CIFAR-10, replace `--download` with `--data /path/to/cifar10`, where the directory contains `cifar-10-batches-py/`.

## Dataset downloads

The CIFAR-10 quick start downloads everything it needs. For a manual download or a different image study, use the links below. All paths are relative to the repository root.

| Dataset | Download | Expected location after preparation |
| --- | --- | --- |
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | [Python archive](https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz) | `data/cifar10/cifar-10-batches-py/` |
| [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) | [CUB_200_2011.tgz](https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1) | `data/otflow/CUB200_32/{train,test}/<class>/` |
| [CelebA-HQ via CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ#celebamask-hq-dataset-downloads) | [CelebAMask-HQ.zip on Google Drive](https://drive.google.com/file/d/1badu11NqxGf6qM3PTTooQDJvQbejgbTv/view) | `data/otflow/celeba_256/` containing `images/` and `labels.csv` |

For CIFAR-10, extract the Python archive into `data/cifar10/`. For CUB and CelebA-HQ, follow the [data preparation instructions](training/README.md#data) to resize images and prepare the splits and labels. The synthetic and Gaussian studies generate their own inputs.

## CIFAR-10 checkpoints on Hugging Face

The original checkpoints from our RTX 3090 experiments were lost. We retrained the 1-RF model from scratch on four NVIDIA GH200 GPUs and released its exponential moving average (EMA) weights at 100,000 steps. We used a publicly available CIFAR-10 ResNet-18 without further training or fine-tuning.

For manual setup, download both files from [Hugging Face](https://huggingface.co/Vieeeen/otflow-shap-cifar10-1rf-100k) and save them relative to the repository root.

| Model | Download | Local path |
| --- | --- | --- |
| Rectified Flow (1-RF) | [`ema_100000.pth`](https://huggingface.co/Vieeeen/otflow-shap-cifar10-1rf-100k/resolve/c790b725377bdcb91b5949aba9d6604f7054d892/ema_100000.pth?download=true) | `weights/ema_100000.pth` |
| ResNet-18 | [`pytorch_model.bin`](https://huggingface.co/Vieeeen/otflow-shap-cifar10-1rf-100k/resolve/c790b725377bdcb91b5949aba9d6604f7054d892/classifier/pytorch_model.bin?download=true) | `weights/classifier/pytorch_model.bin` |

Add `--weights weights` to any `explain.py` or `evaluate.py` command to use these files. Both scripts verify the [checkpoint hashes](cifar10/model_config.json). Once CIFAR-10 is available, this command also checks image selection and runs a single flow forward pass.

```bash
python evaluate.py --weights weights --check-only
```

## Compare Standard IG and OTFlow-SHAP

After the quick start, run a two-image check.

```bash
python evaluate.py --limit 2
```

The [evaluation script](evaluate.py) draws 500 test images without replacement using seed 42 and keeps those with a maximum softmax probability above 0.8, including misclassified images. Both methods explain the original predicted class. Standard Integrated Gradients (IG) follows a straight line from a black image. OTFlow-SHAP uses the learned flow path.

Omit `--limit` to evaluate all retained images. Each command below saves per-image scores to a new CSV file.

```bash
python evaluate.py --output runs/logits.csv
python evaluate.py --score probability --output runs/probabilities.csv
```

The script reports **Deletion Zero** and **Deletion Blur** as mean AUC ± sample standard deviation. Lower AUC is better within each metric and scoring mode. Both modes compute attributions from logits. The probability option applies softmax only during deletion. See the [evaluation protocol](experiments/README.md#cifar-10-release) for details.

**OTFlow-SHAP (IG version)**

> [!NOTE]
> Our method replaces a hand-specified reference-and-path rule with a distribution-level optimal-transport coupling. Under quadratic transport, this coupling supplies an input-conditioned reference endpoint, while the ideal characteristic is the corresponding straight displacement interpolation. Rectified Flow and Reflow provide a scalable approximation to this coupling and its endpoint-conditioned transport.

Under exact quadratic optimal transport, the optimal coupling pairs each input with a reference point. For these fixed endpoints, the path that minimizes kinetic action is the straight line traversed at constant speed. Each feature therefore changes at a constant rate along the path. Its attribution equals the change in its value from the reference to the input multiplied by the average partial derivative of the target score along the line. This is exactly Integrated Gradients (IG) with the reference selected by optimal transport.

In practice, both versions invert the same learned flow to recover a reference for each input. Rectified Flow and Reflow approximate the optimal coupling, and the learned trajectory can still be curved. OTFlow-SHAP follows that trajectory, while the IG version connects the same endpoints with a straight line. The two paths can pass through regions where the classifier's gradients differ, so they can assign different contributions to individual features. Numerical errors in the ODE solve and in the approximation of the path integral can also affect the attributions.

The IG version can speed up attribution by skipping the forward ODE solve. Once the reference is available, it constructs the interpolation points directly and evaluates the classifier's gradients along the straight line. If you have already saved the reference, you can also skip the inverse solve.

[View the IG implementation](core/README.md#otflow-shap-ig-version)

## Use your own models

The flow, classifier, and explainer are independent components. For another dataset, pair your classifier with a compatible Rectified Flow or optimal transport flow trained on that dataset. The [model interface guide](core/README.md) shows how to align image preprocessing, time direction, and velocity outputs.

## Repo structure

```text
otflow-shap/
├── explain.py                            # Explain one CIFAR-10 image
├── evaluate.py                           # Compare Standard IG and OTFlow-SHAP
├── run_paper.py                          # Run image studies with your checkpoints
├── core/
│   ├── paths.py                          # Flow inversion, paths, and attribution
│   └── field.py                          # NCSN++ velocity field adapter
├── cifar10/
│   ├── release.py                        # Load checkpoints and select test images
│   └── model_config.json                 # Model settings and checkpoint hashes
├── experiments/
│   ├── properties/                       # Completeness and stability across seeds
│   ├── approximation_stability/          # Gaussian and checkpoint studies
│   ├── synthetic_additive_sanity_check/  # Left and midpoint quadrature
│   ├── benchmarks/                       # Attribution methods and deletion tests
│   └── metrics.py                        # Shared evaluation metrics
├── training/
│   ├── flow/                             # Rectified Flow and Reflow
│   ├── diffusion/                        # DDIM baseline
│   └── classifier/                       # ResNet-18 classifiers
├── tests/                                # CPU tests with synthetic inputs
└── requirements.txt                      # Python dependencies
```

See the [experiment guide](experiments/README.md#paper-map) for commands and checkpoints by table and figure, and the [training guide](training/README.md) for dataset layouts and model training. The synthetic and Gaussian studies run without pretrained checkpoints.

## Tests

Run the CPU tests without downloading datasets or checkpoints.

```bash
python -m unittest discover -s tests -v
```

## Citation

```bibtex
@inproceedings{zhang2026otflowshap,
  title={From Baselines to Transport Geodesics: Axiomatic Attribution via Optimal Generative Flows},
  author={Cenwei Zhang and Lin Zhu and Manxi Lin and Lei You},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
  year={2026},
}
```
