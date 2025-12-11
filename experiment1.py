#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Experiment 1: Comparison of Different Reference Data for SHAP Explanation

Experiment Design:
- Original Image: /work3/s232291/Diffushap/data/CUB50_test/gt/origin.png

Experiment 1A: Blur vs BaselineSHAP (using 5noise.jpg as reference)
  1. Compute SHAP values
  2. Deletion experiment (background: 20pct noise)
  3. Insertion experiment (background: 20pct noise)
  4. Compute AUC

Experiment 1B: Gaussian vs BaselineSHAP (using 5noise.jpg as reference)
  1. Compute SHAP values
  2. Deletion experiment (background: Gaussian blur)
  3. Insertion experiment (background: Gaussian blur)
  4. Compute AUC
"""

import torch
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import shap
from PIL import Image
from scipy.ndimage import gaussian_filter
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import auc

# GPU settings
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# ============================================================
# Helper Functions
# ============================================================

def load_and_preprocess_image(path, transform):
    """Load and preprocess a single image"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    img = Image.open(path).convert('RGB')
    return transform(img).unsqueeze(0)  # (1, 3, H, W)

def predict_fn(model, device):
    """Create prediction function"""
    def predict(img_numpy):
        """Prediction function for SHAP: input numpy, output tensor logits"""
        img_tensor = torch.tensor(img_numpy).float()
        # Handle dimension order automatically
        if img_tensor.dim() == 4 and img_tensor.shape[-1] == 3:  # NHWC -> NCHW
            img_tensor = img_tensor.permute(0, 3, 1, 2)
        img_tensor = img_tensor.to(device)
        with torch.no_grad():
            return model(img_tensor)
    return predict

def compute_shap_values(X_nhwc, predict, masker, class_names, n_evals=5000):
    """Compute SHAP values"""
    print(f"  Computing SHAP values with {n_evals} evaluations...")
    explainer = shap.Explainer(predict, masker, output_names=class_names)

    shap_values = explainer(
        X_nhwc,
        max_evals=n_evals,
        batch_size=64,
        outputs=shap.Explanation.argsort.flip[:1]  # Only compute top-1 class
    )

    # Extract importance scores (average over RGB channels)
    # shap_values.values shape: (batch, H, W, C, num_classes) or (batch, H, W, C)
    print(f"  SHAP values shape: {shap_values.values.shape}")

    # Handle different SHAP output formats
    if shap_values.values.ndim == 5:
        # (batch, H, W, C, num_classes) -> take first class
        importance = np.mean(shap_values.values[0, :, :, :, 0], axis=-1)  # (H, W)
    elif shap_values.values.ndim == 4:
        # (batch, H, W, C) -> average over channels
        importance = np.mean(shap_values.values[0], axis=-1)  # (H, W)
    else:
        raise ValueError(f"Unexpected SHAP values shape: {shap_values.values.shape}")

    print(f"  Importance shape: {importance.shape}")
    print(f"  Positive pixels: {(importance > 0).sum()} / {importance.size} ({(importance > 0).sum()/importance.size*100:.1f}%)")
    print(f"  Negative pixels: {(importance < 0).sum()} / {importance.size} ({(importance < 0).sum()/importance.size*100:.1f}%)")
    print(f"  Importance range: [{importance.min():.6f}, {importance.max():.6f}]")

    return shap_values, importance

def deletion_experiment(X_nhwc, importance, background, predict, target_class, num_steps=50):
    """
    Deletion experiment: progressively delete most important pixels and observe prediction probability

    Args:
        X_nhwc: Original image (1, H, W, C)
        importance: Pixel importance (H, W)
        background: Background image (1, H, W, C) or single RGB value
        predict: Prediction function
        target_class: Target class index
        num_steps: Number of deletion steps

    Returns:
        scores: Prediction probability at each step
        percentages: Percentage of pixels deleted at each step
    """
    H, W = importance.shape
    total_pixels = H * W

    # Sort pixels by importance (high to low)
    pixel_indices = np.argsort(importance.flatten())[::-1]

    # Initialize
    current_img = X_nhwc.copy()
    scores = []
    percentages = []

    # If background is an image, ensure shape matches
    if isinstance(background, np.ndarray) and background.ndim == 4:
        bg_flat = background[0].reshape(-1, 3)
    else:
        # Single color value
        bg_flat = np.tile(background, (total_pixels, 1))

    # Delete pixels at each step
    pixels_per_step = max(1, total_pixels // num_steps)

    for step in range(num_steps + 1):
        # Predict current image
        pred = predict(current_img)
        prob = torch.softmax(pred, dim=1).cpu().numpy()[0]
        scores.append(prob[target_class])
        percentages.append(step / num_steps)

        if step < num_steps:
            # Delete next batch of pixels
            start_idx = step * pixels_per_step
            end_idx = min((step + 1) * pixels_per_step, total_pixels)
            pixels_to_delete = pixel_indices[start_idx:end_idx]

            # Replace these pixels with background
            img_flat = current_img[0].reshape(-1, 3)
            for pix_idx in pixels_to_delete:
                if isinstance(background, np.ndarray) and background.ndim == 4:
                    img_flat[pix_idx] = bg_flat[pix_idx]
                else:
                    img_flat[pix_idx] = background

            current_img[0] = img_flat.reshape(H, W, 3)

    return np.array(scores), np.array(percentages)

def insertion_experiment(background, importance, X_nhwc, predict, target_class, num_steps=50):
    """
    Insertion experiment: start from background and progressively insert most important pixels

    Args:
        background: Background image (1, H, W, C) or single RGB value
        importance: Pixel importance (H, W)
        X_nhwc: Original image (1, H, W, C)
        predict: Prediction function
        target_class: Target class index
        num_steps: Number of insertion steps

    Returns:
        scores: Prediction probability at each step
        percentages: Percentage of pixels inserted at each step
    """
    H, W = importance.shape
    total_pixels = H * W

    # Sort pixels by importance (high to low)
    pixel_indices = np.argsort(importance.flatten())[::-1]

    # Initialize with background
    if isinstance(background, np.ndarray) and background.ndim == 4:
        current_img = background.copy()
    else:
        current_img = np.zeros_like(X_nhwc)
        current_img[:] = background

    scores = []
    percentages = []

    # Flatten original image
    orig_flat = X_nhwc[0].reshape(-1, 3)

    # Insert pixels at each step
    pixels_per_step = max(1, total_pixels // num_steps)

    for step in range(num_steps + 1):
        # Predict current image
        pred = predict(current_img)
        prob = torch.softmax(pred, dim=1).cpu().numpy()[0]
        scores.append(prob[target_class])
        percentages.append(step / num_steps)

        if step < num_steps:
            # Insert next batch of pixels
            start_idx = step * pixels_per_step
            end_idx = min((step + 1) * pixels_per_step, total_pixels)
            pixels_to_insert = pixel_indices[start_idx:end_idx]

            # Replace these pixels with original pixels
            img_flat = current_img[0].reshape(-1, 3)
            for pix_idx in pixels_to_insert:
                img_flat[pix_idx] = orig_flat[pix_idx]

            current_img[0] = img_flat.reshape(H, W, 3)

    return np.array(scores), np.array(percentages)

def plot_deletion_insertion_curves(del_scores, ins_scores, percentages, method_name, save_path):
    """Plot deletion and insertion curves"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Deletion curve
    ax1.plot(percentages, del_scores, 'r-', linewidth=2, label='Deletion')
    ax1.set_xlabel('Fraction of Pixels Deleted', fontsize=12)
    ax1.set_ylabel('Prediction Probability', fontsize=12)
    ax1.set_title(f'Deletion Experiment - {method_name}', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Calculate deletion AUC
    del_auc = auc(percentages, del_scores)
    ax1.text(0.5, 0.95, f'AUC = {del_auc:.4f}',
             transform=ax1.transAxes, ha='center', va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Insertion curve
    ax2.plot(percentages, ins_scores, 'g-', linewidth=2, label='Insertion')
    ax2.set_xlabel('Fraction of Pixels Inserted', fontsize=12)
    ax2.set_ylabel('Prediction Probability', fontsize=12)
    ax2.set_title(f'Insertion Experiment - {method_name}', fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # Calculate insertion AUC
    ins_auc = auc(percentages, ins_scores)
    ax2.text(0.5, 0.95, f'AUC = {ins_auc:.4f}',
             transform=ax2.transAxes, ha='center', va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return del_auc, ins_auc

def apply_gaussian_blur(img_nhwc, sigma=10):
    """Apply Gaussian blur to image"""
    blurred = np.zeros_like(img_nhwc)
    for c in range(img_nhwc.shape[-1]):
        blurred[0, :, :, c] = gaussian_filter(img_nhwc[0, :, :, c], sigma=sigma)
    return blurred

# ============================================================
# Main Experiment Functions
# ============================================================

def run_experiment_1A(device, transform, inv_transform, class_names):
    """
    Experiment 1A: Blur vs Multiple BaselineSHAP References
    Background for deletion/insertion: 20pct noise
    Tests BaselineSHAP with 5 different noise levels: 5%, 10%, 20%, 50%, 80%
    """
    print("\n" + "=" * 80)
    print("Experiment 1A: Blur vs Multiple BaselineSHAP References (Background: 20pct noise)")
    print("=" * 80)

    # Load images
    img_path = "/work3/s232291/Diffushap/data/CUB50_test/gt/origin.png"

    # Multiple reference paths for BaselineSHAP
    ref_paths = [
        "/work3/s232291/Diffushap/data/CUB50_test/ref/5noise.jpg",
        "/work3/s232291/Diffushap/data/CUB50_test/ref/10noise.jpg",
        "/work3/s232291/Diffushap/data/CUB50_test/ref/20noise.jpg",
        "/work3/s232291/Diffushap/data/CUB50_test/ref/50noise.jpg",
        "/work3/s232291/Diffushap/data/CUB50_test/ref/80noise.jpg"
    ]

    bg_path = "/work3/s232291/Diffushap/data/CUB50_test/gaussian_ref/Black_Footed_Albatross_0063_796141_noise_20pct.png"

    print(f"\nLoading images:")
    print(f"  Original: {img_path}")
    print(f"  BaselineSHAP references: {len(ref_paths)} noise images")
    for i, ref_path in enumerate(ref_paths):
        print(f"    {i+1}. {os.path.basename(ref_path)}")
    print(f"  Background (deletion/insertion): {bg_path}")

    X = load_and_preprocess_image(img_path, transform)
    X_nhwc = X.permute(0, 2, 3, 1).cpu().numpy()

    bg_tensor = load_and_preprocess_image(bg_path, transform)
    bg_nhwc = bg_tensor.permute(0, 2, 3, 1).cpu().numpy()

    # Load model
    print("\nLoading model...")
    model = torchvision.models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, 50)
    state_dict = torch.load("./weights/resnet_cub50.pth", map_location=device)
    new_state_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()

    predict = predict_fn(model, device)

    # Predict target class
    logits = predict(X_nhwc)
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    target_class = np.argmax(probs)
    print(f"\nTarget class: {target_class} ({class_names[target_class]})")
    print(f"Confidence: {probs[0, target_class]:.4f}")

    results = {}

    # ========== Method 1: Blur ==========
    print("\n" + "-" * 80)
    print("Method 1: Blur Masker")
    print("-" * 80)

    blur_masker = shap.maskers.Image("blur(64,64)", X_nhwc[0].shape)
    shap_values_blur, importance_blur = compute_shap_values(
        X_nhwc, predict, blur_masker, class_names, n_evals=5000
    )

    print("  Running deletion experiment...")
    del_scores_blur, del_pct = deletion_experiment(
        X_nhwc, importance_blur, bg_nhwc, predict, target_class, num_steps=50
    )

    print("  Running insertion experiment...")
    ins_scores_blur, ins_pct = insertion_experiment(
        bg_nhwc, importance_blur, X_nhwc, predict, target_class, num_steps=50
    )

    # Save curves
    save_path_blur = "./experiment_results/exp1A_blur_curves.png"
    os.makedirs("./experiment_results", exist_ok=True)
    del_auc_blur, ins_auc_blur = plot_deletion_insertion_curves(
        del_scores_blur, ins_scores_blur, del_pct,
        "Blur", save_path_blur
    )

    results['Blur'] = {
        'deletion_auc': del_auc_blur,
        'insertion_auc': ins_auc_blur,
        'importance': importance_blur
    }

    print(f"  Deletion AUC: {del_auc_blur:.4f}")
    print(f"  Insertion AUC: {ins_auc_blur:.4f}")

    # ========== Method 2: BaselineSHAP with multiple references ==========
    for i, ref_path in enumerate(ref_paths):
        ref_name = os.path.basename(ref_path).replace('.jpg', '')
        print("\n" + "-" * 80)
        print(f"Method 2-{i+1}: BaselineSHAP ({ref_name})")
        print("-" * 80)

        # Load reference image
        ref_tensor = load_and_preprocess_image(ref_path, transform)
        ref_nhwc = ref_tensor.permute(0, 2, 3, 1).cpu().numpy()

        # Compute SHAP
        baseline_masker = shap.maskers.Image(ref_nhwc[0], X_nhwc[0].shape)
        shap_values_baseline, importance_baseline = compute_shap_values(
            X_nhwc, predict, baseline_masker, class_names, n_evals=5000
        )

        print("  Running deletion experiment...")
        del_scores_baseline, _ = deletion_experiment(
            X_nhwc, importance_baseline, bg_nhwc, predict, target_class, num_steps=50
        )

        print("  Running insertion experiment...")
        ins_scores_baseline, _ = insertion_experiment(
            bg_nhwc, importance_baseline, X_nhwc, predict, target_class, num_steps=50
        )

        # Save curves
        save_path_baseline = f"./experiment_results/exp1A_baselineshap_{ref_name}_curves.png"
        del_auc_baseline, ins_auc_baseline = plot_deletion_insertion_curves(
            del_scores_baseline, ins_scores_baseline, ins_pct,
            f"BaselineSHAP ({ref_name})", save_path_baseline
        )

        results[f'BaselineSHAP_{ref_name}'] = {
            'deletion_auc': del_auc_baseline,
            'insertion_auc': ins_auc_baseline,
            'importance': importance_baseline
        }

        print(f"  Deletion AUC: {del_auc_baseline:.4f}")
        print(f"  Insertion AUC: {ins_auc_baseline:.4f}")

    return results

def run_experiment_1B(device, transform, inv_transform, class_names):
    """
    Experiment 1B: Gaussian vs Multiple BaselineSHAP References
    Background for deletion/insertion: Gaussian blur
    Tests BaselineSHAP with 5 different noise levels: 5%, 10%, 20%, 50%, 80%
    """
    print("\n" + "=" * 80)
    print("Experiment 1B: Gaussian vs Multiple BaselineSHAP References (Background: Gaussian Blur)")
    print("=" * 80)

    # Load images
    img_path = "/work3/s232291/Diffushap/data/CUB50_test/gt/origin.png"

    # Multiple reference paths for BaselineSHAP
    ref_paths = [
        "/work3/s232291/Diffushap/data/CUB50_test/ref/5noise.jpg",
        "/work3/s232291/Diffushap/data/CUB50_test/ref/10noise.jpg",
        "/work3/s232291/Diffushap/data/CUB50_test/ref/20noise.jpg",
        "/work3/s232291/Diffushap/data/CUB50_test/ref/50noise.jpg",
        "/work3/s232291/Diffushap/data/CUB50_test/ref/80noise.jpg"
    ]

    ref_path_gaussian = "/work3/s232291/Diffushap/data/CUB50_test/gaussian_ref/Black_Footed_Albatross_0063_796141_noise_10pct.png"

    print(f"\nLoading images:")
    print(f"  Original: {img_path}")
    print(f"  Reference (Gaussian): {ref_path_gaussian}")
    print(f"  BaselineSHAP references: {len(ref_paths)} noise images")
    for i, ref_path in enumerate(ref_paths):
        print(f"    {i+1}. {os.path.basename(ref_path)}")
    print(f"  Background (deletion/insertion): Gaussian Blur (sigma=10)")

    X = load_and_preprocess_image(img_path, transform)
    X_nhwc = X.permute(0, 2, 3, 1).cpu().numpy()

    ref_gaussian_tensor = load_and_preprocess_image(ref_path_gaussian, transform)
    ref_gaussian_nhwc = ref_gaussian_tensor.permute(0, 2, 3, 1).cpu().numpy()

    # Generate Gaussian blurred background
    bg_gaussian = apply_gaussian_blur(X_nhwc, sigma=10)

    # Load model
    print("\nLoading model...")
    model = torchvision.models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, 50)
    state_dict = torch.load("./weights/resnet_cub50.pth", map_location=device)
    new_state_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()

    predict = predict_fn(model, device)

    # Predict target class
    logits = predict(X_nhwc)
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    target_class = np.argmax(probs)
    print(f"\nTarget class: {target_class} ({class_names[target_class]})")
    print(f"Confidence: {probs[0, target_class]:.4f}")

    results = {}

    # ========== Method 1: Gaussian (using 10pct noise as reference) ==========
    print("\n" + "-" * 80)
    print("Method 1: Gaussian (10pct noise)")
    print("-" * 80)

    gaussian_masker = shap.maskers.Image(ref_gaussian_nhwc[0], X_nhwc[0].shape)
    shap_values_gaussian, importance_gaussian = compute_shap_values(
        X_nhwc, predict, gaussian_masker, class_names, n_evals=5000
    )

    print("  Running deletion experiment...")
    del_scores_gaussian, del_pct = deletion_experiment(
        X_nhwc, importance_gaussian, bg_gaussian, predict, target_class, num_steps=50
    )

    print("  Running insertion experiment...")
    ins_scores_gaussian, ins_pct = insertion_experiment(
        bg_gaussian, importance_gaussian, X_nhwc, predict, target_class, num_steps=50
    )

    # Save curves
    save_path_gaussian = "./experiment_results/exp1B_gaussian_curves.png"
    os.makedirs("./experiment_results", exist_ok=True)
    del_auc_gaussian, ins_auc_gaussian = plot_deletion_insertion_curves(
        del_scores_gaussian, ins_scores_gaussian, del_pct,
        "Gaussian", save_path_gaussian
    )

    results['Gaussian'] = {
        'deletion_auc': del_auc_gaussian,
        'insertion_auc': ins_auc_gaussian,
        'importance': importance_gaussian
    }

    print(f"  Deletion AUC: {del_auc_gaussian:.4f}")
    print(f"  Insertion AUC: {ins_auc_gaussian:.4f}")

    # ========== Method 2: BaselineSHAP with multiple references ==========
    for i, ref_path in enumerate(ref_paths):
        ref_name = os.path.basename(ref_path).replace('.jpg', '')
        print("\n" + "-" * 80)
        print(f"Method 2-{i+1}: BaselineSHAP ({ref_name})")
        print("-" * 80)

        # Load reference image
        ref_tensor = load_and_preprocess_image(ref_path, transform)
        ref_nhwc = ref_tensor.permute(0, 2, 3, 1).cpu().numpy()

        # Compute SHAP
        baseline_masker = shap.maskers.Image(ref_nhwc[0], X_nhwc[0].shape)
        shap_values_baseline, importance_baseline = compute_shap_values(
            X_nhwc, predict, baseline_masker, class_names, n_evals=5000
        )

        print("  Running deletion experiment...")
        del_scores_baseline, _ = deletion_experiment(
            X_nhwc, importance_baseline, bg_gaussian, predict, target_class, num_steps=50
        )

        print("  Running insertion experiment...")
        ins_scores_baseline, _ = insertion_experiment(
            bg_gaussian, importance_baseline, X_nhwc, predict, target_class, num_steps=50
        )

        # Save curves
        save_path_baseline = f"./experiment_results/exp1B_baselineshap_{ref_name}_curves.png"
        del_auc_baseline, ins_auc_baseline = plot_deletion_insertion_curves(
            del_scores_baseline, ins_scores_baseline, ins_pct,
            f"BaselineSHAP ({ref_name})", save_path_baseline
        )

        results[f'BaselineSHAP_{ref_name}'] = {
            'deletion_auc': del_auc_baseline,
            'insertion_auc': ins_auc_baseline,
            'importance': importance_baseline
        }

        print(f"  Deletion AUC: {del_auc_baseline:.4f}")
        print(f"  Insertion AUC: {ins_auc_baseline:.4f}")


    return results

# ============================================================
# Main Function
# ============================================================

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Data preprocessing
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    inv_transform = transforms.Compose([
        transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        ),
    ])

    # Load class names
    try:
        cub50_dataset = ImageFolder(root="./data/CUB50_crop/train", transform=transform)
        class_names = [name.split('.', 1)[1].replace('_', ' ') if '.' in name else name.replace('_', ' ')
                       for name in cub50_dataset.classes]
    except:
        print("Warning: Could not load dataset metadata. Using dummy class names.")
        class_names = [f"Class {i}" for i in range(50)]

    # Run experiments
    print("\n" + "=" * 80)
    print("Starting Experiment 1: Comparison of Different Reference Data")
    print("=" * 80)

    # Experiment 1A
    results_1A = run_experiment_1A(device, transform, inv_transform, class_names)

    # Experiment 1B
    results_1B = run_experiment_1B(device, transform, inv_transform, class_names)

    # ========== Summary Report ==========
    print("\n" + "=" * 80)
    print("Experiment 1 Summary Report")
    print("=" * 80)

    print("\nExperiment 1A: Blur vs Multiple BaselineSHAP References (Background: 20pct noise)")
    print("-" * 80)
    print(f"Blur:")
    print(f"  Deletion AUC: {results_1A['Blur']['deletion_auc']:.4f}")
    print(f"  Insertion AUC: {results_1A['Blur']['insertion_auc']:.4f}")

    print(f"\nBaselineSHAP with different noise levels:")
    for key in results_1A.keys():
        if key.startswith('BaselineSHAP_'):
            ref_name = key.replace('BaselineSHAP_', '')
            print(f"  {ref_name}:")
            print(f"    Deletion AUC: {results_1A[key]['deletion_auc']:.4f}")
            print(f"    Insertion AUC: {results_1A[key]['insertion_auc']:.4f}")

    print("\nExperiment 1B: Gaussian vs Multiple BaselineSHAP References (Background: Gaussian Blur)")
    print("-" * 80)
    print(f"Gaussian:")
    print(f"  Deletion AUC: {results_1B['Gaussian']['deletion_auc']:.4f}")
    print(f"  Insertion AUC: {results_1B['Gaussian']['insertion_auc']:.4f}")

    print(f"\nBaselineSHAP with different noise levels:")
    for key in results_1B.keys():
        if key.startswith('BaselineSHAP_'):
            ref_name = key.replace('BaselineSHAP_', '')
            print(f"  {ref_name}:")
            print(f"    Deletion AUC: {results_1B[key]['deletion_auc']:.4f}")
            print(f"    Insertion AUC: {results_1B[key]['insertion_auc']:.4f}")

    print("\n" + "=" * 80)
    print("Experiments completed! All results saved to ./experiment_results/")
    print("=" * 80)

    # Save numerical results to file
    with open("./experiment_results/exp1_results.txt", "w") as f:
        f.write("=" * 80 + "\n")
        f.write("Experiment 1 Results Report\n")
        f.write("=" * 80 + "\n\n")

        f.write("Experiment 1A: Blur vs Multiple BaselineSHAP References (Background: 20pct noise)\n")
        f.write("-" * 80 + "\n")
        f.write(f"Blur:\n")
        f.write(f"  Deletion AUC: {results_1A['Blur']['deletion_auc']:.4f}\n")
        f.write(f"  Insertion AUC: {results_1A['Blur']['insertion_auc']:.4f}\n\n")

        f.write(f"BaselineSHAP with different noise levels:\n")
        for key in sorted(results_1A.keys()):
            if key.startswith('BaselineSHAP_'):
                ref_name = key.replace('BaselineSHAP_', '')
                f.write(f"  {ref_name}:\n")
                f.write(f"    Deletion AUC: {results_1A[key]['deletion_auc']:.4f}\n")
                f.write(f"    Insertion AUC: {results_1A[key]['insertion_auc']:.4f}\n")
        f.write("\n")

        f.write("Experiment 1B: Gaussian vs Multiple BaselineSHAP References (Background: Gaussian Blur)\n")
        f.write("-" * 80 + "\n")
        f.write(f"Gaussian:\n")
        f.write(f"  Deletion AUC: {results_1B['Gaussian']['deletion_auc']:.4f}\n")
        f.write(f"  Insertion AUC: {results_1B['Gaussian']['insertion_auc']:.4f}\n\n")

        f.write(f"BaselineSHAP with different noise levels:\n")
        for key in sorted(results_1B.keys()):
            if key.startswith('BaselineSHAP_'):
                ref_name = key.replace('BaselineSHAP_', '')
                f.write(f"  {ref_name}:\n")
                f.write(f"    Deletion AUC: {results_1B[key]['deletion_auc']:.4f}\n")
                f.write(f"    Insertion AUC: {results_1B[key]['insertion_auc']:.4f}\n")

    print("\nNumerical results saved to: ./experiment_results/exp1_results.txt")

    # Save detailed BaselineSHAP comparison to a separate file
    with open("./experiment_results/exp1A_baselineshap_comparison.txt", "w") as f:
        f.write("=" * 80 + "\n")
        f.write("Experiment 1A: BaselineSHAP with Multiple Noise References\n")
        f.write("Detailed Comparison Report\n")
        f.write("=" * 80 + "\n\n")

        f.write("Configuration:\n")
        f.write(f"  Original image: origin.png\n")
        f.write(f"  Background for deletion/insertion: Black_Footed_Albatross_0063_796141_noise_20pct.png\n")
        f.write(f"  Number of SHAP evaluations: 5000\n")
        f.write(f"  Number of deletion/insertion steps: 50\n\n")

        f.write("=" * 80 + "\n")
        f.write("Results Summary\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"{'Reference':<20} {'Deletion AUC':>15} {'Insertion AUC':>15}\n")
        f.write("-" * 80 + "\n")

        # Blur
        f.write(f"{'Blur':<20} {results_1A['Blur']['deletion_auc']:>15.4f} {results_1A['Blur']['insertion_auc']:>15.4f}\n")

        # BaselineSHAP references
        for key in sorted(results_1A.keys()):
            if key.startswith('BaselineSHAP_'):
                ref_name = key.replace('BaselineSHAP_', '')
                f.write(f"{ref_name:<20} {results_1A[key]['deletion_auc']:>15.4f} {results_1A[key]['insertion_auc']:>15.4f}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("Interpretation Guide:\n")
        f.write("=" * 80 + "\n")
        f.write("Deletion AUC: Lower is better (good explanations cause rapid probability drop)\n")
        f.write("Insertion AUC: Higher is better (good explanations cause rapid probability rise)\n")

    print("BaselineSHAP comparison saved to: ./experiment_results/exp1A_baselineshap_comparison.txt")

    # Save detailed BaselineSHAP comparison for Experiment 1B
    with open("./experiment_results/exp1B_baselineshap_comparison.txt", "w") as f:
        f.write("=" * 80 + "\n")
        f.write("Experiment 1B: BaselineSHAP with Multiple Noise References\n")
        f.write("Detailed Comparison Report\n")
        f.write("=" * 80 + "\n\n")

        f.write("Configuration:\n")
        f.write(f"  Original image: origin.png\n")
        f.write(f"  Background for deletion/insertion: Gaussian blur (sigma=10)\n")
        f.write(f"  Number of SHAP evaluations: 5000\n")
        f.write(f"  Number of deletion/insertion steps: 50\n\n")

        f.write("=" * 80 + "\n")
        f.write("Results Summary\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"{'Reference':<20} {'Deletion AUC':>15} {'Insertion AUC':>15}\n")
        f.write("-" * 80 + "\n")

        # Gaussian
        f.write(f"{'Gaussian (10pct)':<20} {results_1B['Gaussian']['deletion_auc']:>15.4f} {results_1B['Gaussian']['insertion_auc']:>15.4f}\n")

        # BaselineSHAP references
        for key in sorted(results_1B.keys()):
            if key.startswith('BaselineSHAP_'):
                ref_name = key.replace('BaselineSHAP_', '')
                f.write(f"{ref_name:<20} {results_1B[key]['deletion_auc']:>15.4f} {results_1B[key]['insertion_auc']:>15.4f}\n")

        f.write("\n" + "=" * 80 + "\n")
        f.write("Interpretation Guide:\n")
        f.write("=" * 80 + "\n")
        f.write("Deletion AUC: Lower is better (good explanations cause rapid probability drop)\n")
        f.write("Insertion AUC: Higher is better (good explanations cause rapid probability rise)\n")

    print("BaselineSHAP comparison saved to: ./experiment_results/exp1B_baselineshap_comparison.txt")

if __name__ == "__main__":
    main()
