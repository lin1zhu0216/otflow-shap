#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Experiment 2: Mean Aggregation of Feature Attributions from Multiple BaselineSHAP References

Experiment Design:
- Original Image: /work3/s232291/Diffushap/data/CUB50_test/gt/origin.png
- Reference Data: 5 noise images (5noise, 10noise, 20noise, 50noise, 80noise)
- Method: BaselineSHAP with each reference image
- Aggregate: Take mean of all 5 feature attributions to get consensus importance
- Perform deletion/insertion experiments on mean importance map
- Background for deletion/insertion: 20pct noise image
"""

import torch
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import shap
from PIL import Image
from scipy.ndimage import gaussian_filter
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from sklearn.metrics import auc

# GPU settings
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Create SHAP-style diverging colormap (blue-white-red)
def create_shap_colormap_diverging():
    """Create a diverging blue-white-red colormap"""
    colors = [
        "#1E88E5",  # Strong blue (most negative)
        "#A5D8FF",  # Light blue (slightly negative)
        "#ffffff",  # White (zero)
        "#FFB3C1",  # Light pink (slightly positive)
        "#FF0D57"   # Strong red (most positive)
    ]
    n_bins = 256
    cmap = mcolors.LinearSegmentedColormap.from_list("shap_div", colors, N=n_bins)
    return cmap

# Create colormap with white centered at zero
def get_shap_colormap_and_norm(data):
    """
    Create colormap and normalization that centers white at zero
    Args:
        data: numpy array of values
    Returns:
        cmap, norm: colormap and normalization
    """
    colors = [
        "#1E88E5",  # Strong blue (most negative)
        "#A5D8FF",  # Light blue (slightly negative)
        "#ffffff",  # White (zero)
        "#FFB3C1",  # Light pink (slightly positive)
        "#FF0D57"   # Strong red (most positive)
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list("shap", colors, N=256)

    # Use TwoSlopeNorm to center white at zero
    vmin, vmax = data.min(), data.max()
    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

    return cmap, norm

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

def aggregate_importance_maps(importance_maps):
    """
    Aggregate multiple importance maps by taking their mean

    Args:
        importance_maps: List of importance maps, each of shape (H, W)

    Returns:
        mean_importance: Mean importance map (H, W)
    """
    H, W = importance_maps[0].shape
    total_pixels = H * W

    print(f"\n  Aggregating {len(importance_maps)} importance maps by taking mean...")

    # Show statistics for each individual map
    for i, imp_map in enumerate(importance_maps):
        mean_val = np.mean(imp_map)
        std_val = np.std(imp_map)
        max_val = np.max(imp_map)
        num_nonzero = np.sum(imp_map > 1e-6)
        print(f"    Reference {i+1}: mean={mean_val:.6f}, std={std_val:.6f}, max={max_val:.6f}, non-zero={num_nonzero} ({num_nonzero/total_pixels*100:.2f}%)")

    # Calculate mean importance across all maps
    mean_importance = np.mean(importance_maps, axis=0)  # (H, W)

    mean_val = np.mean(mean_importance)
    std_val = np.std(mean_importance)
    max_val = np.max(mean_importance)
    num_nonzero = np.sum(mean_importance > 1e-6)

    print(f"\n  Mean importance map: mean={mean_val:.6f}, std={std_val:.6f}, max={max_val:.6f}, non-zero={num_nonzero} ({num_nonzero/total_pixels*100:.2f}%)")

    return mean_importance

def deletion_experiment(X_nhwc, importance, background, predict, target_class, num_steps=50):
    """
    Deletion experiment: progressively delete most important pixels

    Args:
        X_nhwc: Original image (1, H, W, C)
        importance: Pixel importance (H, W)
        background: Background image (1, H, W, C)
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

    print(f"  Deleting all {total_pixels} pixels in {num_steps} steps...")

    # Initialize
    current_img = X_nhwc.copy()
    scores = []
    percentages = []

    bg_flat = background[0].reshape(-1, 3)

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
                img_flat[pix_idx] = bg_flat[pix_idx]

            current_img[0] = img_flat.reshape(H, W, 3)

    return np.array(scores), np.array(percentages)

def insertion_experiment(background, importance, X_nhwc, predict, target_class, num_steps=50):
    """
    Insertion experiment: progressively insert most important pixels

    Args:
        background: Background image (1, H, W, C)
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

    print(f"  Inserting all {total_pixels} pixels in {num_steps} steps...")

    # Initialize with background
    current_img = background.copy()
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

def plot_deletion_insertion_curves(del_scores, ins_scores, percentages, save_path, bg_name=""):
    """Plot deletion and insertion curves"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Deletion curve
    ax1.plot(percentages, del_scores, 'r-', linewidth=2, label='Deletion')
    ax1.set_xlabel('Fraction of Pixels Deleted', fontsize=12)
    ax1.set_ylabel('Prediction Probability', fontsize=12)
    ax1.set_title(f'Deletion Experiment - Mean Importance\n({bg_name})', fontsize=14)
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
    ax2.set_title(f'Insertion Experiment - Mean Importance\n({bg_name})', fontsize=14)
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
# Main Experiment Function
# ============================================================

def run_experiment_2(device, transform, inv_transform, class_names):
    """
    Experiment 2: Mean Aggregation of Feature Attributions from Multiple References
    """
    print("\n" + "=" * 80)
    print("Experiment 2: Mean Aggregation of Feature Attributions")
    print("=" * 80)

    # Load images
    img_path = "/work3/s232291/Diffushap/data/CUB50_test/gt/origin.png"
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
    print(f"  References: {len(ref_paths)} noise images")
    for i, ref_path in enumerate(ref_paths):
        print(f"    {i+1}. {os.path.basename(ref_path)}")
    print(f"  Background (deletion/insertion): {os.path.basename(bg_path)}")

    # Load original image
    X = load_and_preprocess_image(img_path, transform)
    X_nhwc = X.permute(0, 2, 3, 1).cpu().numpy()

    # Load background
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

    # ========== Step 1: Compute SHAP for each reference ==========
    print("\n" + "=" * 80)
    print("Step 1: Computing SHAP values for each reference image")
    print("=" * 80)

    importance_maps = []
    shap_values_list = []

    for i, ref_path in enumerate(ref_paths):
        print(f"\n[{i+1}/{len(ref_paths)}] Reference: {os.path.basename(ref_path)}")
        print("-" * 80)

        # Load reference image
        ref_tensor = load_and_preprocess_image(ref_path, transform)
        ref_nhwc = ref_tensor.permute(0, 2, 3, 1).cpu().numpy()

        # Create masker
        masker = shap.maskers.Image(ref_nhwc[0], X_nhwc[0].shape)

        # Compute SHAP values
        shap_values, importance = compute_shap_values(
            X_nhwc, predict, masker, class_names, n_evals=5000
        )

        importance_maps.append(importance)
        shap_values_list.append(shap_values)

    # ========== Step 2: Aggregate importance maps by taking mean ==========
    print("\n" + "=" * 80)
    print("Step 2: Aggregating importance maps by taking mean")
    print("=" * 80)

    # Aggregate: take mean of all importance maps
    mean_importance = aggregate_importance_maps(importance_maps)

    # Generate Gaussian blur background
    print("\nGenerating Gaussian blur background...")
    bg_blur = apply_gaussian_blur(X_nhwc, sigma=10)

    results = {}

    # ========== Experiment A: Using 20pct noise as background ==========
    print("\n" + "=" * 80)
    print("Experiment 2A: Deletion/Insertion with 20pct Noise Background")
    print("=" * 80)

    print("\n" + "-" * 80)
    print("Step 3A: Deletion experiment (Background: 20pct noise)")
    print("-" * 80)

    del_scores_noise, del_pct = deletion_experiment(
        X_nhwc, mean_importance, bg_nhwc, predict, target_class, num_steps=50
    )

    print("\n" + "-" * 80)
    print("Step 4A: Insertion experiment (Background: 20pct noise)")
    print("-" * 80)

    ins_scores_noise, ins_pct = insertion_experiment(
        bg_nhwc, mean_importance, X_nhwc, predict, target_class, num_steps=50
    )

    # Plot and save results for 20pct noise
    save_path_noise = "./experiment_results/exp2_mean_aggregation_20pct_noise.png"
    os.makedirs("./experiment_results", exist_ok=True)

    del_auc_noise, ins_auc_noise = plot_deletion_insertion_curves(
        del_scores_noise, ins_scores_noise, del_pct, save_path_noise, "Background: 20pct Noise"
    )

    print(f"\n  Results (20pct noise background):")
    print(f"    Deletion AUC: {del_auc_noise:.4f}")
    print(f"    Insertion AUC: {ins_auc_noise:.4f}")
    print(f"    Saved to: {save_path_noise}")

    results['20pct_noise'] = {
        'deletion_auc': del_auc_noise,
        'insertion_auc': ins_auc_noise,
        'deletion_scores': del_scores_noise,
        'insertion_scores': ins_scores_noise
    }

    # ========== Experiment B: Using Gaussian blur as background ==========
    print("\n" + "=" * 80)
    print("Experiment 2B: Deletion/Insertion with Gaussian Blur Background")
    print("=" * 80)

    print("\n" + "-" * 80)
    print("Step 3B: Deletion experiment (Background: Gaussian blur)")
    print("-" * 80)

    del_scores_blur, _ = deletion_experiment(
        X_nhwc, mean_importance, bg_blur, predict, target_class, num_steps=50
    )

    print("\n" + "-" * 80)
    print("Step 4B: Insertion experiment (Background: Gaussian blur)")
    print("-" * 80)

    ins_scores_blur, _ = insertion_experiment(
        bg_blur, mean_importance, X_nhwc, predict, target_class, num_steps=50
    )

    # Plot and save results for Gaussian blur
    save_path_blur = "./experiment_results/exp2_mean_aggregation_gaussian_blur.png"

    del_auc_blur, ins_auc_blur = plot_deletion_insertion_curves(
        del_scores_blur, ins_scores_blur, ins_pct, save_path_blur, "Background: Gaussian Blur"
    )

    print(f"\n  Results (Gaussian blur background):")
    print(f"    Deletion AUC: {del_auc_blur:.4f}")
    print(f"    Insertion AUC: {ins_auc_blur:.4f}")
    print(f"    Saved to: {save_path_blur}")

    results['gaussian_blur'] = {
        'deletion_auc': del_auc_blur,
        'insertion_auc': ins_auc_blur,
        'deletion_scores': del_scores_blur,
        'insertion_scores': ins_scores_blur
    }

    # Store common data
    results['mean_importance'] = mean_importance
    results['individual_importance_maps'] = importance_maps

    # ========== Visualization of importance maps and mean ==========
    print("\n" + "=" * 80)
    print("Generating visualization of importance maps and mean aggregation")
    print("=" * 80)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Plot individual importance maps
    for i in range(min(5, len(importance_maps))):
        row = i // 3
        col = i % 3
        cmap, norm = get_shap_colormap_and_norm(importance_maps[i])
        im = axes[row, col].imshow(importance_maps[i], cmap=cmap, norm=norm)
        axes[row, col].set_title(f'Importance Map {i+1}\n{os.path.basename(ref_paths[i])}', fontsize=12)
        axes[row, col].axis('off')
        plt.colorbar(im, ax=axes[row, col], fraction=0.046)

    # Plot mean importance
    cmap, norm = get_shap_colormap_and_norm(mean_importance)
    im = axes[1, 2].imshow(mean_importance, cmap=cmap, norm=norm)
    axes[1, 2].set_title(f'Mean Importance\n(Aggregated from 5 maps)', fontsize=12)
    axes[1, 2].axis('off')
    plt.colorbar(im, ax=axes[1, 2], fraction=0.046)

    plt.tight_layout()
    viz_path = "./experiment_results/exp2_importance_maps.png"
    plt.savefig(viz_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved importance maps visualization to: {viz_path}")

    # ========== Save mean importance map separately ==========
    print("\n" + "=" * 80)
    print("Saving mean importance map separately")
    print("=" * 80)

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    cmap, norm = get_shap_colormap_and_norm(mean_importance)
    im = ax.imshow(mean_importance, cmap=cmap, norm=norm, interpolation='nearest')
    ax.set_title('Mean Feature Attribution Map\n(Averaged from 5 BaselineSHAP references)', fontsize=14, fontweight='bold')
    ax.axis('off')

    # Add colorbar with better formatting
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Attribution Importance', rotation=270, labelpad=20, fontsize=12)

    # Add statistics text
    stats_text = f'Min: {mean_importance.min():.6f}\n'
    stats_text += f'Max: {mean_importance.max():.6f}\n'
    stats_text += f'Mean: {mean_importance.mean():.6f}\n'
    stats_text += f'Std: {mean_importance.std():.6f}\n'
    stats_text += f'Positive: {(mean_importance > 0).sum()}/{mean_importance.size}'

    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
            fontsize=10, family='monospace')

    plt.tight_layout()
    mean_map_path = "./experiment_results/exp2_mean_importance_map.png"
    plt.savefig(mean_map_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved mean importance map to: {mean_map_path}")

    # Also save as numpy array for later analysis
    mean_map_npy_path = "./experiment_results/exp2_mean_importance_map.npy"
    np.save(mean_map_npy_path, mean_importance)
    print(f"  Saved mean importance map (numpy) to: {mean_map_npy_path}")

    # ========== Save overlay visualization ==========
    print("\n  Creating overlay visualization (original image + mean importance)...")

    # Denormalize original image for visualization
    X_vis = X_nhwc.copy()
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    X_vis[0] = X_vis[0] * std + mean
    X_vis[0] = np.clip(X_vis[0], 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    cmap, norm = get_shap_colormap_and_norm(mean_importance)

    # Original image
    axes[0].imshow(X_vis[0])
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # Mean importance map
    im1 = axes[1].imshow(mean_importance, cmap=cmap, norm=norm, interpolation='nearest')
    axes[1].set_title('Mean Feature Attribution', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    # Overlay
    axes[2].imshow(X_vis[0])
    im2 = axes[2].imshow(mean_importance, cmap=cmap, norm=norm, alpha=0.5, interpolation='bilinear')
    axes[2].set_title('Overlay (Image + Attribution)', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    plt.tight_layout()
    overlay_path = "./experiment_results/exp2_overlay_visualization.png"
    plt.savefig(overlay_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved overlay visualization to: {overlay_path}")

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

    # Run experiment
    print("\n" + "=" * 80)
    print("Starting Experiment 2: Mean Aggregation of Feature Attributions")
    print("=" * 80)

    results = run_experiment_2(device, transform, inv_transform, class_names)

    # ========== Summary Report ==========
    print("\n" + "=" * 80)
    print("Experiment 2 Summary Report")
    print("=" * 80)

    if results is not None:
        print(f"\nMean Aggregation Results:")
        print(f"  Number of reference images: 5")
        print(f"  Aggregation method: Mean (average)")

        print(f"\nExperiment 2A - 20pct Noise Background:")
        print(f"  Deletion AUC: {results['20pct_noise']['deletion_auc']:.4f}")
        print(f"  Insertion AUC: {results['20pct_noise']['insertion_auc']:.4f}")

        print(f"\nExperiment 2B - Gaussian Blur Background:")
        print(f"  Deletion AUC: {results['gaussian_blur']['deletion_auc']:.4f}")
        print(f"  Insertion AUC: {results['gaussian_blur']['insertion_auc']:.4f}")

        print("\n" + "=" * 80)
        print("Experiment completed! All results saved to ./experiment_results/")
        print("=" * 80)

        # Save numerical results to file
        with open("./experiment_results/exp2_results.txt", "w") as f:
            f.write("=" * 80 + "\n")
            f.write("Experiment 2 Results Report\n")
            f.write("Mean Aggregation of Feature Attributions from Multiple BaselineSHAP References\n")
            f.write("=" * 80 + "\n\n")

            f.write("Mean Aggregation Analysis:\n")
            f.write(f"  Number of reference images: 5\n")
            f.write(f"  Reference images: 5noise, 10noise, 20noise, 50noise, 80noise\n")
            f.write(f"  Aggregation method: Mean (average of all importance maps)\n\n")

            f.write("=" * 80 + "\n")
            f.write("Experiment 2A: 20pct Noise Background\n")
            f.write("=" * 80 + "\n")
            f.write(f"  Background: Black_Footed_Albatross_0063_796141_noise_20pct.png\n")
            f.write(f"  Deletion AUC: {results['20pct_noise']['deletion_auc']:.4f}\n")
            f.write(f"  Insertion AUC: {results['20pct_noise']['insertion_auc']:.4f}\n\n")

            f.write("=" * 80 + "\n")
            f.write("Experiment 2B: Gaussian Blur Background\n")
            f.write("=" * 80 + "\n")
            f.write(f"  Background: Gaussian blur (sigma=10) applied to original image\n")
            f.write(f"  Deletion AUC: {results['gaussian_blur']['deletion_auc']:.4f}\n")
            f.write(f"  Insertion AUC: {results['gaussian_blur']['insertion_auc']:.4f}\n")

        print("\nNumerical results saved to: ./experiment_results/exp2_results.txt")
    else:
        print("\nExperiment failed.")

if __name__ == "__main__":
    main()
