#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Experiment 3: Gaussian Blur Processing on Original Image

This script applies Gaussian blur to the original image and saves the result.
"""

import torch
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from PIL import Image
from scipy.ndimage import gaussian_filter
import torchvision.transforms as transforms
import torchvision
import shap
from torchvision.datasets import ImageFolder

# GPU settings
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Create SHAP-style colormap with white centered at zero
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

def load_and_preprocess_image(path, transform):
    """Load and preprocess a single image"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    img = Image.open(path).convert('RGB')
    return transform(img).unsqueeze(0)  # (1, 3, H, W)

def apply_gaussian_blur(img_nhwc, sigma=10):
    """
    Apply Gaussian blur to image
    Args:
        img_nhwc: Image in NHWC format (1, H, W, C)
        sigma: Standard deviation for Gaussian kernel
    Returns:
        blurred: Blurred image in NHWC format
    """
    blurred = np.zeros_like(img_nhwc)
    for c in range(img_nhwc.shape[-1]):
        blurred[0, :, :, c] = gaussian_filter(img_nhwc[0, :, :, c], sigma=sigma)
    return blurred

def denormalize_image(img_nhwc):
    """
    Denormalize image from ImageNet normalization
    Args:
        img_nhwc: Normalized image (1, H, W, C)
    Returns:
        img_denorm: Denormalized image [0, 1]
    """
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_denorm = img_nhwc.copy()
    img_denorm[0] = img_denorm[0] * std + mean
    img_denorm[0] = np.clip(img_denorm[0], 0, 1)
    return img_denorm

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

def main():
    print("=" * 80)
    print("Experiment 3: Gaussian Blur Processing")
    print("=" * 80)

    # Image path
    img_path = "/work3/s232291/Diffushap/data/CUB50_test/gt/origin.png"

    print(f"\nLoading image: {img_path}")

    # Data preprocessing (same as training)
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load original image
    X = load_and_preprocess_image(img_path, transform)  # (1, 3, 64, 64)
    X_nhwc = X.permute(0, 2, 3, 1).cpu().numpy()  # (1, 64, 64, 3)

    print(f"Image loaded: shape = {X.shape}")

    # Test different sigma values
    sigma_values = [5, 10, 15, 20]

    print(f"\nApplying Gaussian blur with sigma values: {sigma_values}")

    # Create output directory
    output_dir = "./experiment_results/gaussian_blur"
    os.makedirs(output_dir, exist_ok=True)

    # Denormalize original image for visualization
    X_vis = denormalize_image(X_nhwc)

    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Plot original image
    axes[0, 0].imshow(X_vis[0])
    axes[0, 0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')

    # Apply and plot different blur levels
    for idx, sigma in enumerate(sigma_values):
        print(f"\n  Processing sigma = {sigma}...")

        # Apply Gaussian blur
        X_blur = apply_gaussian_blur(X_nhwc, sigma=sigma)

        # Denormalize for visualization
        X_blur_vis = denormalize_image(X_blur)

        # Save as numpy array
        npy_path = os.path.join(output_dir, f"gaussian_blur_sigma{sigma}.npy")
        np.save(npy_path, X_blur)
        print(f"    Saved numpy array: {npy_path}")

        # Save as image
        img_blur = (X_blur_vis[0] * 255).astype(np.uint8)
        img_blur_pil = Image.fromarray(img_blur)
        img_path_out = os.path.join(output_dir, f"gaussian_blur_sigma{sigma}.png")
        img_blur_pil.save(img_path_out)
        print(f"    Saved image: {img_path_out}")

        # Plot in grid
        row = (idx + 1) // 3
        col = (idx + 1) % 3
        axes[row, col].imshow(X_blur_vis[0])
        axes[row, col].set_title(f'Gaussian Blur (sigma={sigma})', fontsize=14, fontweight='bold')
        axes[row, col].axis('off')

    # Hide unused subplot
    axes[1, 2].axis('off')

    plt.tight_layout()
    viz_path = os.path.join(output_dir, "gaussian_blur_comparison.png")
    plt.savefig(viz_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n{'=' * 80}")
    print("Gaussian blur processing completed!")
    print(f"{'=' * 80}")
    print(f"\nVisualization saved to: {viz_path}")
    print(f"Individual images saved to: {output_dir}/")

    # ========== Generate Feature Importance Map using Blur sigma=5 as Reference ==========
    print(f"\n{'=' * 80}")
    print("Generating Feature Importance Map using Gaussian Blur (sigma=5) as Reference")
    print(f"{'=' * 80}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")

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

    # Load class names
    try:
        cub50_dataset = ImageFolder(root="./data/CUB50_crop/train", transform=transform)
        class_names = [name.split('.', 1)[1].replace('_', ' ') if '.' in name else name.replace('_', ' ')
                       for name in cub50_dataset.classes]
    except:
        print("Warning: Could not load dataset metadata. Using dummy class names.")
        class_names = [f"Class {i}" for i in range(50)]

    print(f"\nTarget class: {target_class} ({class_names[target_class]})")
    print(f"Confidence: {probs[0, target_class]:.4f}")

    # Load blur sigma=5 as reference
    blur_sigma5 = apply_gaussian_blur(X_nhwc, sigma=5)

    print(f"\nUsing Gaussian blur (sigma=5) as reference data")
    print("Computing SHAP values...")

    # Create masker with blur sigma=5 as reference
    masker = shap.maskers.Image(blur_sigma5[0], X_nhwc[0].shape)

    # Compute SHAP values
    shap_values, importance = compute_shap_values(
        X_nhwc, predict, masker, class_names, n_evals=5000
    )

    # Save importance map
    importance_npy_path = os.path.join(output_dir, "importance_map_blur_sigma5_ref.npy")
    np.save(importance_npy_path, importance)
    print(f"\nSaved importance map (numpy): {importance_npy_path}")

    # Visualize importance map
    print("\nGenerating importance map visualization...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Original image
    axes[0].imshow(X_vis[0])
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # Blur sigma=5 (reference)
    blur_sigma5_vis = denormalize_image(blur_sigma5)
    axes[1].imshow(blur_sigma5_vis[0])
    axes[1].set_title('Reference: Gaussian Blur (sigma=5)', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    # Importance map
    cmap, norm = get_shap_colormap_and_norm(importance)
    im = axes[2].imshow(importance, cmap=cmap, norm=norm, interpolation='nearest')
    axes[2].set_title('Feature Importance Map', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    cbar = plt.colorbar(im, ax=axes[2], fraction=0.046)
    cbar.set_label('SHAP Value', rotation=270, labelpad=20, fontsize=12)

    plt.tight_layout()
    importance_viz_path = os.path.join(output_dir, "importance_map_blur_sigma5_ref.png")
    plt.savefig(importance_viz_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved importance map visualization: {importance_viz_path}")

    # ========== Generate SHAP image plot (official SHAP visualization) ==========
    print("\nGenerating SHAP image plot (official SHAP style)...")

    # Use shap.image_plot to visualize
    shap_plot_path = os.path.join(output_dir, "shap_image_plot_blur_sigma5_ref.png")

    # Save the plot
    shap.image_plot(shap_values, show=False)
    plt.savefig(shap_plot_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved SHAP image plot: {shap_plot_path}")

    # ========== Generate Feature Importance Map using 20pct noise as Reference ==========
    print(f"\n{'=' * 80}")
    print("Generating Feature Importance Map using 20pct Noise as Reference")
    print(f"{'=' * 80}")

    # Load 20pct noise reference
    noise_20pct_path = "/work3/s232291/Diffushap/data/CUB50_test/gaussian_ref/Black_Footed_Albatross_0063_796141_noise_20pct.png"
    print(f"\nLoading 20pct noise reference: {noise_20pct_path}")

    noise_20pct = load_and_preprocess_image(noise_20pct_path, transform)
    noise_20pct_nhwc = noise_20pct.permute(0, 2, 3, 1).cpu().numpy()

    print(f"Computing SHAP values with 20pct noise as reference...")

    # Create masker with 20pct noise as reference
    masker_20pct = shap.maskers.Image(noise_20pct_nhwc[0], X_nhwc[0].shape)

    # Compute SHAP values
    shap_values_20pct, importance_20pct = compute_shap_values(
        X_nhwc, predict, masker_20pct, class_names, n_evals=5000
    )

    # Save importance map
    importance_20pct_npy_path = os.path.join(output_dir, "importance_map_20pct_noise_ref.npy")
    np.save(importance_20pct_npy_path, importance_20pct)
    print(f"\nSaved importance map (numpy): {importance_20pct_npy_path}")

    # Visualize importance map
    print("\nGenerating importance map visualization...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Original image
    axes[0].imshow(X_vis[0])
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # 20pct noise (reference)
    noise_20pct_vis = denormalize_image(noise_20pct_nhwc)
    axes[1].imshow(noise_20pct_vis[0])
    axes[1].set_title('Reference: 20pct Noise', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    # Importance map
    cmap_20pct, norm_20pct = get_shap_colormap_and_norm(importance_20pct)
    im_20pct = axes[2].imshow(importance_20pct, cmap=cmap_20pct, norm=norm_20pct, interpolation='nearest')
    axes[2].set_title('Feature Importance Map', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    cbar_20pct = plt.colorbar(im_20pct, ax=axes[2], fraction=0.046)
    cbar_20pct.set_label('SHAP Value', rotation=270, labelpad=20, fontsize=12)

    plt.tight_layout()
    importance_20pct_viz_path = os.path.join(output_dir, "importance_map_20pct_noise_ref.png")
    plt.savefig(importance_20pct_viz_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved importance map visualization: {importance_20pct_viz_path}")

    # Generate SHAP image plot (official SHAP visualization)
    print("\nGenerating SHAP image plot (official SHAP style)...")

    shap_plot_20pct_path = os.path.join(output_dir, "shap_image_plot_20pct_noise_ref.png")

    # Save the plot
    shap.image_plot(shap_values_20pct, show=False)
    plt.savefig(shap_plot_20pct_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved SHAP image plot: {shap_plot_20pct_path}")

    # Print summary
    print(f"\n{'=' * 80}")
    print("Summary")
    print(f"{'=' * 80}")
    print(f"Original image: origin.png")
    print(f"Output directory: {output_dir}/")
    print(f"\nGaussian blur files:")
    print(f"  Sigma values tested: {sigma_values}")
    print(f"  - gaussian_blur_comparison.png (visualization grid)")
    for sigma in sigma_values:
        print(f"  - gaussian_blur_sigma{sigma}.png (image)")
        print(f"  - gaussian_blur_sigma{sigma}.npy (numpy array)")
    print(f"\nSHAP analysis files:")
    print(f"\n  Reference 1: Gaussian blur (sigma=5)")
    print(f"    - importance_map_blur_sigma5_ref.png (3-panel visualization)")
    print(f"    - shap_image_plot_blur_sigma5_ref.png (SHAP official plot)")
    print(f"    - importance_map_blur_sigma5_ref.npy (numpy array)")
    print(f"\n  Reference 2: 20pct Noise")
    print(f"    - importance_map_20pct_noise_ref.png (3-panel visualization)")
    print(f"    - shap_image_plot_20pct_noise_ref.png (SHAP official plot)")
    print(f"    - importance_map_20pct_noise_ref.npy (numpy array)")

if __name__ == "__main__":
    main()
