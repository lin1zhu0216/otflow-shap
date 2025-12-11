#!/usr/bin/env python
"""
Pixel Removal Experiment

Progressively remove pixels based on Shapley value importance and observe
the change in model prediction probability. Calculate AUC of the removal curve.

Usage:
  python experiments.py --method diffushap     # Use DiffuSHAP (diffusion inpainting)
  python experiments.py --method blur          # Use Blur masker
  python experiments.py --method baselineshap  # Use custom reference image as baseline
"""

import torch
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import shap
import argparse
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import auc
from scipy.ndimage import gaussian_filter, uniform_filter

# Ensure we're in the project root directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Import modules
from diffusion_model import load_ddpm_repaint_pipeline
from diffushap import DiffusionInpainter
import torchvision
import torchvision.transforms as transforms

# GPU device selection
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Pixel Removal Experiment')
    parser.add_argument(
        '--method',
        type=str,
        choices=['diffushap', 'blur', 'baselineshap'],
        default='diffushap',
        help='Method to use: diffushap (diffusion inpainting), blur (blur masker), or baselineshap (custom reference image)'
    )
    parser.add_argument(
        '--gt-image',
        type=str,
        default='/work3/s232291/Diffushap/data/CUB50_test/gt/Black_Footed_Albatross_0063_796141.png',
        help='Ground truth image path'
    )
    parser.add_argument(
        '--ref-image-shap',
        type=str,
        default='/work3/s232291/Diffushap/data/CUB50_test/ref/Black_Footed_Albatross_0063_796141_5noise.jpg',
        help='Reference image path for SHAP computation (used in baselineshap method)'
    )
    parser.add_argument(
        '--ref-image-removal',
        type=str,
        default='/work3/s232291/Diffushap/data/CUB50_test/ref/Black_Footed_Albatross_0063_796141_20noise.jpg',
        help='Reference image path for pixel removal experiment (used when fill-value=reference)'
    )
    parser.add_argument(
        '--n-evals',
        type=int,
        default=500,
        help='Number of SHAP evaluations (default: 500)'
    )
    parser.add_argument(
        '--inference-steps',
        type=int,
        default=1000,
        help='Diffusion inference steps (default: 1000)'
    )
    parser.add_argument(
        '--removal-steps',
        type=int,
        default=100,
        help='Number of removal steps (default: 100, i.e., remove 1%% each time)'
    )
    parser.add_argument(
        '--fill-value',
        type=str,
        choices=['gray', 'black', 'reference', 'blur_mean'],
        default='blur_mean',
        help='Fill method for removed pixels: gray, black, reference (use reference image), or blur_mean (blur + mean filter degradation)'
    )
    parser.add_argument(
        '--degrade-sigma',
        type=float,
        default=5.0,
        help='Sigma for Gaussian blur degradation (default: 5.0)'
    )
    parser.add_argument(
        '--degrade-mean-size',
        type=int,
        default=5,
        help='Mean filter size for degradation (default: 5)'
    )
    parser.add_argument(
        '--positive-only',
        action='store_true',
        help='Only remove pixels with positive SHAP values (default: use absolute values)'
    )
    parser.add_argument(
        '--blur-kernel',
        type=int,
        default=10,
        help='Blur kernel size for blur masker (default: 10)'
    )
    return parser.parse_args()


def load_trained_model(weights_path, num_classes, device):
    """Load trained ResNet model"""
    model = torchvision.models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)

    state_dict = torch.load(weights_path, map_location=device)
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace('backbone.', '')
        new_state_dict[new_key] = value

    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model


def compute_shap_values(image, model, device, method='diffushap', n_evals=500,
                        inference_steps=1000, class_label=0, reference_image=None, blur_kernel=10):
    """
    Compute SHAP values for the image

    Args:
        image: numpy array (H, W, C), normalized image
        model: PyTorch model
        device: computing device
        method: 'diffushap', 'blur', or 'baselineshap'
        n_evals: number of SHAP evaluations
        inference_steps: diffusion inference steps
        class_label: class label
        reference_image: numpy array (H, W, C), reference image for baselineshap method
        blur_kernel: kernel size for blur masker

    Returns:
        shap_values: numpy array (H, W, C), SHAP values for each pixel
    """
    print(f"\n{'='*60}")
    print(f"Computing SHAP values using {method.upper()}")
    print(f"{'='*60}")

    H, W, C = image.shape

    # Define predict function
    def predict(img: np.ndarray) -> torch.Tensor:
        img = torch.Tensor(img)
        if img.dim() == 4:
            if img.shape[-1] == 3:  # NHWC -> NCHW
                img = img.permute(0, 3, 1, 2)
        elif img.dim() == 3:
            if img.shape[-1] == 3:  # HWC -> CHW
                img = img.permute(2, 0, 1)

        img = img.to(device)
        with torch.no_grad():
            output = model(img)
        return output

    # Create Masker
    if method == 'diffushap':
        print("Loading DDPM RePaint Pipeline...")
        ddpm_pipe = load_ddpm_repaint_pipeline(
            device=device,
            config=None,
            model_path="./weights/ema_64_64.pt",
            classifier_path=None,
            conf_path="./confs/test_cub50_64_cls.yml"
        )

        masker = DiffusionInpainter(
            pipe=ddpm_pipe,
            input_shape=(H, W, C),
            prompt="fill based on surrounding pixels, seamless inpainting",
            negative_prompt="blurry, low quality, noise",
            num_inference_steps=inference_steps,
            seed=42,
            class_label=class_label
        )
        print(f"✓ Diffusion masker initialized!")
    elif method == 'blur':
        masker = shap.maskers.Image("blur(%d,%d)" % (blur_kernel, blur_kernel), image.shape)
        print(f"✓ Blur masker initialized with kernel size: {blur_kernel}x{blur_kernel}")
    else:  # baselineshap
        if reference_image is None:
            raise ValueError("Reference image must be provided for baselineshap method!")
        print("Using custom reference image as baseline...")
        masker = shap.maskers.Image(reference_image, image.shape)
        print(f"✓ Reference image masker initialized!")

    # Create SHAP explainer
    explainer = shap.Explainer(predict, masker)

    # Compute SHAP values
    print(f"Computing SHAP values with max_evals={n_evals}...")
    X_batch = image[np.newaxis, ...]  # (1, H, W, C)

    shap_result = explainer(
        X_batch,
        max_evals=n_evals,
        batch_size=64,
        outputs=[class_label]  # Only compute SHAP values for target class
    )

    # Extract SHAP values (H, W, C)
    shap_values = shap_result.values[0, :, :, :, 0]  # (H, W, C)

    print(f"SHAP values computed! Shape: {shap_values.shape}")
    print(f"SHAP value range: [{shap_values.min():.6f}, {shap_values.max():.6f}]")

    return shap_values


def pixel_removal_experiment(image, reference_image, shap_values, model, device,
                            class_label, removal_steps=100, fill_value='reference', positive_only=False,
                            degrade_sigma=5.0, degrade_mean_size=5):
    """
    Pixel removal experiment

    Args:
        image: numpy array (H, W, C), normalized original image
        reference_image: numpy array (H, W, C), reference image (for replacement)
        shap_values: numpy array (H, W, C), Shapley values
        model: PyTorch model
        device: computing device
        class_label: target class
        removal_steps: number of removal steps (e.g., 100 means removing 1% each time)
        fill_value: fill method ('gray', 'black', 'reference', 'blur_mean')
        positive_only: if True, only remove pixels with positive SHAP values
        degrade_sigma: sigma for Gaussian blur degradation
        degrade_mean_size: mean filter size for degradation

    Returns:
        removal_ratios: list, removal ratios
        probabilities: list, corresponding prediction probabilities
    """
    print(f"\n{'='*60}")
    print(f"Pixel Removal Experiment")
    print(f"{'='*60}")
    print(f"Fill value: {fill_value}")
    print(f"Removal steps: {removal_steps}")
    print(f"Positive only: {positive_only}")

    H, W, C = image.shape

    # Calculate pixel importance (average across RGB channels)
    shap_mean = np.mean(shap_values, axis=2)  # (H, W)

    if positive_only:
        # Only consider positive SHAP values
        pixel_importance = np.maximum(shap_mean, 0)  # (H, W), set negative to 0
        print("Using only positive SHAP values for importance ranking")
    else:
        # Use absolute values (both positive and negative contributions)
        pixel_importance = np.abs(shap_mean)  # (H, W)
        print("Using absolute SHAP values for importance ranking")

    # Sort pixels by importance (high to low)
    pixel_indices = np.argsort(pixel_importance.flatten())[::-1]  # descending order
    total_pixels = H * W

    # Count how many pixels have non-zero importance
    non_zero_pixels = np.sum(pixel_importance.flatten() > 1e-10)

    print(f"Total pixels: {total_pixels}")
    print(f"Pixels with non-zero importance: {non_zero_pixels}")
    print(f"Top importance value: {pixel_importance.flatten()[pixel_indices[0]]:.6f}")
    print(f"Lowest importance value: {pixel_importance.flatten()[pixel_indices[-1]]:.6f}")

    # Define predict function
    def predict_single(img: np.ndarray) -> float:
        img_tensor = torch.Tensor(img).permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
        img_tensor = img_tensor.to(device)
        with torch.no_grad():
            output = model(img_tensor)
            probs = torch.softmax(output, dim=1)
        return probs[0, class_label].cpu().item()

    # Prepare fill value
    if fill_value == 'gray':
        # Gray value (middle value after normalization)
        fill_pixel = np.array([0.0, 0.0, 0.0])  # For normalized images, 0 is gray
    elif fill_value == 'black':
        # Black value
        fill_pixel = np.array([-1.0, -1.0, -1.0])  # Black after normalization
    elif fill_value == 'reference':
        fill_pixel = None  # Use reference image
    else:  # blur_mean
        fill_pixel = None  # Will be computed dynamically
        print(f"Using blur + mean filter degradation (sigma={degrade_sigma}, mean_size={degrade_mean_size})")

    # Initialize
    removal_ratios = []
    probabilities = []
    modified_image = image.copy()

    # Calculate initial prediction probability
    initial_prob = predict_single(modified_image)
    removal_ratios.append(0.0)
    probabilities.append(initial_prob)

    print(f"\nInitial prediction probability: {initial_prob:.4f}")
    print("\nStarting pixel removal...")

    # Progressively remove pixels
    for step in tqdm(range(1, removal_steps + 1)):
        # Calculate number of pixels to remove
        removal_ratio = step / removal_steps
        num_pixels_to_remove = int(total_pixels * removal_ratio)

        # Get pixels to remove in this iteration
        pixels_to_remove_this_step = pixel_indices[:num_pixels_to_remove]

        # Reset image (start from original each time)
        modified_image = image.copy()

        if fill_value == 'blur_mean':
            # Apply blur + mean filter degradation to removed pixels
            # Create a mask for pixels to remove
            removal_mask = np.zeros((H, W), dtype=bool)
            for pixel_idx in pixels_to_remove_this_step:
                row = pixel_idx // W
                col = pixel_idx % W
                removal_mask[row, col] = True

            # Apply Gaussian blur to the entire image
            blurred_image = np.zeros_like(modified_image)
            for c in range(C):
                blurred_image[:, :, c] = gaussian_filter(modified_image[:, :, c], sigma=degrade_sigma)

            # Apply mean filter to the blurred image
            mean_filtered_image = np.zeros_like(blurred_image)
            for c in range(C):
                mean_filtered_image[:, :, c] = uniform_filter(blurred_image[:, :, c], size=degrade_mean_size)

            # Replace removed pixels with degraded values
            for c in range(C):
                modified_image[:, :, c][removal_mask] = mean_filtered_image[:, :, c][removal_mask]

        else:
            # Original pixel-by-pixel removal
            for pixel_idx in pixels_to_remove_this_step:
                row = pixel_idx // W
                col = pixel_idx % W

                if fill_value == 'reference':
                    modified_image[row, col] = reference_image[row, col]
                else:
                    modified_image[row, col] = fill_pixel

        # Predict
        prob = predict_single(modified_image)

        removal_ratios.append(removal_ratio)
        probabilities.append(prob)

    print(f"\nFinal prediction probability: {probabilities[-1]:.4f}")
    print(f"Probability drop: {initial_prob - probabilities[-1]:.4f}")

    return removal_ratios, probabilities


def plot_removal_curve(removal_ratios, probabilities, method, save_path):
    """
    Plot removal curve and calculate AUC

    Args:
        removal_ratios: list, removal ratios
        probabilities: list, prediction probabilities
        method: method name
        save_path: save path
    """
    # Calculate AUC
    auc_score = auc(removal_ratios, probabilities)

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(removal_ratios, probabilities, 'b-', linewidth=2, label=f'{method.upper()}')
    plt.fill_between(removal_ratios, probabilities, alpha=0.3)

    plt.xlabel('Pixel Removal Ratio', fontsize=14)
    plt.ylabel('Prediction Probability', fontsize=14)
    plt.title(f'Pixel Removal Curve - {method.upper()}\nAUC = {auc_score:.4f}', fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)
    plt.xlim([0, 1])
    plt.ylim([0, 1])

    # Add annotation
    plt.text(0.95, 0.95, f'AUC = {auc_score:.4f}',
             transform=plt.gca().transAxes,
             fontsize=14, verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\n{'='*60}")
    print(f"Results:")
    print(f"{'='*60}")
    print(f"AUC Score: {auc_score:.4f}")
    print(f"Curve saved to: {save_path}")
    print(f"{'='*60}")

    return auc_score


def main():
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Method: {args.method}")
    print(f"GT Image: {args.gt_image}")
    print(f"Ref Image (SHAP): {args.ref_image_shap}")
    print(f"Ref Image (Removal): {args.ref_image_removal}")

    # ============================================================
    # Step 1: Load model
    # ============================================================
    print(f"\n{'='*60}")
    print("STEP 1: Loading Model")
    print(f"{'='*60}")

    model = load_trained_model(
        weights_path="./weights/resnet_cub50.pth",
        num_classes=50,
        device=device
    )
    print("✓ Model loaded!")

    # ============================================================
    # Step 2: Load images
    # ============================================================
    print(f"\n{'='*60}")
    print("STEP 2: Loading Images")
    print(f"{'='*60}")

    # Image preprocessing
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load GT image
    gt_img_pil = Image.open(args.gt_image).convert('RGB')
    gt_img_tensor = transform(gt_img_pil)  # (3, 64, 64)

    # Convert to NHWC format
    gt_img = gt_img_tensor.permute(1, 2, 0).numpy()  # (64, 64, 3)
    print(f"GT image shape: {gt_img.shape}, range: [{gt_img.min():.3f}, {gt_img.max():.3f}]")

    # Load Reference images
    ref_img_shap = None
    ref_img_removal = None

    # Load reference image for SHAP computation (only needed for baselineshap method)
    if args.method == 'baselineshap':
        if not args.ref_image_shap:
            raise ValueError(f"Reference image for SHAP (--ref-image-shap) is required when using method='baselineshap'")

        ref_img_shap_pil = Image.open(args.ref_image_shap).convert('RGB')
        ref_img_shap_tensor = transform(ref_img_shap_pil)  # (3, 64, 64)
        ref_img_shap = ref_img_shap_tensor.permute(1, 2, 0).numpy()  # (64, 64, 3)
        print(f"Ref image (SHAP) shape: {ref_img_shap.shape}, range: [{ref_img_shap.min():.3f}, {ref_img_shap.max():.3f}]")
    else:
        print(f"Reference image for SHAP not needed for method='{args.method}'")

    # Load reference image for pixel removal (only needed when fill_value='reference')
    if args.fill_value == 'reference':
        if not args.ref_image_removal:
            raise ValueError(f"Reference image for removal (--ref-image-removal) is required when fill-value='reference'")

        ref_img_removal_pil = Image.open(args.ref_image_removal).convert('RGB')
        ref_img_removal_tensor = transform(ref_img_removal_pil)  # (3, 64, 64)
        ref_img_removal = ref_img_removal_tensor.permute(1, 2, 0).numpy()  # (64, 64, 3)
        print(f"Ref image (Removal) shape: {ref_img_removal.shape}, range: [{ref_img_removal.min():.3f}, {ref_img_removal.max():.3f}]")
    else:
        print(f"Reference image for removal not needed with fill-value='{args.fill_value}'")

    # Predict class
    with torch.no_grad():
        output = model(gt_img_tensor.unsqueeze(0).to(device))
        probs = torch.softmax(output, dim=1)
        pred_label = torch.argmax(probs, dim=1).item()
        pred_prob = probs[0, pred_label].item()

    print(f"\nPredicted class: {pred_label}")
    print(f"Prediction probability: {pred_prob:.4f}")

    # ============================================================
    # Step 3: Compute SHAP values
    # ============================================================
    shap_values = compute_shap_values(
        image=gt_img,
        model=model,
        device=device,
        method=args.method,
        n_evals=args.n_evals,
        inference_steps=args.inference_steps,
        class_label=pred_label,
        reference_image=ref_img_shap if args.method == 'baselineshap' else None,
        blur_kernel=args.blur_kernel
    )

    # ============================================================
    # Step 4: Pixel removal experiment
    # ============================================================
    removal_ratios, probabilities = pixel_removal_experiment(
        image=gt_img,
        reference_image=ref_img_removal,
        shap_values=shap_values,
        model=model,
        device=device,
        class_label=pred_label,
        removal_steps=args.removal_steps,
        fill_value=args.fill_value,
        positive_only=args.positive_only,
        degrade_sigma=args.degrade_sigma,
        degrade_mean_size=args.degrade_mean_size
    )

    # ============================================================
    # Step 5: Plot curve and calculate AUC
    # ============================================================
    save_dir = "./experiment_results"
    os.makedirs(save_dir, exist_ok=True)

    # Extract image name from filename
    image_name = os.path.basename(args.gt_image).replace('.png', '').replace('.jpg', '')

    # Build filename with all relevant parameters
    positive_suffix = "_posonly" if args.positive_only else ""
    save_path = os.path.join(
        save_dir,
        f"removal_curve_{args.method}_{image_name}_fill{args.fill_value}_steps{args.removal_steps}{positive_suffix}.png"
    )

    auc_score = plot_removal_curve(
        removal_ratios=removal_ratios,
        probabilities=probabilities,
        method=args.method,
        save_path=save_path
    )

    # ============================================================
    # Step 6: Save numerical results
    # ============================================================
    data_save_path = save_path.replace('.png', '.npz')
    np.savez(
        data_save_path,
        removal_ratios=removal_ratios,
        probabilities=probabilities,
        auc_score=auc_score,
        shap_values=shap_values,
        method=args.method,
        fill_value=args.fill_value,
        removal_steps=args.removal_steps,
        n_evals=args.n_evals,
        inference_steps=args.inference_steps if args.method == 'diffushap' else 0
    )
    print(f"Data saved to: {data_save_path}")

    # ============================================================
    # Summary
    # ============================================================
    print(f"\n{'='*60}")
    print("🎉 Experiment Complete!")
    print(f"{'='*60}")
    print(f"Method: {args.method}")
    if args.method == 'baselineshap':
        print(f"Reference image (SHAP): {args.ref_image_shap}")
    elif args.method == 'blur':
        print(f"Blur kernel: {args.blur_kernel}")
    elif args.method == 'diffushap':
        print(f"Inference steps: {args.inference_steps}")
    print(f"Fill value: {args.fill_value}")
    if args.fill_value == 'reference':
        print(f"Reference image (Removal): {args.ref_image_removal}")
    if args.fill_value == 'blur_mean':
        print(f"Degrade sigma: {args.degrade_sigma}")
        print(f"Degrade mean size: {args.degrade_mean_size}")
    print(f"Positive only: {args.positive_only}")
    print(f"Removal steps: {args.removal_steps}")
    print(f"N evaluations: {args.n_evals}")
    print(f"AUC Score: {auc_score:.4f}")
    print(f"Results saved to: {save_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
