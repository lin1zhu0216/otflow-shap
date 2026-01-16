
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from sklearn.metrics import auc

from utils_exp import load_models, get_test_loader

# ============================================================
# Helper Functions (Internal IG & Visualization)
# ============================================================

def compute_integrated_gradients(classifier, x, steps=100):
    """
    Compute Integrated Gradients (IG) for a batch of images.
    Path: Linear interpolation from Baseline (Zero) to Input (x).
    Formula: (x - x_base) * Integral(gradients)
    """
    classifier.eval()
    b, c, h, w = x.shape
    x.requires_grad = True
    
    # Baseline: Zero image (Black)
    x_base = torch.zeros_like(x).to(x.device)
    
    # Generate scaled inputs: [steps, b, c, h, w]
    alphas = torch.linspace(0, 1, steps, device=x.device).view(steps, 1, 1, 1, 1)
    # shape: (steps, b, c, h, w)
    interpolated = x_base.unsqueeze(0) + alphas * (x - x_base).unsqueeze(0)
    
    # Compute gradients for each step
    # To save memory, loop over steps (or batch steps)
    grads_list = []
    
    # Predict target class for original input
    with torch.no_grad():
        logits_orig = classifier(x)
        target_class = torch.argmax(logits_orig, dim=1)  # (b,)
        
    for i in range(steps):
        img_step = interpolated[i].clone().detach().requires_grad_(True)
        logits = classifier(img_step)
        
        # Select target scores
        score = logits[torch.arange(b), target_class]
        
        # Backward
        grad = torch.autograd.grad(torch.unbind(score), img_step)[0]
        grads_list.append(grad)
        
    # Average gradients: (steps, b, c, h, w) -> (b, c, h, w)
    grads = torch.stack(grads_list).mean(dim=0)
    
    # IG = (x - x_base) * avg_grad
    attributions = (x - x_base) * grads
    
    # Sum over channels to get heatmap: (b, h, w)
    heatmap = attributions.sum(dim=1)
    
    return heatmap

def apply_gaussian_blur(img_tensor, sigma=3.0):
    """
    Apply Gaussian Blur to a batch of images.
    Input: (B, C, H, W)
    Result: (B, C, H, W)
    """
    device = img_tensor.device
    img_np = img_tensor.cpu().numpy()
    blurred = np.zeros_like(img_np)
    
    for b in range(img_np.shape[0]):
        for c in range(img_np.shape[1]):
            blurred[b, c] = gaussian_filter(img_np[b, c], sigma=sigma)
            
    return torch.from_numpy(blurred).to(device).float()

def deletion_game_batch(classifier, x, importance, background, steps=50):
    """
    Vectorized Deletion Game (Single Image or Batch Loop).
    We will loop over batch dimension for simplicity.
    """
    b, c, h, w = x.shape
    total_pixels = h * w
    
    # Move to CPU for indexing
    importance_np = importance.detach().cpu().numpy() # (b, h, w)
    
    auc_scores = []
    
    with torch.no_grad():
        # Clean Prediction
        logits = classifier(x)
        probs = torch.softmax(logits, dim=1)
        # Target class
        target_classes = torch.argmax(probs, dim=1).cpu().numpy()
        initial_scores = probs[torch.arange(b), target_classes].cpu().numpy()
    
    # Process each image in batch
    for i in range(b):
        img = x[i].clone() # (c, h, w)
        bg = background[i].clone()
        imp = importance_np[i].flatten() # (h*w,)
        target = target_classes[i]
        
        # Sort indices high to low
        indices = np.argsort(imp)[::-1].copy()
        
        curve = []
        pixels_per_step = max(1, total_pixels // steps)
        
        curr_img = img.clone()
        
        # Initial score
        curve.append(initial_scores[i])
        
        for s in range(steps):
            # Determine pixels to mask
            start = s * pixels_per_step
            end = min((s+1) * pixels_per_step, total_pixels)
            mask_idx = indices[start:end]
            
            # Mask pixels (set to background)
            # Channel-wise update
            # Flatten spatial dimensions
            curr_flat = curr_img.view(c, -1) # (c, hw)
            bg_flat = bg.view(c, -1)
            
            curr_flat[:, mask_idx] = bg_flat[:, mask_idx]
            curr_img = curr_flat.view(c, h, w)
            
            # Predict
            out = classifier(curr_img.unsqueeze(0))
            prob = torch.softmax(out, dim=1)[0, target].item()
            curve.append(prob)
            
        # Calculate normalized AUC
        x_axis = np.linspace(0, 1, len(curve))
        score = auc(x_axis, curve)
        auc_scores.append(score)
        
    return np.array(auc_scores)

def insertion_game_batch(classifier, x, importance, background, steps=50):
    """
    Insertion: Start from Background, add Top pixels.
    """
    b, c, h, w = x.shape
    total_pixels = h * w
    importance_np = importance.detach().cpu().numpy()
    
    auc_scores = []
    
    logits = classifier(x)
    target_classes = torch.argmax(logits, dim=1).cpu().numpy()
    
    for i in range(b):
        final_img = x[i].clone()
        start_img = background[i].clone()
        curr_img = start_img.clone()
        
        imp = importance_np[i].flatten()
        target = target_classes[i]
        indices = np.argsort(imp)[::-1].copy()
        
        curve = []
        pixels_per_step = max(1, total_pixels // steps)
        
        # Initial score (background)
        with torch.no_grad():
            out = classifier(curr_img.unsqueeze(0))
            prob = torch.softmax(out, dim=1)[0, target].item()
        curve.append(prob)
        
        for s in range(steps):
            start = s * pixels_per_step
            end = min((s+1) * pixels_per_step, total_pixels)
            ins_idx = indices[start:end]
            
            curr_flat = curr_img.view(c, -1)
            final_flat = final_img.view(c, -1)
            
            curr_flat[:, ins_idx] = final_flat[:, ins_idx]
            curr_img = curr_flat.view(c, h, w)
            
            with torch.no_grad():
                out = classifier(curr_img.unsqueeze(0))
                prob = torch.softmax(out, dim=1)[0, target].item()
            curve.append(prob)
            
        x_axis = np.linspace(0, 1, len(curve))
        score = auc(x_axis, curve)
        auc_scores.append(score)
        
    return np.array(auc_scores)

# ============================================================
# Main Experiment Routine
# ============================================================

def run_experiment_5():
    print("🚀 Starting Experiment 5: Qualitative & Faithfulness...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Data (Batch of 100 images for stable metrics)
    BATCH_SIZE = 280
    # Use shuffle=False to track filenames
    test_loader = get_test_loader(batch_size=BATCH_SIZE, shuffle=False)
    x_batch, labels = next(iter(test_loader))
    x_batch = x_batch.to(device)
    labels = labels.to(device)
    
    # Get filenames
    dataset_samples = test_loader.dataset.samples # list of (path, label)
    # Since shuffle=False and we took first batch:
    batch_filenames = [os.path.basename(s[0]) for s in dataset_samples[:BATCH_SIZE]]
    
    # Generate Gaussian Blur Background (sigma=3.0)
    print("   Generating Gaussian Background (sigma=3.0)...")
    bg_batch = apply_gaussian_blur(x_batch, sigma=3.0)
    
    results = {}
    
    # ---------------------------------------------------------
    # Method A: Integrated Gradients (Baseline)
    # ---------------------------------------------------------
    print("\n🔹 Method 1: Integrated Gradients (Baseline)...")
    _, evaluator = load_models(device, model_type='2rf') 
    # Extract the wrapper (which is a nn.Module)
    classifier = evaluator.classifier

    
    heatmap_ig = compute_integrated_gradients(classifier, x_batch, steps=50) # (B, H, W)
    heatmap_ig = torch.abs(heatmap_ig) # Absolute importance
    
    scores_del_ig = deletion_game_batch(classifier, x_batch, heatmap_ig, bg_batch)
    scores_ins_ig = insertion_game_batch(classifier, x_batch, heatmap_ig, bg_batch)
    print(f"   IG Result -> Del: {scores_del_ig.mean():.4f} | Ins: {scores_ins_ig.mean():.4f}")
    
    results['IG'] = {'del': scores_del_ig, 'ins': scores_ins_ig, 'map': heatmap_ig.cpu()}
    
    # ---------------------------------------------------------
    # Method B: 1-RF (Random Path)
    # ---------------------------------------------------------
    print("\n🔹 Method 2: 1-RF (Random Path)...")
    integrator_1rf, _ = load_models(device, model_type='1rf')
    
    with torch.no_grad():
        z_1rf = integrator_1rf.invert(x_batch)
    heatmap_1rf, _ = integrator_1rf.attribute(z_1rf, labels, steps=100)
    # Sum channels and abs
    heatmap_1rf = heatmap_1rf.sum(dim=1).abs()
    
    scores_del_1rf = deletion_game_batch(classifier, x_batch, heatmap_1rf, bg_batch)
    scores_ins_1rf = insertion_game_batch(classifier, x_batch, heatmap_1rf, bg_batch)
    print(f"   1-RF Result -> Del: {scores_del_1rf.mean():.4f} | Ins: {scores_ins_1rf.mean():.4f}")
    
    results['1RF'] = {'del': scores_del_1rf, 'ins': scores_ins_1rf, 'map': heatmap_1rf.cpu()}
    del integrator_1rf
    torch.cuda.empty_cache()
    
    # ---------------------------------------------------------
    # Method C: 2-RF (Ours - OT Path)
    # ---------------------------------------------------------
    print("\n🔹 Method 3: 2-RF (Ours)...")
    integrator_2rf, _ = load_models(device, model_type='2rf')
    
    with torch.no_grad():
        z_2rf = integrator_2rf.invert(x_batch)
    heatmap_2rf, _ = integrator_2rf.attribute(z_2rf, labels, steps=100)
    heatmap_2rf = heatmap_2rf.sum(dim=1).abs()
    
    scores_del_2rf = deletion_game_batch(classifier, x_batch, heatmap_2rf, bg_batch)
    scores_ins_2rf = insertion_game_batch(classifier, x_batch, heatmap_2rf, bg_batch)
    print(f"   2-RF Result -> Del: {scores_del_2rf.mean():.4f} | Ins: {scores_ins_2rf.mean():.4f}")
    
    results['2RF'] = {'del': scores_del_2rf, 'ins': scores_ins_2rf, 'map': heatmap_2rf.cpu()}
    
    # ---------------------------------------------------------
    # Visualization (Upsampled)
    # ---------------------------------------------------------
    print("\n🔹 Generating Visualizations...")
    os.makedirs("results/exp5_visuals", exist_ok=True)
    
    # Upsample logic
    # target_size = (128, 128) # Removed per user request
    
    def normalize_map(m):
        # m: (h, w)
        m = m - m.min()
        m = m / (m.max() + 1e-8)
        return m
    
    samples_visualized = 0
    max_visualizations = 1000 # Visualize ALL correct samples in batch
    
    for i in range(BATCH_SIZE): 
        if samples_visualized >= max_visualizations:
            break
            
        # Metadata check
        fname = batch_filenames[i]
        gt_class = labels[i].item()
        
        with torch.no_grad():
            logits = classifier(x_batch[i].unsqueeze(0))
            pred_class = logits.argmax(dim=1).item()
            
        # Skip if incorrect
        if pred_class != gt_class:
            continue
            
        is_correct = "Right"
        label_str = f"GT: {gt_class} {is_correct}"
        
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        
        # Original Image (Raw 32x32)
        img_orig = x_batch[i].cpu()
        # Denormalize [-1,1] -> [0,1]
        img_orig = (img_orig * 0.5 + 0.5).clamp(0, 1)
        img_vis_np = img_orig.permute(1, 2, 0).detach().numpy()
        
        # Gaussian Image (Raw 32x32)
        img_blur = bg_batch[i].cpu()
        img_blur = (img_blur * 0.5 + 0.5).clamp(0, 1)
        img_blur_vis = img_blur.permute(1, 2, 0).detach().numpy()
        
        # Col 0: Originals
        axes[0,0].imshow(img_vis_np)
        # Wrap filename if too long (take just num)
        short_name = fname.split('.')[0][-10:]
        axes[0,0].set_title(f"...{short_name}\n{label_str}", fontsize=10)
        axes[1,0].imshow(img_blur_vis)
        axes[1,0].set_title("Gaussian Blur Isoline")
        axes[2,0].axis('off')
        
        # Methods: IG, 1RF, 2RF
        methods = ['IG', '1RF', '2RF']
        
        for k, method in enumerate(methods):
            col = k + 1
            hm = results[method]['map'][i] # (32, 32)
            
            # Raw heatmap
            hm_vis = normalize_map(hm).detach().numpy()
            
            # Row 0: Heatmap Only
            axes[0, col].imshow(hm_vis, cmap='jet')
            axes[0, col].set_title(f"{method} Heatmap")
            
            # Row 1: Overlay
            axes[1, col].imshow(img_vis_np)
            axes[1, col].imshow(hm_vis, cmap='jet', alpha=0.5)
            axes[1, col].set_title(f"{method} Overlay")
            
            # Row 2: Metrics
            d = results[method]['del'][i]
            ins = results[method]['ins'][i]
            axes[2, col].text(0.5, 0.5, f"Del AUC: {d:.3f}\nIns AUC: {ins:.3f}", 
                              ha='center', va='center', fontsize=12)
            axes[2, col].axis('off')
            
        plt.tight_layout()
        plt.savefig(f"results/exp5_visuals/correct_sample_{samples_visualized}_{fname}.png")
        plt.close()
        
        samples_visualized += 1
        
    print(f"✅ Experiment 5 Completed. Visualized {samples_visualized} correct samples.")

if __name__ == "__main__":
    run_experiment_5()
