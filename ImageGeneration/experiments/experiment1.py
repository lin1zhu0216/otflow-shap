
import os
import sys
import torch
import json
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from utils_exp import load_models, get_test_loader

def run_experiment_1():
    print("🚀 Starting Experiment 1: Axiom Sanity Checks (Efficiency)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Setup
    integrator, evaluator = load_models(device)
    test_loader = get_test_loader(batch_size=100) # One batch of 100 is enough for this check
    
    # Get 100 samples
    x_batch, labels = next(iter(test_loader))
    x_batch = x_batch.to(device)
    labels = labels.to(device)
    
    # Steps to test
    K_steps = [10, 20, 50, 100, 200]
    
    results = {
        "steps": [],
        "mae_residual": [],
        "rel_error": [],
        "mae_std": []
    }
    
    # 2. Inversion (Fixed for all K)
    print("🔹 Running Inversion (Data -> Noise)...")
    with torch.no_grad():
        z_batch = integrator.invert(x_batch)
        
        # Calculate Target Difference: f(x) - f(z)
        logits_x = integrator.classifier(x_batch)
        logits_z = integrator.classifier(z_batch)
        
        # We need differences for the target class
        # logits: (B, Classes)
        # Gather target logits
        target_indices = labels.view(-1, 1)
        val_x = logits_x.gather(1, target_indices).squeeze()
        val_z = logits_z.gather(1, target_indices).squeeze()
        
        logit_diff = val_x - val_z  # (B,)
        
    print(f"   Inversion Done. Mean Logit Diff: {logit_diff.mean().item():.4f}")

    # 3. Efficiency Loop
    print("🔹 Running Efficiency Check across K steps...")
    
    for K in K_steps:
        print(f"   Testing K={K}...")
        
        # Run Attribution
        # Note: Attribute requires grad
        shapley_map, _ = integrator.attribute(z_batch, labels, steps=K)
        
        # Compute Efficiency
        mae, rel_err = evaluator.compute_efficiency(shapley_map, logit_diff)
        
        # Calculate std of residual (not just mean) for error bars
        # From evaluator we only got mean. Let's recalculate manually for stats.
        shapley_sum = shapley_map.view(shapley_map.size(0), -1).sum(dim=1)
        res_abs = torch.abs(shapley_sum - logit_diff)
        mae_std = res_abs.std().item()
        
        print(f"      Validation MAE: {mae:.6f} | Rel: {rel_err:.4f}")
        
        results["steps"].append(K)
        results["mae_residual"].append(mae)
        results["rel_error"].append(rel_err)
        results["mae_std"].append(mae_std)

    # 4. Save Results
    res_dir = "results"
    os.makedirs(res_dir, exist_ok=True)
    json_path = os.path.join(res_dir, "exp1_efficiency.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=4)
        
    print(f"✅ Data saved to {json_path}")
    
    # 5. Plotting
    plot_efficiency(results, res_dir)

def plot_efficiency(results, res_dir):
    K = results["steps"]
    mae = results["mae_residual"]
    std = results["mae_std"]
    
    plt.figure(figsize=(8, 6))
    
    # Log-Log Plot
    plt.errorbar(K, mae, yerr=std, fmt='-o', capsize=5, ecolor='gray', label='Efficiency Residual (MAER)')
    
    plt.xscale('log')
    plt.yscale('log')
    
    # Add reference line slope -1
    # y = c * x^-1
    # match first point
    y_ref = [mae[0] * (K[0] / k) for k in K]
    plt.plot(K, y_ref, '--', color='red', alpha=0.5, label='Theoretical Slope -1 (Euler)')
    
    plt.xlabel("Integration Steps K (Log)")
    plt.ylabel("Mean Absolute Residual (Log)")
    plt.title("Exp 1: Axiom Sanity Check (Efficiency)")
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend()
    
    plt.xticks(K, labels=K) # Show actual K values on axis
    
    plot_path = os.path.join(res_dir, "exp1_efficiency_plot.png")
    plt.savefig(plot_path)
    print(f"✅ Plot saved to {plot_path}")

if __name__ == "__main__":
    run_experiment_1()
