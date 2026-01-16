
import os
import sys
import torch
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim
import torch.nn.functional as F
import torchvision.models as models

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from experiments.utils_exp import get_test_loader
from pipeline.shapley_engine import ClassifierWrapper, FlowShapleyIntegrator
from models.ncsnpp import NCSNpp
from classifier.model import CustomResNet
from configs.rectified_flow.cub200_rf_finetune_32 import get_config

# --- Constants ---
CHECKPOINTS = {
    '1RF_A': '/home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/logs/cub200_32_finetune_seedA/checkpoints/checkpoint_30.pth',
    '1RF_B': '/home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/logs/cub200_32_finetune_seedB/checkpoints/checkpoint_30.pth',
    '1RF_C': '/home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/logs/cub200_32_finetune_seedC/checkpoints/checkpoint_30.pth',
    '2RF_A': '/home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/logs/cub200_32_reflow_train_seedA/checkpoints/checkpoint_30.pth',
    '2RF_B': '/home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/logs/cub200_32_reflow_train_seedB/checkpoints/checkpoint_30.pth',
    '2RF_C': '/home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/logs/cub200_32_reflow_train_seedC/checkpoints/checkpoint_30.pth',
}

CLASSIFIER_PATH = "/home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/classifier/classifier/weights/resnet_cub50_stage2.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = "experiments/results/exp3_canonicality"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Helper Functions ---

def load_flow_model(ckpt_path):
    print(f"   Loading Flow Model from {ckpt_path}...")
    config = get_config()
    config.device = DEVICE
    # config.training.seed = 42 # Doesn't matter for inference
    
    score_model = NCSNpp(config).to(DEVICE)
    score_model = torch.nn.DataParallel(score_model)
    
    try:
        loaded_state = torch.load(ckpt_path, map_location=DEVICE)
        # Check if model state dict is wrapped in 'model' key
        state_dict = loaded_state['model'] if 'model' in loaded_state else loaded_state
        score_model.load_state_dict(state_dict, strict=True)
    except Exception as e:
        print(f"Error loading {ckpt_path}: {e}")
        # Try loading without strict (sometimes EMA or extra keys exist)
        score_model.load_state_dict(state_dict, strict=False)
        print("   Loaded with strict=False")
        
    score_model.eval()
    return score_model

def load_classifier():
    print("   Loading Classifier...")
    base_resnet = models.resnet18(pretrained=False)
    classifier = CustomResNet(base_resnet, num_classes=50).to(DEVICE)
    classifier.load_state_dict(torch.load(CLASSIFIER_PATH, map_location=DEVICE))
    classifier.eval()
    return ClassifierWrapper(classifier).to(DEVICE)

def filter_samples(loader, classifier, target_count=50, conf_threshold=0.6):
    print(f"\n🔍 Filtering Samples: Correct & Confidence > {conf_threshold}")
    selected_x = []
    selected_y = []
    
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            
            logits = classifier(x)
            probs = F.softmax(logits, dim=1)
            conf, pred = torch.max(probs, dim=1)
            
            # Criteria: Correct prediction AND High Confidence
            mask = (pred == y) & (conf > conf_threshold)
            
            if mask.sum() > 0:
                selected_x.append(x[mask])
                selected_y.append(y[mask])
                
            total_found = sum([len(b) for b in selected_x])
            print(f"   Found {total_found}/{target_count}...", end='\r')
            if total_found >= target_count:
                break
                
    if total_found == 0:
        raise ValueError("No samples passed the filter! Check threshold or classifier accuracy.")

    x_final = torch.cat(selected_x)[:target_count]
    y_final = torch.cat(selected_y)[:target_count]
    print(f"\n✅ Filtered {len(x_final)} samples.")
    return x_final, y_final

def calculate_metrics(maps_list):
    """
    Compute Stability Metrics for a list of attribution maps (N_seeds, C, H, W)
    maps_list: list of 3 numpy arrays usually (3, 32, 32) (averaged over channels or kept?)
    Saliency maps are usually visualized as grayscale (mean over C) or sum.
    Let's use sum over channels for stability metrics to focus on spatial structure.
    """
    # Preprocess: Normalize maps to [0,1] for fair comparison
    processed_maps = []
    for m in maps_list:
        # m: (3, 32, 32) -> sum to (32, 32)
        m_2d = np.sum(m, axis=0) 
        # Normalize
        m_norm = (m_2d - m_2d.min()) / (m_2d.max() - m_2d.min() + 1e-8)
        processed_maps.append(m_norm)
        
    # 1. Variance
    stack = np.stack(processed_maps, axis=0) # (3, 32, 32)
    variance_map = np.var(stack, axis=0)
    avg_variance = np.mean(variance_map)
    
    # 2. SSIM (Pairwise)
    ssim_scores = []
    n = len(processed_maps)
    for i in range(n):
        for j in range(i+1, n):
            # data_range=1.0 since we normalized
            s = ssim(processed_maps[i], processed_maps[j], data_range=1.0)
            ssim_scores.append(s)
    avg_ssim = np.mean(ssim_scores)
    
    # 3. Spearman Rank Correlation (Pairwise)
    # Flatten maps to compare pixel rankings
    spearman_scores = []
    for i in range(n):
        for j in range(i+1, n):
            flat_i = processed_maps[i].flatten()
            flat_j = processed_maps[j].flatten()
            corr, _ = spearmanr(flat_i, flat_j)
            spearman_scores.append(corr)
    avg_spearman = np.mean(spearman_scores)
    
    return avg_variance, avg_ssim, avg_spearman

# --- Main Experiment ---

def run_experiment_3():
    print("🚀 Starting Experiment 3: Canonicality & Stability (Rigorous)")
    
    # 1. Setup
    classifier = load_classifier()
    test_loader = get_test_loader(batch_size=100)
    
    # 2. Filter Data
    x_batch, labels = filter_samples(test_loader, classifier, target_count=50, conf_threshold=0.6)
    
    # 3. Model Zoo Setup
    num_samples = len(x_batch)
    # Storage now uses model_names as keys for precise tracking
    storage = {i: {} for i in range(num_samples)}
    
    for model_name, ckpt_path in CHECKPOINTS.items():
        print(f"\n🔄 Processing Model: {model_name}")
        flow_model = load_flow_model(ckpt_path)
        integrator = FlowShapleyIntegrator(flow_model, classifier)
        
        with torch.no_grad():
            z = integrator.invert(x_batch)
            
        mini_bs = 10
        for i in range(0, num_samples, mini_bs):
            end = min(i + mini_bs, num_samples)
            z_mini = z[i:end]
            lbl_mini = labels[i:end]
            
            phi, action = integrator.attribute(z_mini, lbl_mini, steps=100)
            
            cpu_phis = phi.detach().cpu().numpy() # (B, 3, 32, 32)
            cpu_actions = action.detach().cpu().numpy() # (B,)
            
            for k in range(end - i):
                idx = i + k
                storage[idx][model_name] = {
                    'map': cpu_phis[k],
                    'action': cpu_actions[k]
                }
                    
            print(f"   Processed {end}/{num_samples}", end='\r')
            
        del flow_model, integrator
        torch.cuda.empty_cache()
        
    # 4. Compute Metrics & Aggregate
    print("\n\n📊 Computing Stability & Aggregating Results...")
    
    results_list = []
    
    for i in range(num_samples):
        # Group 1 (Random) Maps & Actions
        maps_1rf = [storage[i][f'1RF_{seed}']['map'] for seed in ['A', 'B', 'C']]
        actions_1rf = [storage[i][f'1RF_{seed}']['action'] for seed in ['A', 'B', 'C']]
        
        # Group 2 (OT) Maps & Actions
        maps_2rf = [storage[i][f'2RF_{seed}']['map'] for seed in ['A', 'B', 'C']]
        actions_2rf = [storage[i][f'2RF_{seed}']['action'] for seed in ['A', 'B', 'C']]
        
        # Stability Metrics (Group-wise)
        var_1, ssim_1, rank_1 = calculate_metrics(maps_1rf)
        var_2, ssim_2, rank_2 = calculate_metrics(maps_2rf)
        
        record = {
            'sample_idx': i,
            'var_1rf': var_1, 'var_2rf': var_2,
            'ssim_1rf': ssim_1, 'ssim_2rf': ssim_2,
            'rank_1rf': rank_1, 'rank_2rf': rank_2,
            'action_1rf_mean': np.mean(actions_1rf),
            'action_2rf_mean': np.mean(actions_2rf)
        }
        
        # Add Per-Seed Actions for Pairwise Analysis
        for seed in ['A', 'B', 'C']:
            record[f'action_1rf_{seed}'] = storage[i][f'1RF_{seed}']['action']
            record[f'action_2rf_{seed}'] = storage[i][f'2RF_{seed}']['action']
            
        results_list.append(record)
        
    df = pd.DataFrame(results_list)
    csv_path = os.path.join(OUTPUT_DIR, 'exp3_metrics.csv')
    df.to_csv(csv_path, index=False)
    print(f"✅ Quantitative Results saved to {csv_path}")
    
    # 5. Visualization
    plot_boxplots(df)
    plot_pairwise_scatter(df)
    plot_qualitative_grid(x_batch, storage, num_examples=1)
    
def plot_boxplots(df):
    # Action
    plt.figure(figsize=(5, 5))
    # We use the per-seed columns for boxplot to show distribution of ALL models
    # Melt all 6 columns
    action_cols = [f'action_{m}_{s}' for m in ['1rf', '2rf'] for s in ['A', 'B', 'C']]
    action_data = pd.melt(df, value_vars=action_cols,var_name='Model_Seed', value_name='Action')
    
    # Create a simplified 'Model Type' column
    action_data['Model'] = action_data['Model_Seed'].apply(lambda x: '1-RF' if '1rf' in x else '2-RF')
    
    sns.boxplot(x='Model', y='Action', data=action_data, hue='Model', palette=['#e74c3c', '#2ecc71'], legend=False)
    plt.title("Action Distribution (Across All Seeds)")
    plt.savefig(os.path.join(OUTPUT_DIR, "boxplot_action.png"))
    plt.close()
    
    # Stability: Variance
    plt.figure(figsize=(5, 5))
    var_data = pd.melt(df, value_vars=['var_1rf', 'var_2rf'], var_name='Model', value_name='Variance')
    var_data['Model'] = var_data['Model'].map({'var_1rf': '1-RF', 'var_2rf': '2-RF'})
    sns.boxplot(x='Model', y='Variance', data=var_data, hue='Model', palette=['#e74c3c', '#2ecc71'], legend=False)
    plt.title("Explanation Variance")
    plt.savefig(os.path.join(OUTPUT_DIR, "boxplot_variance.png"))
    plt.close()
    
    # Stability: SSIM
    plt.figure(figsize=(5, 5))
    ssim_data = pd.melt(df, value_vars=['ssim_1rf', 'ssim_2rf'], var_name='Model', value_name='SSIM')
    ssim_data['Model'] = ssim_data['Model'].map({'ssim_1rf': '1-RF', 'ssim_2rf': '2-RF'})
    sns.boxplot(x='Model', y='SSIM', data=ssim_data, hue='Model', palette=['#e74c3c', '#2ecc71'], legend=False)
    plt.title("Explanation SSIM")
    plt.savefig(os.path.join(OUTPUT_DIR, "boxplot_ssim.png"))
    plt.close()

def plot_pairwise_scatter(df):
    plt.figure(figsize=(6, 6))
    
    colors = {'A': 'red', 'B': 'green', 'C': 'blue'}
    markers = {'A': 'o', 'B': '^', 'C': 's'}
    
    # Plot each seed pair
    for seed in ['A', 'B', 'C']:
        x = df[f'action_1rf_{seed}']
        y = df[f'action_2rf_{seed}']
        plt.scatter(x, y, c=colors[seed], marker=markers[seed], label=f'Seed {seed}', alpha=0.6, edgecolors='w')
        
    # Diagonal line
    lims = [
        np.min([df[[c for c in df.columns if 'action' in c]].min().min(), 0]), 
        np.max([df[[c for c in df.columns if 'action' in c]].max().max(), 1])
    ]
    plt.plot(lims, lims, 'k--', alpha=0.75, zorder=0)
    
    plt.xlabel("1-RF Action (Random)")
    plt.ylabel("2-RF Action (OT)")
    plt.title("Pairwise Action Reduction\n(Points below diagonal = Improvement)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(OUTPUT_DIR, "scatter_pairwise_action.png"))
    plt.close()
    
def plot_qualitative_grid(x_batch, storage, num_examples=1):
    # Plot grid: Input | 1-RF A | 1-RF B | 1-RF C | 2-RF A | 2-RF B | 2-RF C
    for i in range(num_examples):
        fig, axes = plt.subplots(1, 7, figsize=(20, 3))
        
        # Input
        img = x_batch[i].cpu().permute(1, 2, 0).numpy()
        img = (img * 0.5 + 0.5).clip(0, 1) # Denormalize
        axes[0].imshow(img)
        axes[0].set_title("Input")
        axes[0].axis('off')
        
        # 1-RF x 3
        for j, seed in enumerate(['A', 'B', 'C']):
            m = storage[i][f'1RF_{seed}']['map']
            heatmap = np.sum(m, axis=0) # Sum channels
            axes[1+j].imshow(heatmap, cmap='jet')
            axes[1+j].set_title(f"1-RF Seed {seed}")
            axes[1+j].axis('off')
            
        # 2-RF x 3
        for j, seed in enumerate(['A', 'B', 'C']):
            m = storage[i][f'2RF_{seed}']['map']
            heatmap = np.sum(m, axis=0)
            axes[4+j].imshow(heatmap, cmap='jet')
            axes[4+j].set_title(f"2-RF Seed {seed}")
            axes[4+j].axis('off')
            
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"qualitative_sample_{i}.png"))
        plt.close()

if __name__ == "__main__":
    run_experiment_3()
