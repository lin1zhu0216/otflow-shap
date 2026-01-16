
import os
import sys
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Setup path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from configs.rectified_flow.cifar10_rf_gaussian_ddpmpp import get_config
from models.ncsnpp import NCSNpp
from classifier.model import CustomResNet
from pipeline.shapley_engine import ClassifierWrapper, FlowShapleyIntegrator

def load_image(path, device):
    """Load and preprocess image to match model input [-1, 1], 32x32"""
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    img = Image.open(path).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(device)
    return tensor

def unnormalize(tensor):
    """Convert [-1, 1] tensor to [0, 1] numpy for visualization"""
    tensor = (tensor.detach().cpu() + 1) / 2
    tensor = tensor.clamp(0, 1)
    img = tensor.squeeze().permute(1, 2, 0).numpy()
    return img

def run_viz():
    print("🚀 Starting Trajectory Visualization...")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Models
    print("🔹 Loading Models...")
    config = get_config()
    config.device = device
    score_model = NCSNpp(config).to(device)
    score_model = torch.nn.DataParallel(score_model)
    
    ckpt_path = "/home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/logs/2_rectified_flow/checkpoints/checkpoint_6.pth"
    score_model.load_state_dict(torch.load(ckpt_path, map_location=device)['model'], strict=True)
    score_model.eval()
    
    base_resnet = models.resnet18(pretrained=False)
    classifier = CustomResNet(base_resnet, num_classes=50).to(device)
    cls_ckpt_path = "/home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/classifier/classifier/weights/resnet_cub50_stage2.pth"
    classifier.load_state_dict(torch.load(cls_ckpt_path, map_location=device))
    classifier.eval()
    
    wrapper = ClassifierWrapper(classifier).to(device)
    integrator = FlowShapleyIntegrator(score_model, wrapper)
    
    # 2. Load Sample Image
    img_path = "/home/zhangcenwei/workspace/RectifiedFlow/assets/CUB50_32/test/019.Gray_Catbird/Gray_Catbird_0101_21178.jpg"
    print(f"🔹 Loading Sample: {img_path}")
    x_data = load_image(img_path, device)
    
    # 3. Get Classification
    with torch.no_grad():
        logits = wrapper(x_data)
        probs = torch.softmax(logits, dim=1)
        top_prob, top_class = probs.max(1)
        print(f"   Pred Class: {top_class.item()} (Prob: {top_prob.item():.4f})")
        
    targets = top_class
    
    # 4. Inversion Visualization (Data -> Noise)
    print("🔹 Running Inversion (Data -> Noise)...")
    z_spec, inv_traj = integrator.invert(x_data, return_trajectory=True)
    # inv_traj is a list of tensors (B, C, H, W)
    
    # 5. Attribution / Generation Visualization (Noise -> Data)
    print("🔹 Running Attribution/Generation (Noise -> Data)...")
    # For visualization, simple attribution or just flow generation is roughly same path physically
    shapley, action, attr_traj = integrator.attribute(z_spec, targets, steps=100, return_trajectory=True)
    
    # 6. Plotting
    print("🔹 plotting...")
    
    # We want to show:
    # Row 1: Inversion Steps (Data -> Noise)
    # Row 2: Attribution Steps (Noise -> Data)
    
    # Sample 5 evenly spaced frames from each trajectory
    inv_indices = np.linspace(0, len(inv_traj)-1, 6, dtype=int)
    attr_indices = np.linspace(0, len(attr_traj)-1, 6, dtype=int)
    
    fig, axes = plt.subplots(2, 6, figsize=(15, 6))
    plt.suptitle(f"Shapley Flow Trajectory\nClass: {top_class.item()} | Conf: {top_prob.item():.2f} | Action: {action.mean().item():.2f}", fontsize=14)
    
    # Plot Inversion
    for i, idx in enumerate(inv_indices):
        ax = axes[0, i]
        img = unnormalize(torch.from_numpy(inv_traj[idx]) if isinstance(inv_traj[idx], np.ndarray) else inv_traj[idx])
        ax.imshow(img)
        ax.axis('off')
        if i == 0: ax.set_title("Data (t=1)")
        if i == 5: ax.set_title("Noise (t=0)")
        
    axes[0, 0].set_ylabel("Inversion", fontsize=12, labelpad=10, rotation=90)

    # Plot Attribution (Reversed time 0->1)
    for i, idx in enumerate(attr_indices):
        ax = axes[1, i]
        # attr_traj is [t=0, ..., t=1]
        img = unnormalize(torch.from_numpy(attr_traj[idx]) if isinstance(attr_traj[idx], np.ndarray) else attr_traj[idx])
        ax.imshow(img)
        ax.axis('off')
        if i == 0: ax.set_title("Noise (t=0)")
        if i == 5: ax.set_title("Data (t=1)")
        
    axes[1, 0].set_ylabel("Attribution", fontsize=12, labelpad=10, rotation=90)
        
    save_path = "trajectory_viz.png"
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"✅ Visualization saved to {save_path}")

if __name__ == "__main__":
    run_viz()
