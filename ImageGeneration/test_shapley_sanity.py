
import os
import sys
import torch
import torchvision.models as models
import numpy as np

# Add current directory to path to allow imports
sys.path.append(os.getcwd())

# Import Project Modules
from configs.default_cifar10_configs import get_default_configs
from models.ncsnpp import NCSNpp
from classifier.model import CustomResNet
from pipeline.shapley_engine import ClassifierWrapper, FlowShapleyIntegrator

def test_shapley_engine():
    print("🚀 Starting Shapley Engine Sanity Check...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   Device: {device}")

    # 1. Mock Flow Model
    print("🔹 Initializing Dummy Flow Model (NCSNpp)...")
    config = get_default_configs()
    config.device = device
    # Reduce size for speed test
    config.model.nf = 32 
    config.model.ch_mult = (1, 2, 2)
    config.model.num_res_blocks = 1
    config.model.attn_resolutions = (16,)
    
    flow_model = NCSNpp(config).to(device)
    flow_model.eval()

    # 2. Mock Classifier
    print("🔹 Initializing Dummy Classifier (ResNet18)...")
    # Use untrained resnet for speed
    base_resnet = models.resnet18(pretrained=False)
    classifier = CustomResNet(base_resnet, num_classes=200).to(device)
    classifier.eval()

    # 3. Initialize Engine components
    print("🔹 Initializing Shapley Engine Components...")
    wrapper = ClassifierWrapper(classifier).to(device)
    integrator = FlowShapleyIntegrator(flow_model, wrapper)
    integrator.eps = 1e-2 # Larger eps for fast test
    
    # 4. Generate Dummy Data
    batch_size = 2
    x = torch.randn(batch_size, 3, 32, 32).to(device) # [-1, 1] essentially
    targets = torch.tensor([0, 1]).to(device)

    # 5. Test Inversion
    print("🔹 Testing Inversion (RK45)...")
    try:
        z = integrator.invert(x)
        print(f"   ✅ Inversion Success. Z Shape: {z.shape}")
        assert z.shape == x.shape
    except Exception as e:
        print(f"   ❌ Inversion Failed: {e}")
        raise e

    # 6. Test Attribution
    print("🔹 Testing Attribution (Euler 10 Steps)...")
    try:
        # Run small steps for speed
        shapley, action = integrator.attribute(z, targets, steps=10)
        print(f"   ✅ Attribution Success.")
        print(f"      Shapley Map Shape: {shapley.shape} (Matches Input?)")
        print(f"      Action Value: {action} (Size: {action.shape})")
        assert shapley.shape == x.shape
        assert action.shape[0] == batch_size
    except Exception as e:
        print(f"   ❌ Attribution Failed: {e}")
        raise e

    print("\n🎉 All Systems Go! Shapley Engine is ready for experiments.")

if __name__ == "__main__":
    with torch.no_grad(): # Context manager usually for infer, but attr needs grad.
        # Note: Attribute needs grad enabled for classifier. 
        # But we are in main. Let's run it.
        pass
    
    test_shapley_sanity()
