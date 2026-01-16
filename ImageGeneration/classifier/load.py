import torch
import torchvision
from model import CustomResNet
import os

def load_trained_model(weights_path, num_classes=50, device="cuda"):
    """
    Load trained ResNet model
    """
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Weights file not found: {weights_path}\n"
        )
    
    # Init model structure
    base = torchvision.models.resnet18(pretrained=False)
    model = CustomResNet(base, num_classes=num_classes).to(device)
    
    # Load weights
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    
    print(f"✅ Model loaded from {weights_path}")
    return model
