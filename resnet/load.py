import torch
import torchvision
from .model import MNISTResNet
import os

def load_trained_model(weights_path="./resnet/weights/resnet_mnist.pth", device="cuda"):
    """
    加载已训练好的 ResNet 模型
    
    Args:
        weights_path: 权重文件路径
        device: 运行设备
    
    Returns:
        MNISTResNet: 加载了权重的模型
    """
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"权重文件不存在: {weights_path}\n"
            f"请先运行: python -m resnet.train"
        )
    
    # 初始化模型结构
    base = torchvision.models.resnet18(pretrained=False)
    model = MNISTResNet(base).to(device)
    
    # 加载权重
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    
    print(f"✅ Model loaded from {weights_path}")
    return model