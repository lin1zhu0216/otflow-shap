import torch.nn as nn

class MNISTResNet(nn.Module):
    """ResNet 适配 MNIST 10 分类"""
    def __init__(self, base_model):
        super().__init__()
        self.backbone = base_model
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, 10)

    def forward(self, x):
        return self.backbone(x)


class CustomResNet(nn.Module):
    """ResNet 适配自定义数据集分类"""
    def __init__(self, base_model, num_classes):
        super().__init__()
        self.backbone = base_model
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.backbone(x)