import torch.nn as nn
import torchvision.models as models

class CustomResNet(nn.Module):
    """Standard ResNet18 wrapper (Pretrained)"""
    def __init__(self, base_model, num_classes):
        super().__init__()
        self.backbone = base_model
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.backbone(x)

class CustomDenseNet(nn.Module):
    """DenseNet-121 wrapper (Pretrained)"""
    def __init__(self, base_model, num_classes):
        super().__init__()
        self.backbone = base_model
        # DenseNet uses 'classifier' instead of 'fc'
        num_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.backbone(x)
