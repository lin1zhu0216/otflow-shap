# coding=utf-8
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from model import CustomResNet, CustomDenseNet
import os
import tqdm

def train_classifier_on_cub50(epochs=100, batch_size=64, lr=0.005, device="cuda",
                              data_path="/home/zhangcenwei/workspace/RectifiedFlow/assets/CUB50_32", 
                              save_path="./classifier/weights/model_cub50.pth",
                              resume_path=None, strong_aug=False, arch="resnet18"):
    """
    Train Classifier on CUB50
    Args:
        arch (str): 'resnet18' or 'densenet121'
    """
    RESIZE_DIM = 256
    CUTOUT_PROB = 0.3
    
    stage_name = "Stage 2 (StrongAug)" if strong_aug else "Stage 1 (WeakAug)"
    print(f"🚀 {stage_name} | Arch: {arch} | Res: {RESIZE_DIM}x{RESIZE_DIM} | LR: {lr}")

    # ============================
    # 1. Pipeline
    # ============================
    augmentations = [
        transforms.Resize((32, 32)),
        transforms.Resize((RESIZE_DIM, RESIZE_DIM), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomCrop(RESIZE_DIM, padding=32),
        transforms.RandomHorizontalFlip(),
    ]
    
    if strong_aug:
        augmentations.append(transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10))
    
    augmentations.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # [-1, 1] normalization for Rectified Flow
    ])
    
    # Cutout restored - using RandomErasing
    if strong_aug:
        augmentations.append(transforms.RandomErasing(p=CUTOUT_PROB, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0, inplace=False))

    transform_train = transforms.Compose(augmentations)
    
    transform_test = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.Resize((RESIZE_DIM, RESIZE_DIM), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # [-1, 1] normalization for Rectified Flow
    ])

    train_dataset = ImageFolder(root=os.path.join(data_path, 'train'), transform=transform_train)
    test_dataset = ImageFolder(root=os.path.join(data_path, 'test'), transform=transform_test)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    num_classes = len(train_dataset.classes)
    
    # ============================
    # 2. Model Selection
    # ============================
    if arch == "densenet121":
        print("Loading Pretrained DenseNet-121...")
        base = torchvision.models.densenet121(pretrained=True) 
        model = CustomDenseNet(base, num_classes=num_classes).to(device)
    else:
        print("Loading Pretrained ResNet-18...")
        base = torchvision.models.resnet18(pretrained=True) 
        model = CustomResNet(base, num_classes=num_classes).to(device)
    
    if resume_path:
        if os.path.exists(resume_path):
            print(f"📥 Loading Checkpoint: {resume_path}")
            model.load_state_dict(torch.load(resume_path))
        else:
            print(f"⚠️ Checkpoint {resume_path} not found!")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    # Always Use SGD
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_acc = 0.0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm.tqdm(train_loader, desc=f"Ep {epoch+1}/{epochs}", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            pbar.set_postfix({'loss': loss.item(), 'acc': 100*correct/total, 'lr': optimizer.param_groups[0]['lr']})
        
        scheduler.step()
        
        # Evaluate
        model.eval()
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
        
        test_acc = 100 * test_correct / test_total
        avg_loss = total_loss / len(train_loader)

        print(f"Ep {epoch+1}: Loss {avg_loss:.4f} | Train {100*correct/total:.1f}% | Test {test_acc:.2f}%")

        if test_acc > best_acc:
            best_acc = test_acc
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"🔥 New Best: {best_acc:.2f}%")

    print(f"Finished. Best Test Accuracy: {best_acc:.2f}%")
    return model

# Alias for backward compatibility if needed
def train_resnet_on_cub50(**kwargs):
    kwargs['arch'] = 'resnet18'
    return train_classifier_on_cub50(**kwargs)

if __name__ == "__main__":
    train_classifier_on_cub50()
