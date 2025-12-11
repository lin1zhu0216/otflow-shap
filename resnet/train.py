import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from .model import MNISTResNet, CustomResNet
# from model import MNISTResNet, CustomResNet
import os

def train_resnet_on_mnist(epochs=2, batch_size=128, lr=1e-4, device="cuda", save_path="./resnet/weights/resnet_mnist.pth"):
    """在 MNIST 数据集上训练 ResNet18"""
    
    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    # 加载数据集
    mnist_train = torchvision.datasets.MNIST(
        root="./data", train=True, transform=transform, download=True
    )
    mnist_test = torchvision.datasets.MNIST(
        root="./data", train=False, transform=transform, download=True
    )
    
    train_loader = DataLoader(mnist_train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(mnist_test, batch_size=batch_size, shuffle=False)
    
    # 初始化模型
    base = torchvision.models.resnet18(pretrained=True)
    model = MNISTResNet(base).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # 训练循环
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Model saved to {save_path}")
    
    return model, test_loader

if __name__ == "__main__":
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}\n")
    
    model, test_loader = train_resnet_on_mnist(
        epochs=100,  # 可以训练更多轮
        batch_size=128,
        lr=1e-4,
        device=device,
        save_path="./weights/resnet_mnist.pth"
    )
    
    # 简单测试
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    print(f"\n📊 Test Accuracy: {accuracy:.2f}%")


def train_resnet_on_cub50(epochs=50, batch_size=32, lr=1e-4, device="cuda",
                          data_path="./data/CUB50", save_path="./weights/resnet_cub50.pth"):
    """在 CUB50 数据集上全量微调 ResNet18"""

    # 数据预处理 - 使用 ImageNet 预训练模型的标准预处理
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 加载数据集 - 使用全量数据训练
    dataset = ImageFolder(root=data_path, transform=transform)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    num_classes = len(dataset.classes)
    print(f"Dataset: {data_path}")
    print(f"Number of classes: {num_classes}")
    print(f"Total samples: {len(dataset)}")
    print(f"Classes: {dataset.classes[:5]}... (showing first 5)\n")

    # 初始化模型 - 使用预训练的 ResNet18 并修改最后的全连接层
    base = torchvision.models.resnet18(pretrained=True)
    model = CustomResNet(base, num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 训练循环
    print("Starting training...\n")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        avg_loss = total_loss / len(train_loader)
        accuracy = 100 * correct / total
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")

    # 保存模型
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)
    print(f"\n✅ Model saved to {save_path}")

    return model