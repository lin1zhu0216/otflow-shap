import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from .model import MNISTResNet
# from model import MNISTResNet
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