# coding=utf-8
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from model import CustomResNet, CustomDenseNet
from PIL import Image
import os
import argparse
import tqdm
import numpy as np

def get_transform(resize_dim=256):
    """获取测试时的预处理pipeline（与训练时保持一致）"""
    return transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.Resize((resize_dim, resize_dim), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # [-1, 1] normalization for Rectified Flow
    ])

def load_model(weights_path, arch="resnet18", num_classes=50, device="cuda"):
    """
    加载训练好的模型
    Args:
        weights_path: 权重文件路径
        arch: 'resnet18' or 'densenet121'
        num_classes: 类别数
        device: 'cuda' or 'cpu'
    """
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"权重文件不存在: {weights_path}")
    
    # 初始化模型结构
    if arch == "densenet121":
        print("加载 DenseNet-121 结构...")
        base = torchvision.models.densenet121(pretrained=False)
        model = CustomDenseNet(base, num_classes=num_classes).to(device)
    else:
        print("加载 ResNet-18 结构...")
        base = torchvision.models.resnet18(pretrained=False)
        model = CustomResNet(base, num_classes=num_classes).to(device)
    
    # 加载权重
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    
    print(f"✅ 模型加载成功: {weights_path}")
    return model

def predict_single_image(image_path, model, transform, device, class_names=None):
    """
    单张图片推理
    Args:
        image_path: 图片路径
        model: 加载好的模型
        transform: 预处理pipeline
        device: 设备
        class_names: 类别名称列表（可选）
    Returns:
        pred_class: 预测类别索引
        confidence: 置信度
        class_name: 类别名称（如果提供了class_names）
    """
    # 读取图片
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    # 推理
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0, predicted_class].item()
    
    class_name = class_names[predicted_class] if class_names else None
    return predicted_class, confidence, class_name

def test_on_dataset(model, data_path, transform, batch_size=64, device="cuda"):
    """
    在测试集上进行批量推理和评估
    Args:
        model: 加载好的模型
        data_path: 数据集根目录
        transform: 预处理pipeline
        batch_size: 批大小
        device: 设备
    Returns:
        accuracy: 准确率
        all_preds: 所有预测结果
        all_labels: 所有真实标签
        class_names: 类别名称列表
    """
    # 加载测试集
    test_dataset = ImageFolder(root=os.path.join(data_path, 'test'), transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    class_names = test_dataset.classes
    print(f"📊 测试集: {len(test_dataset)} 张图片, {len(class_names)} 个类别")
    
    # 批量推理
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm.tqdm(test_loader, desc="测试中")
        for images, labels in pbar:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # 计算准确率
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = (all_preds == all_labels).mean()
    
    return accuracy, all_preds, all_labels, class_names

def main():
    parser = argparse.ArgumentParser(description="CUB-50 分类器推理脚本")
    parser.add_argument("--weights", type=str, required=True, help="模型权重路径")
    parser.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "densenet121"], 
                        help="模型架构")
    parser.add_argument("--data_path", type=str, 
                        default="/home/zhangcenwei/workspace/RectifiedFlow/assets/CUB50_32",
                        help="数据集路径")
    parser.add_argument("--mode", type=str, default="test", choices=["test", "single"],
                        help="推理模式: test=测试集评估, single=单张图片")
    parser.add_argument("--image", type=str, default=None, 
                        help="单张图片路径（仅在mode=single时使用）")
    parser.add_argument("--batch_size", type=int, default=64, help="批大小")
    parser.add_argument("--resize_dim", type=int, default=256, help="图像分辨率")
    
    args = parser.parse_args()
    
    # 设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 使用设备: {device}")
    
    # 加载模型
    model = load_model(args.weights, arch=args.arch, num_classes=50, device=device)
    
    # 获取预处理
    transform = get_transform(resize_dim=args.resize_dim)
    
    # 执行推理
    if args.mode == "test":
        # 测试集评估
        print("=" * 60)
        print("模式: 测试集批量评估")
        print("=" * 60)
        
        accuracy, all_preds, all_labels, class_names = test_on_dataset(
            model, args.data_path, transform, args.batch_size, device
        )
        
        print("\n" + "=" * 60)
        print(f"✅ 测试集准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print("=" * 60)
        
    elif args.mode == "single":
        # 单张图片推理
        if not args.image:
            raise ValueError("单张图片模式需要指定 --image 参数")
        
        print("=" * 60)
        print("模式: 单张图片推理")
        print(f"图片: {args.image}")
        print("=" * 60)
        
        # 加载类别名称
        dataset = ImageFolder(root=os.path.join(args.data_path, 'test'))
        class_names = dataset.classes
        
        pred_class, confidence, class_name = predict_single_image(
            args.image, model, transform, device, class_names
        )
        
        print(f"\n预测结果:")
        print(f"  类别ID: {pred_class}")
        print(f"  类别名称: {class_name}")
        print(f"  置信度: {confidence:.4f} ({confidence*100:.2f}%)")
        print("=" * 60)

if __name__ == "__main__":
    main()
