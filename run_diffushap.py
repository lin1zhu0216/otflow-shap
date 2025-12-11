#!/usr/bin/env python
"""
运行 DiffuSHAP 的便捷脚本
从项目根目录运行，避免导入路径问题

使用方法:
  python run_diffushap.py --masker diffusion  # 使用 Diffusion Inpainting (默认)
  python run_diffushap.py --masker blur       # 使用 SHAP 内置的 blur masker
"""

import torch
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import shap
import random
import argparse

# 确保在项目根目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 导入模块
from diffusion_model import load_ddpm_repaint_pipeline
from diffushap import DiffusionInpainter, DiffusionSHAPExplainer
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from PIL import Image

# GPU 设备选择
# 选项: "0" (GPU 0), "1" (GPU 1), "0,1" (多 GPU), "" (所有 GPU)
# 当前使用 GPU 1（GPU 0 已用满）
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='运行 DiffuSHAP 或使用 SHAP 内置 masker')
    parser.add_argument(
        '--masker',
        type=str,
        choices=['diffusion', 'blur'],
        default='diffusion',
        help='选择 masker 类型: diffusion (默认) 或 blur (SHAP 内置)'
    )
    parser.add_argument(
        '--blur-kernel',
        type=int,
        default=10,
        help='blur masker 的模糊核大小 (默认: 10)'
    )
    parser.add_argument(
        '--test-idx',
        type=int,
        default=42,
        help='测试图像在数据集中的索引 (默认: 42)'
    )
    parser.add_argument(
        '--n-evals',
        type=int,
        default=500,
        help='SHAP 评估次数 (默认: 1000)'
    )
    parser.add_argument(
        '--inference-steps',
        type=int,
        default=1000,
        help='Diffusion 推理步数 (默认: 1000, 仅在使用 diffusion masker 时有效)'
    )
    return parser.parse_args()

def main():
    # 解析命令行参数
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Masker type: {args.masker}")
    if args.masker == 'blur':
        print(f"Blur kernel size: {args.blur_kernel}")
    else:
        print(f"Diffusion inference steps: {args.inference_steps}")
    print()

    # ============================================================
    # 步骤 1: 加载训练好的 ResNet 模型
    # ============================================================
    print("=" * 60)
    print("STEP 1: Loading Trained ResNet on CUB50")
    print("=" * 60)

    # 加载训练好的模型
    def load_trained_model(weights_path, num_classes, device):
        model = torchvision.models.resnet18(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, num_classes)

        # 加载权重并去除 'backbone.' 前缀
        state_dict = torch.load(weights_path, map_location=device)
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace('backbone.', '')  # 去除前缀
            new_state_dict[new_key] = value

        model.load_state_dict(new_state_dict)
        model.to(device)
        model.eval()
        return model

    model = load_trained_model(
        weights_path="./weights/resnet_cub50.pth",
        num_classes=50,
        device=device
    )

    # ============================================================
    # 步骤 2: 加载测试数据
    # ============================================================
    print("=" * 60)
    print("STEP 2: Loading CUB50 Test Data")
    print("=" * 60)

    # CUB50 数据预处理
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 准备逆变换（用于可视化）
    inv_transform = transforms.Compose([
        transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        ),
    ])

    # 加载 CUB50 数据集
    cub50_dataset = ImageFolder(root="./data/CUB50_crop/train", transform=transform)

    # 获取类别名称（去除序号前缀，只保留鸟的名字）
    class_names = [name.split('.', 1)[1].replace('_', ' ') if '.' in name else name.replace('_', ' ')
                   for name in cub50_dataset.classes]
    class_names_with_idx = [f"{i:03d}.{name}" for i, name in enumerate(class_names)]

    print(f"Number of CUB50 classes: {len(class_names)}")
    print(f"Sample classes: {class_names[:3]}")
    print(f"Total images in dataset: {len(cub50_dataset)}\n")

    # 选择单张测试图像（使用命令行参数）
    test_img_idx = args.test_idx  # 数据集中的索引
    random.seed(42)

    # 加载选中的图像
    img, label = cub50_dataset[test_img_idx]
    image_path = cub50_dataset.imgs[test_img_idx][0]

    # 转换为 batch 格式以兼容现有代码
    X = img.unsqueeze(0)  # (1, 3, 64, 64)
    y = torch.tensor([label])
    image_paths = [image_path]

    print(f"数据形状: X={X.shape}, y={y.shape}")
    print(f"\n选中的图像:")
    print(f"  数据集索引: {test_img_idx}")
    print(f"  类别: {class_names_with_idx[label]}")
    print(f"  文件: {os.path.basename(image_path)}")

    # ============================================================
    # 步骤 3: 定义 predict 函数
    # ============================================================
    def predict(img: np.ndarray) -> torch.Tensor:
        """
        输入: numpy数组 (batch, height, width, channels) 或 (batch, channels, height, width)
        输出: 模型预测 logits
        """
        img = torch.Tensor(img)

        # 转换为 NCHW 格式
        if img.dim() == 4:
            if img.shape[-1] == 3:  # NHWC -> NCHW
                img = img.permute(0, 3, 1, 2)
        elif img.dim() == 3:
            if img.shape[-1] == 3:  # HWC -> CHW
                img = img.permute(2, 0, 1)

        img = img.to(device)
        with torch.no_grad():
            output = model(img)
        return output


    # ============================================================
    # 步骤 4: 准备测试样本
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 4: Preparing test sample")
    print("=" * 60)

    img_idx = 0  # 批次中的索引（现在只有 1 张图片）

    # 将图像转换为 NHWC 格式用于 SHAP
    X_nhwc = X.permute(0, 2, 3, 1).cpu().numpy()  # (1, 64, 64, 3)

    true_label = y[img_idx].item()
    class_name = class_names_with_idx[true_label]
    dataset_idx = test_img_idx  # 使用实际的数据集索引

    print(f"\n正在准备解释的图像:")
    print(f"  数据集索引: {dataset_idx}")
    print(f"  真实标签: {true_label} ({class_name})")
    print(f"  文件: {os.path.basename(image_paths[img_idx])}")
    print(f"  X_nhwc 形状: {X_nhwc.shape}")
    print(f"  X_nhwc 数据类型: {X_nhwc.dtype}")
    print(f"  X_nhwc 值范围: [{X_nhwc.min():.3f}, {X_nhwc.max():.3f}]")

    # 测试预测
    out = predict(X_nhwc[img_idx:img_idx+1])
    pred_probs = torch.softmax(out, dim=1).cpu().numpy()
    pred_label = np.argmax(pred_probs)
    pred_class_name = class_names_with_idx[pred_label]
    print(f"\n模型预测:")
    print(f"  预测类别: {pred_label} ({pred_class_name})")
    print(f"  置信度: {pred_probs[0, pred_label]:.4f}")

    # ============================================================
    # 步骤 5: 创建 Masker (根据命令行参数选择类型)
    # ============================================================
    print("\n" + "=" * 60)
    print(f"STEP 5: Initializing {args.masker.upper()} Masker")
    print("=" * 60)

    inference_steps = args.inference_steps

    if args.masker == 'blur':
        # 使用 SHAP 内置的 blur masker
        masker = shap.maskers.Image("blur(%d,%d)" % (args.blur_kernel, args.blur_kernel), X_nhwc[0].shape)
        print(f"✓ Blur masker initialized with kernel size: {args.blur_kernel}x{args.blur_kernel}")

    else:  # diffusion
        # 加载 DDPM RePaint Inpainting Pipeline
        print("Loading DDPM RePaint Inpainting Pipeline...")
        ddpm_pipe = load_ddpm_repaint_pipeline(
            device=device,
            config=None,  # 使用配置文件而不是手动配置
            model_path="./weights/ema_64_64.pt",
            classifier_path=None,  # 暂时不使用 classifier guidance
            conf_path="./confs/test_cub50_64_cls.yml"  # 使用 64x64 配置文件
        )

        # 创建自定义 Diffusion Masker (使用 DDPM RePaint)
        masker = DiffusionInpainter(
            pipe=ddpm_pipe,
            input_shape=(64, 64, 3),
            # DDPM RePaint 不依赖文本提示词，但保留接口兼容性
            prompt="fill based on surrounding pixels, seamless inpainting",
            negative_prompt="blurry, low quality, noise",
            num_inference_steps=inference_steps,
            seed=42,
            class_label=true_label  # 传递图像的真实类别标签
        )
        print(f"✓ Diffusion masker initialized with DDPM RePaint! Class label: {true_label} ({class_name})")

    # ============================================================
    # 步骤 6: 创建 SHAP 解释器并计算 SHAP 值
    # ============================================================
    print("\n" + "=" * 60)
    print(f"STEP 6: Computing SHAP values with {args.masker.upper()} Masker")
    print("=" * 60)

    topk = 4
    batch_size = 64
    n_evals = args.n_evals

    # 创建解释器
    explainer = shap.Explainer(predict, masker, output_names=class_names)

    # 计算 SHAP 值
    print(f"正在解释图像 [{img_idx}] (数据集索引: {dataset_idx})...")
    print(f"  真实标签: {true_label} ({class_name})")
    print(f"  预测标签: {pred_label} ({pred_class_name})")

    shap_values = explainer(
        X_nhwc[img_idx:img_idx+1],
        max_evals=n_evals,
        batch_size=batch_size,
        outputs=shap.Explanation.argsort.flip[:topk],
    )

    print(f"SHAP 值形状: data={shap_values.data.shape}, values={shap_values.values.shape}")

    # ============================================================
    # 步骤 7: 准备可视化数据
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 7: Visualizing SHAP Results")
    print("=" * 60)

    # 准备可视化数据
    shap_data = torch.tensor(shap_values.data)  # (1, 64, 64, 3)

    # 转换为 (1, 3, 64, 64) 用于逆变换
    shap_data = shap_data.permute(0, 3, 1, 2)  # (1, 64, 64, 3) -> (1, 3, 64, 64)

    # 应用逆变换
    shap_data = inv_transform(shap_data)

    # 转换回 (64, 64, 3) 用于可视化
    shap_data = shap_data.squeeze(0).permute(1, 2, 0).numpy()  # (64, 64, 3)
    shap_data = np.clip(shap_data, 0, 1)

    # 转换 SHAP 值格式
    shap_vals = [val for val in np.moveaxis(shap_values.values[0], -1, 0)]

    # ============================================================
    # 步骤 8: 可视化并保存
    # ============================================================
    print("生成 SHAP 可视化...")

    # 设置保存路径
    save_dir = "./diffusion_shap_results" if args.masker == 'diffusion' else "./blur_shap_results"
    os.makedirs(save_dir, exist_ok=True)

    # 构建文件名
    bird_name = class_names[true_label].replace(' ', '_')
    if args.masker == 'blur':
        save_path = os.path.join(
            save_dir,
            f"cub50_blurshap_{n_evals}_kernel{args.blur_kernel}_idx{dataset_idx}_class{true_label:03d}_{bird_name}.png"
        )
    else:
        save_path = os.path.join(
            save_dir,
            f"cub50_diffshap_{n_evals}_inferstep{inference_steps}_idx{dataset_idx}_class{true_label:03d}_{bird_name}.png"
        )

    # 生成可视化
    shap.image_plot(
        shap_values=shap_vals,
        pixel_values=shap_data,
        labels=shap_values.output_names,
        true_labels=[class_names[true_label]],
        show=False
    )

    # 保存图像
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ SHAP 可视化已保存至: {save_path}")

    # ============================================================
    # 总结
    # ============================================================
    print("\n" + "="*60)
    masker_name = "Diffusion" if args.masker == 'diffusion' else "Blur"
    print(f"🎉 {masker_name} SHAP Explanation Complete!")
    print("="*60)
    print(f"Masker type: {args.masker}")
    if args.masker == 'blur':
        print(f"Blur kernel: {args.blur_kernel}x{args.blur_kernel}")
    else:
        print(f"Inference steps: {inference_steps}")
    print(f"Dataset index: {dataset_idx}")
    print(f"Image file: {os.path.basename(image_paths[img_idx])}")
    print(f"True label: {true_label} ({class_name})")
    print(f"Predicted label: {pred_label} ({pred_class_name})")
    print(f"Confidence: {pred_probs[0, pred_label]:.4f}")
    print(f"N evaluations: {n_evals}")
    print(f"Results saved to: {save_path}")
    print("="*60)

if __name__ == "__main__":
    main()
