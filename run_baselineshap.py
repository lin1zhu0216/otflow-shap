#!/usr/bin/env python
"""
运行 DiffuSHAP 的便捷脚本

使用方法示例:

1. 使用 Diffusion Masker (标准 DiffuSHAP):
   python run_diffushap.py --img-path "./test_images/bird.jpg" --masker diffusion

2. 使用 Blur Masker (标准 SHAP):
   python run_diffushap.py --img-path "./test_images/bird.jpg" --masker blur

3. 使用自定义 Reference 图像 (固定背景 SHAP):
   python run_diffushap.py --img-path "./test_images/bird.jpg" --ref-path "./test_images/black_background.jpg"
"""

import torch
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import shap
import random
import argparse
from PIL import Image
from scipy.ndimage import gaussian_filter

# 确保在项目根目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 导入模块 (根据你的环境可能需要调整)
from diffusion_model import load_ddpm_repaint_pipeline
from diffushap import DiffusionInpainter, DiffusionSHAPExplainer
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder

# GPU 设备选择
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

def parse_args():
    parser = argparse.ArgumentParser(description='运行 DiffuSHAP 或 Fixed-Reference SHAP')
    
    # === 核心路径输入 ===
    parser.add_argument('--img-path', type=str, default="/work3/s232291/Diffushap/data/CUB50_test/gt/origin.png", help='[必选] 被解释图像的路径 (Target Image)')
    parser.add_argument('--ref-path', type=str, nargs='*',
                       default=[
                           "/work3/s232291/Diffushap/data/CUB50_test/ref/5noise.jpg",
                           "/work3/s232291/Diffushap/data/CUB50_test/ref/10noise.jpg",
                           "/work3/s232291/Diffushap/data/CUB50_test/ref/20noise.jpg",
                           "/work3/s232291/Diffushap/data/CUB50_test/ref/50noise.jpg",
                           "/work3/s232291/Diffushap/data/CUB50_test/ref/80noise.jpg"
                       ],
                       help='[可选] 参考图像的路径列表 (Reference/Baseline Image)。可以指定多个路径，每个都会单独运行。')

    # === 其他选项 ===
    parser.add_argument('--masker', type=str, choices=['diffusion', 'blur'], default='blur', help='当未指定 ref-path 时，使用的填充策略')
    parser.add_argument('--label-idx', type=int, default=None, help='被解释图像的真实类别索引 (用于显示)')
    parser.add_argument('--blur-kernel', type=int, default=64, help='Blur 模式下的核大小')
    parser.add_argument('--test-idx', type=int, default=42, help='如果未指定 img-path，则使用数据集中的此索引')
    parser.add_argument('--n-evals', type=int, default=5000, help='SHAP 评估次数')
    parser.add_argument('--inference-steps', type=int, default=1000, help='Diffusion 推理步数')
    parser.add_argument('--viz-type', type=str, choices=['standard', 'heatmap'], default='standard',
                       help='可视化类型: standard=SHAP标准可视化, heatmap=正值热力图')
    parser.add_argument('--heatmap-sigma', type=float, default=4.0,
                       help='热力图高斯模糊的sigma值，越大越平滑（默认4.0，适用于64x64图像）')

    return parser.parse_args()

def load_and_preprocess_image(path, transform):
    """辅助函数：加载并预处理单张图片"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到文件: {path}")
    img = Image.open(path).convert('RGB')
    return transform(img).unsqueeze(0) # (1, 3, H, W)

def run_shap_for_single_ref(args, ref_path_or_none, device, transform, inv_transform, class_names, class_names_with_idx):
    """为单个参考图像运行 SHAP 分析"""

    # ============================================================
    # 步骤 1: 加载被解释图像 (Target Image)
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 1: Loading Target Image")
    print("=" * 60)

    if args.img_path:
        # 使用用户输入的路径
        print(f"Loading target image from: {args.img_path}")
        X = load_and_preprocess_image(args.img_path, transform)
        image_name = os.path.basename(args.img_path)

        if args.label_idx is not None:
            true_label = args.label_idx
        else:
            print("Warning: No label-idx provided, defaulting to 0.")
            true_label = 0
    else:
        # 回退到使用数据集索引
        print(f"No --img-path provided, using dataset index: {args.test_idx}")
        try:
            cub50_dataset = ImageFolder(root="./data/CUB50_crop/train", transform=transform)
            img, label = cub50_dataset[args.test_idx]
            X = img.unsqueeze(0)
            image_name = f"dataset_idx_{args.test_idx}"
            true_label = label
        except:
            raise ValueError("Cannot load image from dataset. Please specify --img-path")

    # 转换为 NHWC (用于 SHAP)
    X_nhwc = X.permute(0, 2, 3, 1).cpu().numpy() # (1, 64, 64, 3)
    print(f"Target Image Shape: {X_nhwc.shape}")

    # ============================================================
    # 步骤 2: 加载模型
    # ============================================================
    print("\nLoading ResNet Model...")
    model = torchvision.models.resnet18(pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, 50) # 假设是50类

    # 加载权重
    state_dict = torch.load("./weights/resnet_cub50.pth", map_location=device)
    new_state_dict = {k.replace('backbone.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()

    def predict(img_numpy):
        """SHAP 需要的预测函数: 输入 numpy, 输出 tensor logits"""
        img_tensor = torch.tensor(img_numpy).float()
        # 自动处理维度顺序
        if img_tensor.dim() == 4 and img_tensor.shape[-1] == 3: # NHWC -> NCHW
            img_tensor = img_tensor.permute(0, 3, 1, 2)
        img_tensor = img_tensor.to(device)
        with torch.no_grad():
            return model(img_tensor)

    # 打印预测结果
    logits = predict(X_nhwc)
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    pred_label = np.argmax(probs)
    print(f"Prediction: {pred_label} ({class_names_with_idx[pred_label] if pred_label < len(class_names) else 'Unknown'})")
    print(f"Confidence: {probs[0, pred_label]:.4f}")

    # ============================================================
    # 步骤 3: 初始化 Masker (核心修改逻辑)
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 3: Initializing Masker")
    print("=" * 60)

    masker = None

    # --- 情况 A: 用户指定了 Reference Image ---
    if ref_path_or_none:
        print(f"Type: [Fixed Reference Image]")
        print(f"Loading reference image from: {ref_path_or_none}")

        # 加载并预处理参考图 (必须与原图大小一致)
        ref_tensor = load_and_preprocess_image(ref_path_or_none, transform)
        ref_nhwc = ref_tensor.permute(0, 2, 3, 1).cpu().numpy() # (1, 64, 64, 3)

        # 检查维度
        if ref_nhwc.shape != X_nhwc.shape:
            print(f"Warning: Reference shape {ref_nhwc.shape} != Target shape {X_nhwc.shape}. It will be broadcasted.")

        # 使用 SHAP 的 Image Masker，并将 mask_value 设为这张图片
        masker = shap.maskers.Image(ref_nhwc[0], X_nhwc[0].shape)
        print("✓ Initialized SHAP Image Masker with Custom Reference.")

    # --- 情况 B: 使用 Blur ---
    elif args.masker == 'blur':
        print(f"Type: [Blur]")
        masker = shap.maskers.Image(f"blur({args.blur_kernel},{args.blur_kernel})", X_nhwc[0].shape)
        print(f"✓ Initialized Blur Masker (kernel={args.blur_kernel}).")

    # --- 情况 C: 使用 Diffusion (默认) ---
    else:
        print(f"Type: [Diffusion Inpainting]")
        print("Loading DDPM Pipeline...")
        ddpm_pipe = load_ddpm_repaint_pipeline(
            device=device,
            config=None,
            model_path="./weights/ema_64_64.pt",
            conf_path="./confs/test_cub50_64_cls.yml"
        )

        masker = DiffusionInpainter(
            pipe=ddpm_pipe,
            input_shape=(64, 64, 3),
            prompt="fill",
            negative_prompt="noise",
            num_inference_steps=args.inference_steps,
            seed=42,
            class_label=true_label
        )
        print(f"✓ Initialized Diffusion Masker.")

    # ============================================================
    # 步骤 4: 计算 SHAP
    # ============================================================
    print("\nComputing SHAP values...")
    explainer = shap.Explainer(predict, masker, output_names=class_names)

    shap_values = explainer(
        X_nhwc,
        max_evals=args.n_evals,
        batch_size=64,
        outputs=shap.Explanation.argsort.flip[:1]  # 只计算 top-1 类
    )

    # ============================================================
    # 步骤 5: 可视化
    # ============================================================
    print("Visualizing...")

    # 准备背景数据用于显示
    # 反归一化
    shap_img = torch.tensor(shap_values.data).permute(0, 3, 1, 2)
    shap_img = inv_transform(shap_img)
    shap_img = shap_img.squeeze(0).permute(1, 2, 0).numpy()
    shap_img = np.clip(shap_img, 0, 1)

    shap_vals_list = [val for val in np.moveaxis(shap_values.values[0], -1, 0)]

    # 文件名处理
    save_dir = "./results/baselineshap_results"
    os.makedirs(save_dir, exist_ok=True)

    # 根据参考图像路径生成唯一的文件名
    if ref_path_or_none:
        ref_basename = os.path.splitext(os.path.basename(ref_path_or_none))[0]
        mode_str = f"ref_{ref_basename}"
    else:
        mode_str = args.masker

    clean_name = os.path.splitext(image_name)[0]

    # 根据可视化类型选择不同的渲染方式
    if args.viz_type == 'standard':
        # ========== 标准 SHAP 可视化 ==========
        save_path = os.path.join(save_dir, f"{mode_str}_{clean_name}_class{true_label}_standard.png")

        shap.image_plot(
            shap_values=shap_vals_list,
            pixel_values=shap_img,
            labels=shap_values.output_names,
            true_labels=[class_names[true_label] if true_label < len(class_names) else "Target"],
            show=False
        )

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved standard SHAP plot to: {save_path}")

    else:  # heatmap
        # ========== 热力图可视化 (只显示正值) ==========
        save_path = os.path.join(save_dir, f"{mode_str}_{clean_name}_class{true_label}_heatmap.png")

        # 只获取 top-1 类别的 SHAP 值
        num_outputs = min(1, len(shap_vals_list))

        # 创建一行显示的布局
        fig, axes = plt.subplots(1, num_outputs, figsize=(5 * num_outputs, 5))
        if num_outputs == 1:
            axes = [axes]

        for i in range(num_outputs):
            # 获取 SHAP 值
            shap_vals = shap_vals_list[i]  # (H, W, 3)

            # 对 RGB 三通道取平均，得到单通道重要性
            shap_vals_mean = np.mean(shap_vals, axis=-1)  # (H, W)

            # 只保留正值
            shap_vals_positive = np.maximum(shap_vals_mean, 0)

            # 应用高斯模糊使热力图更平滑连续
            shap_vals_smooth = gaussian_filter(shap_vals_positive, sigma=args.heatmap_sigma)

            # 显示原图
            axes[i].imshow(shap_img)

            # 叠加平滑的热力图
            if np.max(shap_vals_smooth) > 0:
                heatmap = axes[i].imshow(
                    shap_vals_smooth,
                    cmap='jet',  # 使用 jet 色彩映射 (蓝->绿->黄->红)
                    alpha=0.5,   # 透明度
                    vmin=0,
                    vmax=np.max(shap_vals_smooth),
                    interpolation='bilinear'  # 双线性插值使边缘更平滑
                )

            axes[i].axis('off')

            # 标题：显示类别名称
            label_name = shap_values.output_names[i] if i < len(shap_values.output_names) else f"Class {i}"
            axes[i].set_title(f"Prediction: {label_name}", fontsize=12, pad=10)

        # 添加总标题
        fig.suptitle(f"Attribution map\nTrue: {class_names[true_label] if true_label < len(class_names) else 'Unknown'}",
                     fontsize=14, y=0.98)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved heatmap visualization to: {save_path}")


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ============================================================
    # 步骤 0: 数据预处理定义
    # ============================================================
    # CUB50 标准化参数
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    inv_transform = transforms.Compose([
        transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        ),
    ])

    # 加载数据集元数据（为了获取类别名称）
    try:
        cub50_dataset = ImageFolder(root="./data/CUB50_crop/train", transform=transform)
        class_names = [name.split('.', 1)[1].replace('_', ' ') if '.' in name else name.replace('_', ' ')
                       for name in cub50_dataset.classes]
        class_names_with_idx = [f"{i:03d}.{name}" for i, name in enumerate(class_names)]
    except:
        print("Warning: Could not load dataset metadata. Using dummy class names.")
        class_names = [f"Class {i}" for i in range(50)]
        class_names_with_idx = class_names

    # ============================================================
    # 处理多个参考图像的情况
    # ============================================================
    ref_paths = args.ref_path if isinstance(args.ref_path, list) else [args.ref_path] if args.ref_path else [None]

    print("\n" + "=" * 60)
    print(f"Running SHAP analysis for {len(ref_paths)} reference image(s)")
    print("=" * 60)

    for idx, ref_path in enumerate(ref_paths):
        print(f"\n{'#' * 60}")
        print(f"# Processing Reference Image {idx + 1}/{len(ref_paths)}")
        if ref_path:
            print(f"# Reference: {os.path.basename(ref_path)}")
        else:
            print(f"# Using Masker: {args.masker}")
        print(f"{'#' * 60}\n")

        run_shap_for_single_ref(
            args=args,
            ref_path_or_none=ref_path,
            device=device,
            transform=transform,
            inv_transform=inv_transform,
            class_names=class_names,
            class_names_with_idx=class_names_with_idx
        )

    print("\n" + "=" * 60)
    print("All SHAP analyses completed!")
    print("=" * 60)

if __name__ == "__main__":
    main()