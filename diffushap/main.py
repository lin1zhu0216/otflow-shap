import torch
from diffusion_model import load_qwen_inpainting_pipeline
from diffushap import QwenDiffusionMasker, DiffusionSHAPExplainer
import shap
import numpy as np
import matplotlib.pyplot as plt
import os

# 方式 A: 只使用 GPU 1
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# from resnet import load_trained_model
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")
    
    # ============================================================
    # 步骤 1: 加载训练好的 ResNet 模型
    # ============================================================
    print("=" * 60)
    print("STEP 1: Loading Trained ResNet on MNIST")
    print("=" * 60)

    # 加载训练好的模型
    def load_trained_model(weights_path, device):
        model = torchvision.models.resnet18(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, 10)
        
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
        weights_path="/zhome/21/8/202236/Diffushap/weights/resnet_mnist.pth",
        device=device
    )
    
    # ============================================================
    # 步骤 2: 加载测试数据
    # ============================================================
    # ⭐ 修改：使用和 normalshap 一致的 transform
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),  # (1, 32, 32)
        transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.size(0) == 1 else x),  # → (3, 32, 32)
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    # 准备逆变换（用于可视化）
    inv_transform = transforms.Compose([
        transforms.Normalize(
            mean=[-1, -1, -1],  # 逆归一化: (x - 0.5) / 0.5 => x * 0.5 + 0.5
            std=[2, 2, 2]
        ),
    ])
    mnist_test = torchvision.datasets.MNIST(
        root="./data", 
        train=False, 
        transform=transform, 
        download=True
    )
    test_loader = DataLoader(mnist_test, batch_size=128, shuffle=False)
    
    # MNIST 类别名称
    class_names = [str(i) for i in range(10)]
    print("Number of MNIST classes:", len(class_names))
    
    # 获取测试图像
    X = []
    y = []
    for images, labels in test_loader:
        X.append(images)
        y.append(labels)
        if len(X) * 128 >= 50:
            break
    
    X = torch.cat(X)[:50]
    y = torch.cat(y)[:50]
    print(f"数据形状: X={X.shape}, y={y.shape}")
    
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
    
    img_idx = 1  # 选择要解释的图像

    # 将图像转换为 NHWC 格式用于 SHAP
    X_nhwc = X.permute(0, 2, 3, 1).cpu().numpy()  # (50, 32, 32, 3)
    
    true_label = y[img_idx].item()
    print(f"Selected image with true label: {true_label}")
    print(f"X_nhwc 形状: {X_nhwc.shape}")
    print(f"X_nhwc 数据类型: {X_nhwc.dtype}")
    print(f"X_nhwc 值范围: [{X_nhwc.min():.3f}, {X_nhwc.max():.3f}]")
    
    # 测试预测
    out = predict(X_nhwc[img_idx:img_idx+1])
    pred_probs = torch.softmax(out, dim=1).cpu().numpy()
    pred_label = np.argmax(pred_probs)
    print(f"Model prediction: {pred_label} (confidence: {pred_probs[0, pred_label]:.4f})")
    
    # ============================================================
    # 步骤 5: 加载 Qwen Diffusion Inpainting Pipeline
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 5: Loading Qwen Diffusion Inpainting Pipeline")
    print("=" * 60)
    qwen_pipe = load_qwen_inpainting_pipeline(device=device)
    
    # ============================================================
    # 步骤 6: 创建自定义 Diffusion Masker
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 6: Initializing DiffusionSHAP Masker")
    print("=" * 60)
    masker = QwenDiffusionMasker(
        pipe=qwen_pipe,
        input_shape=(32, 32, 3),
        prompt="fill the missing part naturally",
        negative_prompt="blurry, low quality, noise",
        num_inference_steps=20,
        seed=42
    )
    print("Masker initialized!")
    
    # ============================================================
    # 步骤 7: 创建 SHAP 解释器并计算 SHAP 值
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 7: Computing SHAP values with Diffusion Inpainting")
    print("=" * 60)
    
    topk = 3
    batch_size = 50
    n_evals = 1200
    
    # 创建解释器
    explainer = shap.Explainer(predict, masker, output_names=class_names)
    
    # 计算 SHAP 值
    print(f"正在解释第 {img_idx} 张图像 (真实标签: {true_label})...")
    shap_values = explainer(
        X_nhwc[img_idx:img_idx+1],
        max_evals=n_evals,
        batch_size=batch_size,
        outputs=shap.Explanation.argsort.flip[:topk],
    )
    
    print(f"SHAP 值形状: data={shap_values.data.shape}, values={shap_values.values.shape}")
    
    # ============================================================
    # 步骤 8: 准备可视化数据
    # ============================================================
    print("\n" + "=" * 60)
    print("STEP 8: Visualizing SHAP Results")
    print("=" * 60)
    
    # 准备可视化数据
    shap_data = torch.tensor(shap_values.data)  # (1, 32, 32, 3)
    
    # 转换为 (1, 3, 32, 32) 用于逆变换
    shap_data = shap_data.permute(0, 3, 1, 2)  # (1, 32, 32, 3) -> (1, 3, 32, 32)
    
    # 应用逆变换
    shap_data = inv_transform(shap_data)
    
    # 转换回 (32, 32, 3) 用于可视化
    shap_data = shap_data.squeeze(0).permute(1, 2, 0).numpy()  # (32, 32, 3)
    shap_data = np.clip(shap_data, 0, 1)
    
    # 转换 SHAP 值格式
    shap_vals = [val for val in np.moveaxis(shap_values.values[0], -1, 0)]
    
    # ============================================================
    # 步骤 9: 可视化并保存
    # ============================================================
    print("生成 SHAP 可视化...")
    
    # 设置保存路径
    save_dir = "./diffusion_shap_results"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"diffusion_shap_img{img_idx}_3_label{true_label}.png")
    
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
    print("🎉 Diffusion SHAP Explanation Complete!")
    print("="*60)
    print(f"True label: {true_label}")
    print(f"Predicted label: {pred_label}")
    print(f"Confidence: {pred_probs[0, pred_label]:.4f}")
    print(f"Results saved to: {save_path}")
    print("="*60)

if __name__ == "__main__":
    main()