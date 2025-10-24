import json
import numpy as np
import torch
from diffusion_model import load_qwen_inpainting_pipeline
from diffushap import QwenDiffusionMasker, DiffusionSHAPExplainer
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
import shap
import matplotlib.pyplot as plt
# 设置设备
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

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

# 准备数据集
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),  # (1, 32, 32)
    transforms.Lambda(lambda x: x.repeat(3, 1, 1) if x.size(0) == 1 else x),  # → (3, 32, 32)
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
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

# 获取一些测试图像
X = []
y = []
for images, labels in test_loader:
    X.append(images)
    y.append(labels)
    if len(X) * 128 >= 50:  # 获取至少50张图片
        break

X = torch.cat(X)[:50]  # 取前50张
y = torch.cat(y)[:50]
print(f"数据形状: X={X.shape}, y={y.shape}")

# 准备逆变换（用于可视化）
inv_transform = transforms.Compose([
    transforms.Normalize(
        mean=[-1, -1, -1],  # 逆归一化: (x - 0.5) / 0.5 => x * 0.5 + 0.5
        std=[2, 2, 2]
    ),
])

# 定义预测函数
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

# 测试预测函数
out = predict(X[1:3].cpu().numpy())
classes = torch.argmax(out, axis=1).cpu().numpy()
print(f"预测类别: {classes}, 真实类别: {y[1:3].numpy()}")

# ========== SHAP 解释 ==========
print("\n开始 SHAP 解释...")

topk = 4  # 解释 top-4 预测类别
batch_size = 50
n_evals = 5000  # MNIST 比较简单,可以用较少的评估次数

# 选择要解释的图像索引
img_idx = 1

# 将图像转换为 NHWC 格式用于 SHAP
X_nhwc = X.permute(0, 2, 3, 1).cpu().numpy()  # (50, 32, 32, 3)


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
masker_inpaint = QwenDiffusionMasker(
    pipe=qwen_pipe,
    input_shape=(32, 32, 3),
    prompt="fill the missing part naturally",
    negative_prompt="blurry, low quality, noise",
    num_inference_steps=20,
    seed=42
)
print("Masker initialized!")



# 创建解释器
explainer = shap.Explainer(predict, masker_inpaint, output_names=class_names)

# 计算 SHAP 值
print(f"正在解释第 {img_idx} 张图像 (真实标签: {y[img_idx].item()})...")
shap_values = explainer(
    X_nhwc[img_idx:img_idx+1],
    max_evals=n_evals,
    batch_size=batch_size,
    outputs=shap.Explanation.argsort.flip[:topk],
)

print(f"SHAP 值形状: data={shap_values.data.shape}, values={shap_values.values.shape}")

# 准备可视化数据
# shap_values.data 已经是 (1, 32, 32, 3) 格式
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
# 可视化
print("生成 SHAP 可视化...")
# 设置保存路径
save_dir = "./shap_results"
import os
os.makedirs(save_dir, exist_ok=True)

save_path = os.path.join(save_dir, f"shap_explanation_img{img_idx}_label{y[img_idx].item()}.png")

shap.image_plot(
    shap_values=shap_vals,
    pixel_values=shap_data,
    labels=shap_values.output_names,
    true_labels=[class_names[y[img_idx].item()]],
)
# 保存图像
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"SHAP 可视化已保存至: {save_path}")
print("完成！")