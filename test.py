import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import shap
import numpy as np
from PIL import Image
from diffusers import QwenImageControlNetModel, QwenImageControlNetInpaintPipeline
from diffusers.utils import load_image

# ============================================================
# 1. ResNet 模型部分（MNIST 上微调）
# ============================================================

class MNISTResNet(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.backbone = base_model
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, 10)

    def forward(self, x):
        return self.backbone(x)

def train_resnet_on_mnist(device="cuda"):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    mnist_train = torchvision.datasets.MNIST(root="./data", train=True, transform=transform, download=True)
    mnist_test = torchvision.datasets.MNIST(root="./data", train=False, transform=transform, download=True)
    train_loader = DataLoader(mnist_train, batch_size=128, shuffle=True)
    test_loader = DataLoader(mnist_test, batch_size=128, shuffle=False)

    base = torchvision.models.resnet18(pretrained=True)
    model = MNISTResNet(base).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(2):  # demo，只训练2轮
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch} finished.")
    return model, test_loader


# ============================================================
# 2. 使用 Qwen 控制网络 inpainting 作为 SHAP masker
# ============================================================

class QwenDiffusionMasker(shap.maskers.Image):
    def __init__(self, pipe, prompt="", negative_prompt=" ", controlnet_conditioning_scale=0.7):
        """
        pipe: QwenImageControlNetInpaintPipeline
        prompt: 可选 prompt（例如 "fill the missing region naturally"）
        """
        self.pipe = pipe
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.scale = controlnet_conditioning_scale
        super().__init__("inpaint_telea", (32, 32, 3))  # 占位初始化

    def __call__(self, mask, x):
        """
        mask: numpy array (H, W) 0/1
        x: numpy array (H, W, 3)
        """
        H, W, _ = x.shape
        mask_img = Image.fromarray((1 - mask) * 255).convert("L")   # 1=保留,0=mask
        img = Image.fromarray((x * 255).astype(np.uint8))

        result = self.pipe(
            prompt=self.prompt,
            negative_prompt=self.negative_prompt,
            control_image=img,
            control_mask=mask_img,
            controlnet_conditioning_scale=self.scale,
            width=W,
            height=H,
            num_inference_steps=20,
            true_cfg_scale=4.0,
            generator=torch.Generator(device="cuda").manual_seed(42),
        ).images[0]

        return np.array(result) / 255.0


# ============================================================
# 3. 整合 SHAP 流程
# ============================================================

def explain_with_diffusion_shap(model, qwen_pipe, data_loader, device="cuda"):
    batch = next(iter(data_loader))
    imgs, labels = batch
    img = imgs[0].to(device)
    img_np = img.cpu().numpy().transpose(1,2,0)  # HWC

    # 定义自定义 masker
    masker = QwenDiffusionMasker(qwen_pipe, prompt="fill the missing part naturally")

    def f_wrap(x_batch):
        xb = torch.tensor(x_batch).permute(0,3,1,2).to(device).float()
        out = model(xb)
        probs = torch.softmax(out, dim=1).cpu().detach().numpy()
        return probs

    explainer = shap.Explainer(f_wrap, masker)
    shap_exp = explainer(img_np[None, ...], max_evals=200, batch_size=5)
    return shap_exp


# ============================================================
# 4. 主流程
# ============================================================

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # (1) 训练 MNIST ResNet 模型
    model, test_loader = train_resnet_on_mnist(device)

    # (2) 加载 Qwen + ControlNet inpainting pipeline
    base_model = "Qwen/Qwen-Image"
    controlnet_model = "InstantX/Qwen-Image-ControlNet-Inpainting"
    controlnet = QwenImageControlNetModel.from_pretrained(controlnet_model, torch_dtype=torch.bfloat16)
    pipe = QwenImageControlNetInpaintPipeline.from_pretrained(
        base_model, controlnet=controlnet, torch_dtype=torch.bfloat16
    ).to(device)

    # (3) 解释模型
    shap_exp = explain_with_diffusion_shap(model, pipe, test_loader, device)

    # (4) 可视化
    shap.image_plot(shap_exp)

if __name__ == "__main__":
    main()
