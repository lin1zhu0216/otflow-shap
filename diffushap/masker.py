import torch
import numpy as np
from PIL import Image
import shap

class DiffusionInpainter(shap.maskers.Image):
    """
    使用 Diffusion Inpainting 模型作为 SHAP masker
    支持多种 diffusion pipeline (Stable Diffusion, DDPM RePaint 等)
    每次调用都会使用 diffusion 模型填补被遮挡区域

    输入/输出都是图像形状 (H, W, C)，与标准 shap.maskers.Image 保持一致
    """

    def __init__(self, pipe, input_shape, prompt="", negative_prompt="",
                 num_inference_steps=20, seed=42, use_cache=False, class_label=0):
        """
        Args:
            pipe: Diffusion Inpainting Pipeline (支持 Stable Diffusion, DDPM 等)
            input_shape: 图像形状，例如 (128, 128, 3)
            prompt: 引导词（如 "fill the missing region naturally"）
                    注意：DDPM 等模型可能不使用文本提示词
            negative_prompt: 负向引导词
            num_inference_steps: 推理步数（越高越慢但质量更好）
            seed: 随机种子
            use_cache: 是否缓存相同 mask 的结果（可提升性能）
            class_label: 类别标签（用于 class-conditional DDPM）
        """
        self.pipe = pipe
        self.input_shape = input_shape
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.steps = num_inference_steps
        self.seed = seed
        self.call_count = 0
        self.use_cache = use_cache
        self.cache = {} if use_cache else None
        self.class_label = class_label

        # 初始化父类
        super().__init__("inpaint_telea", input_shape)

    def __call__(self, mask, x):
        """
        每次 SHAP 采样都会调用此方法
        
        Args:
            mask: numpy array，布尔型或 0/1
                - 可能的形状: (H*W*C,), (H*W,), (H, W, C), (H, W)
                - 1/True = 保留像素, 0/False = 遮蔽像素
            x: numpy array 图像数据
                - 形状: (H, W, C) 或扁平化的 (H*W*C,)
                - 值范围: [-1, 1], [0, 1], 或 [0, 255]
        
        Returns:
            tuple: (numpy array with shape (1, H, W, C),)
        """
        self.call_count += 1
        if self.call_count % 100 == 0:
            print(f"  [Masker] Diffusion called {self.call_count} times")
        
        H, W, C = self.input_shape
        
        # 步骤 1: 确保 x 是图像格式 (H, W, C)
        if x.ndim == 1:
            x_image = x.reshape(self.input_shape)
        else:
            x_image = x.copy()  # 避免修改原始数据
        
        # 步骤 2: 处理 mask - 转换为 (H, W) 格式
        if mask is None:
            # 如果没有提供 mask，默认全部遮蔽
            mask_2d = np.zeros((H, W), dtype=bool)
        elif mask.ndim == 1:
            if mask.size == H * W * C:
                # (H*W*C,) -> (H, W, C) -> (H, W)
                mask_3d = mask.reshape(self.input_shape)
                mask_2d = mask_3d[:, :, 0]
            elif mask.size == H * W:
                # (H*W,) -> (H, W)
                mask_2d = mask.reshape(H, W)
            else:
                raise ValueError(f"Unexpected mask size: {mask.size}, expected {H*W} or {H*W*C}")
        elif mask.ndim == 2:
            # (H, W) - 已经是正确格式
            mask_2d = mask
        elif mask.ndim == 3:
            # (H, W, C) -> (H, W)
            mask_2d = mask[:, :, 0]
        else:
            raise ValueError(f"Unexpected mask dimensions: {mask.ndim}")
        
        # 步骤 3: 检查缓存
        if self.use_cache:
            mask_key = hash(mask_2d.tobytes())
            if mask_key in self.cache:
                return self.cache[mask_key]
        
        # 步骤 4: 转换为 Diffusion 所需格式
        # SHAP mask: 1=保留, 0=遮蔽
        # Diffusion mask: 255=需要修复的区域（白色）
        # 因此需要反转: (1 - mask_2d)
        inpaint_mask = ((1 - mask_2d) * 255).astype(np.uint8)
        mask_img = Image.fromarray(inpaint_mask).convert("L")
        
        # 步骤 5: 图像归一化处理 - 转换为 [0, 255]
        if x_image.min() < 0:
            # [-1, 1] → [0, 255]
            img_data = ((x_image + 1) / 2 * 255).clip(0, 255).astype(np.uint8)
            input_range = "[-1, 1]"
        elif x_image.max() <= 1.0:
            # [0, 1] → [0, 255]
            img_data = (x_image * 255).clip(0, 255).astype(np.uint8)
            input_range = "[0, 1]"
        else:
            # 已经是 [0, 255]
            img_data = x_image.clip(0, 255).astype(np.uint8)
            input_range = "[0, 255]"
        
        img = Image.fromarray(img_data).convert("RGB")
        
        # 步骤 6: 调用 Diffusion Inpainting Pipeline
        # 根据不同的 pipeline 类型，调用方式可能略有不同
        with torch.no_grad():  # 节省显存
            # 尝试调用 pipeline (兼容不同类型的 diffusion model)
            try:
                # Stable Diffusion Inpainting 格式
                result = self.pipe(
                    prompt=self.prompt if self.prompt else "natural inpainting",
                    negative_prompt=self.negative_prompt,
                    image=img,
                    mask_image=mask_img,
                    height=H,
                    width=W,
                    num_inference_steps=self.steps,
                    guidance_scale=7.5,
                    generator=torch.Generator(device=self.pipe.device).manual_seed(self.seed),
                ).images[0]
            except (TypeError, AttributeError):
                # DDPM 或其他格式 - 使用 class_label
                result = self.pipe(
                    image=img,
                    mask=mask_img,
                    class_label=self.class_label,
                    num_inference_steps=self.steps,
                )['images'][0]
        
        # 步骤 7: 转回原始归一化范围
        result_np = np.array(result)  # (H, W, 3), uint8 [0, 255]
        
        if input_range == "[-1, 1]":
            # [0, 255] → [-1, 1]
            result_np = (result_np / 255.0) * 2 - 1
        elif input_range == "[0, 1]":
            # [0, 255] → [0, 1]
            result_np = result_np / 255.0
        # else: 保持 [0, 255]
        
        # 步骤 8: 返回正确格式 (1, H, W, C) 的元组
        output = (result_np.reshape(1, H, W, C),)
        
        # 缓存结果
        if self.use_cache:
            self.cache[mask_key] = output
        
        return output
    
    def clear_cache(self):
        """清空缓存"""
        if self.cache is not None:
            self.cache.clear()
            print(f"Cache cleared. Total calls: {self.call_count}")
    
    def get_stats(self):
        """获取统计信息"""
        stats = {
            "total_calls": self.call_count,
            "cache_size": len(self.cache) if self.cache else 0,
            "cache_enabled": self.use_cache
        }
        return stats


# ============ 使用示例 ============

if __name__ == "__main__":
    from diffusers import StableDiffusionInpaintPipeline

    # 1. 加载 Diffusion Inpainting 模型 (可以是 Stable Diffusion 或 DDPM)
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        torch_dtype=torch.float16
    ).to("cuda")

    # 2. 创建 inpainter
    masker = DiffusionInpainter(
        pipe=pipe,
        input_shape=(224, 224, 3),  # 图像尺寸
        prompt="high quality, natural inpainting",
        negative_prompt="blurry, distorted",
        num_inference_steps=20,  # 推理步数（可根据速度需求调整）
        seed=42,
        use_cache=True  # 启用缓存以提升性能
    )
    
    # 3. 测试使用
    # 创建测试图像和 mask
    test_image = np.random.rand(224, 224, 3).astype(np.float32)  # [0, 1] 范围
    test_mask = np.ones((224, 224), dtype=bool)
    test_mask[50:150, 50:150] = False  # 中心区域需要修复
    
    # 调用 masker
    result = masker(test_mask, test_image)
    print(f"Result shape: {result[0].shape}")  # 应该是 (1, 224, 224, 3)
    
    # 4. 在 SHAP 中使用
    # explainer = shap.Explainer(model, masker)
    # shap_values = explainer(images)
    
    # 5. 查看统计信息
    print(masker.get_stats())