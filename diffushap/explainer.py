import torch
import shap
import numpy as np
import sys

class DiffusionSHAPExplainer:
    """封装 SHAP 解释流程"""
    
    def __init__(self, model, qwen_masker, device="cuda"):
        """
        Args:
            model: 待解释的分类模型
            qwen_masker: QwenDiffusionMasker 实例
            device: 运行设备
        """
        self.model = model
        self.masker = qwen_masker
        self.device = device
        self.model.eval()
    
    def _model_wrapper(self, x_batch):
        """
        SHAP 需要的模型预测函数
        
        Args:
            x_batch: numpy array (1, 3072) 或 (B, 3072)
        
        Returns:
            numpy array (B, num_classes): 概率分布
        """
        # 转换为 tensor
        if isinstance(x_batch, np.ndarray):
            x_tensor = torch.from_numpy(x_batch).float()
        else:
            x_tensor = torch.tensor(x_batch, dtype=torch.float32)
        
        # 处理不同维度（现在应该主要是 2D）
        if x_tensor.dim() == 1:
            # 1D: (3072,) → (1, 3072)
            x_tensor = x_tensor.unsqueeze(0)
        
        # 现在应该是 2D: (B, 3072)
        if x_tensor.dim() == 2:
            batch_size, features = x_tensor.shape
            
            if features == 3072:
                # 32×32×3
                x_tensor = x_tensor.view(batch_size, 32, 32, 3)
            elif features == 1024:
                # 32×32×1
                x_tensor = x_tensor.view(batch_size, 32, 32, 1)
            else:
                raise ValueError(f"Unexpected feature dimension: {features}")
        
        elif x_tensor.dim() == 3:
            # 3D: (H, W, C)
            x_tensor = x_tensor.unsqueeze(0)
        
        elif x_tensor.dim() == 4:
            # 4D: (B, H, W, C)
            pass
        
        else:
            raise ValueError(f"Unexpected input dimensions: {x_tensor.dim()}")
        
        # 确保数据范围
        if x_tensor.max() > 1.0:
            x_tensor = x_tensor / 255.0
        
        # HWC -> CHW
        x_tensor = x_tensor.permute(0, 3, 1, 2)
        
        # 推理
        xb = x_tensor.to(self.device)
        with torch.no_grad():
            out = self.model(xb)
            probs = torch.softmax(out, dim=1).cpu().numpy()
        
        return probs
    
    def explain(self, image_np, max_evals=1000, batch_size=5):
        """
        生成 SHAP 解释
        
        Args:
            image_np: numpy array (H, W, 3), 归一化到 [0,1]
            max_evals: 最大采样次数
            batch_size: 批量处理大小
        
        Returns:
            shap.Explanation: SHAP 解释结果
        """
        print(f"\n🔍 Starting SHAP explanation with {max_evals} evaluations...")
        print(f"   Each evaluation will call diffusion inpainting once.")
        
        # 重置计数器
        self.masker.call_count = 0
        
        # 确保输入图像格式正确
        if image_np.ndim == 2:
            image_np = np.expand_dims(image_np, axis=-1)
        
        # 🔥 关键：包装 model_wrapper 来处理 1D 输入
        def _wrapped_model(x_batch):
            """
            额外的包装层：1D → 2D 转换
            这样 SHAP 的 len() 检查就能正确工作
            """
            if isinstance(x_batch, np.ndarray) and x_batch.ndim == 1:
                # 1D 扁平数组 → 2D (1, features)
                x_batch = x_batch.reshape(1, -1)
            
            return self._model_wrapper(x_batch)
        
        # 创建 SHAP 解释器
        explainer = shap.Explainer(_wrapped_model, self.masker)
        
        # 🔥 关键：直接传入图像，不添加 batch 维度
        shap_values = explainer(
            image_np,
            max_evals=max_evals,
            batch_size=batch_size
        )
        
        print(f"\n✅ Explanation complete! Total diffusion calls: {self.masker.call_count}")
        
        return shap_values