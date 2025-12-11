from .masker import DiffusionInpainter
from .explainer import DiffusionSHAPExplainer

# 保持向后兼容
QwenDiffusionMasker = DiffusionInpainter

__all__ = ['DiffusionInpainter', 'DiffusionSHAPExplainer', 'QwenDiffusionMasker']