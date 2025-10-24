import torch
import os
from diffusers import StableDiffusionInpaintPipeline

def load_qwen_inpainting_pipeline(device="cuda", torch_dtype=torch.float16):
    """
    加载 Stable Diffusion 2 Inpainting Pipeline
    
    模型：stabilityai/stable-diffusion-2-inpainting
    显存需求：4-6GB（比 Qwen 的 40GB 小 8 倍！）
    速度：快（推理时间约 1-2 秒/图）
    质量：优秀，专门为 inpainting 训练
    
    Returns:
        StableDiffusionInpaintPipeline: 配置好的 pipeline
    """
    # ============================================================
    # 1. 配置缓存路径
    # ============================================================
    cache_dir = "/work3/s232291/.cache/huggingface"
    os.makedirs(cache_dir, exist_ok=True)
    
    os.environ['HF_HOME'] = cache_dir
    os.environ['TRANSFORMERS_CACHE'] = cache_dir
    os.environ['HF_HUB_CACHE'] = cache_dir
    
    # ============================================================
    # 2. 选择模型
    # ============================================================
    # 推荐：SD 2 Inpainting（质量最好）
    model_id = "stabilityai/stable-diffusion-2-inpainting"
    
    # 备选方案（如果上面的下载慢）：
    # model_id = "runwayml/stable-diffusion-inpainting"  # SD 1.5 版本
    
    print("=" * 60)
    print(f"Loading Stable Diffusion 2 Inpainting")
    print(f"Model: {model_id}")
    print(f"Expected GPU memory: 4-6GB (vs 40GB for Qwen)")
    print("=" * 60)
    
    # ============================================================
    # 3. 加载 Pipeline
    # ============================================================
    print(f"\nLoading model from {model_id}...")
    print("(First time will download ~5GB, please wait...)")
    
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        cache_dir=cache_dir,
        safety_checker=None,  # 禁用安全检查器（节省显存）
        requires_safety_checker=False
    ).to(device)
    
    print("✅ Model loaded successfully!")
    
    # ============================================================
    # 4. 应用显存优化
    # ============================================================
    print("\n⚙️  Applying memory optimizations...")
    
    try:
        pipe.enable_attention_slicing()
        print("  ✅ Attention slicing enabled")
    except:
        pass
    
    try:
        pipe.enable_vae_slicing()
        print("  ✅ VAE slicing enabled")
    except:
        pass
    
    # 可选：如果显存仍然不够，取消注释下面这行
    # pipe.enable_sequential_cpu_offload()
    
    # ============================================================
    # 5. 显示显存使用情况
    # ============================================================
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        reserved = torch.cuda.memory_reserved(0) / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"\n📊 GPU Memory Status:")
        print(f"  Total: {total:.2f} GB")
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved: {reserved:.2f} GB")
        print(f"  Available: {total - reserved:.2f} GB")
    
    print("\n" + "=" * 60)
    print("🎉 Pipeline ready for inpainting!")
    print("=" * 60)
    
    return pipe