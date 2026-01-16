# coding=utf-8
"""Fine-tuning Rectified Flow on CUB-200 (32x32) with DDPM++."""

from configs.default_cifar10_configs import get_default_configs

def get_config():
  config = get_default_configs()
  # training
  training = config.training
  training.sde = 'rectified_flow'
  training.continuous = False
  training.reduce_mean = True
  training.batch_size = 64 # Reduced batch size for fine-tuning if needed
  training.n_iters = 150000
  training.snapshot_freq = 5000  # 或者更小，比如 1000
  training.eval_freq = 500      # 评估频率也调高一点
  training.seed = 42            # Default seed


  # sampling
  sampling = config.sampling
  sampling.method = 'rectified_flow'
  sampling.init_type = 'gaussian' 
  sampling.init_noise_scale = 1.0
  sampling.use_ode_sampler = 'rk45'
  sampling.ode_tol = 1e-5

  # data
  data = config.data
  data.dataset = 'CUB200-Pytorch'
  data.image_size = 32
  data.centered = True

  # model
  model = config.model
  model.name = 'ncsnpp'
  model.scale_by_sigma = False
  model.ema_rate = 0.0
  model.dropout = 0.15
  model.normalization = 'GroupNorm'
  model.nonlinearity = 'swish'
  model.nf = 128
  model.ch_mult = (1, 2, 2, 2)
  model.num_res_blocks = 4
  model.attn_resolutions = (16,)
  model.resamp_with_conv = True
  model.conditional = True
  model.fir = False
  model.fir_kernel = [1, 3, 3, 1]
  model.skip_rescale = True
  model.resblock_type = 'biggan'
  model.progressive = 'none'
  model.progressive_input = 'none'
  model.progressive_combine = 'sum'
  model.attention_type = 'ddpm'
  model.init_scale = 0.
  model.embedding_type = 'positional'
  model.fourier_scale = 16
  model.conv_size = 3

  # Evaluation settings
  config.eval.enable_sampling = True
  config.eval.num_samples = 100
  config.eval.batch_size = 100
  config.eval.enable_figures_only = True # Generate images, skip FID

  return config
