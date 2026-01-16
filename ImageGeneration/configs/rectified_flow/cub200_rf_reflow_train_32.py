# coding=utf-8
"""Train 2-RF (Reflow) on CUB-200 (32x32) using generated pairs"""
import ml_collections

from configs.default_cifar10_configs import get_default_configs


def get_config():
  config = get_default_configs()
  # training
  training = config.training
  training.sde = 'rectified_flow'
  training.continuous = False
  training.snapshot_freq = 5000 
  training.reduce_mean = True
  training.batch_size = 64 # Match generation batch size
  training.n_iters = 150000 # 2-RF usually converges faster, but giving it room
  training.seed = 42       # Default seed

  # sampling
  sampling = config.sampling
  sampling.method = 'rectified_flow'
  sampling.init_type = 'gaussian' 
  sampling.init_noise_scale = 1.0
  sampling.use_ode_sampler = 'rk45'
  sampling.ode_tol = 1e-5

  # reflow
  config.reflow = reflow = ml_collections.ConfigDict()
  reflow.reflow_type = 'train_reflow' 
  reflow.reflow_t_schedule = 'uniform' 
  reflow.reflow_loss = 'l2'
  
  # CRITICAL: This ensures we inherit the 1-RF weights as initialization
  reflow.last_flow_ckpt = 'logs/cub200_32_finetune/checkpoints/checkpoint_60.pth' 
  
  # Path to the data generated in Step 1
  reflow.data_root = 'assets/reflow_data/cub200_32_gen_data' 

  # data
  data = config.data
  data.dataset = 'CUB200-Pytorch'
  data.image_size = 32
  data.centered = True

  # model specification (Must match 1-RF)
  model = config.model
  model.name = 'ncsnpp'
  model.scale_by_sigma = False
  model.ema_rate = 0.999 # Can reinstate EMA for 2-RF training if desired, or keep 0.0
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
  
  # Evaluation
  config.eval.enable_sampling = True
  config.eval.num_samples = 100
  config.eval.batch_size = 100
  config.eval.enable_figures_only = True

  return config
