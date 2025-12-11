# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import gc
import logging
import os
from argparse import Namespace
from pathlib import Path
from typing import Iterable

import PIL.Image

import torch
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.solver.ode_solver import ODESolver
from flow_matching.utils import ModelWrapper
from models.discrete_unet import DiscreteUNetModel
from models.ema import EMA
from torch.nn.modules import Module
from torch.nn.parallel import DistributedDataParallel
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision.utils import save_image
from training import distributed_mode
from training.edm_time_discretization import get_time_discretization
from training.train_loop import MASK_TOKEN

logger = logging.getLogger(__name__)

PRINT_FREQUENCY = 50


class CFGScaledModel(ModelWrapper):
    def __init__(self, model: Module):
        super().__init__(model)
        super().__init__(model)
        self.nfe_counter = 0
        self.current_image = None  # Store the reference image for conditioning

    def forward(
        self, x: torch.Tensor, t: torch.Tensor, cfg_scale: float, label: torch.Tensor
    ):
        module = (
            self.model.module
            if isinstance(self.model, DistributedDataParallel)
            else self.model
        )
        is_discrete = isinstance(module, DiscreteUNetModel) or (
            isinstance(module, EMA) and isinstance(module.model, DiscreteUNetModel)
        )
        assert (
            cfg_scale == 0.0 or not is_discrete
        ), f"Cfg scaling does not work for the logit outputs of discrete models. Got cfg weight={cfg_scale} and model {type(self.model)}."
        t = torch.zeros(x.shape[0], device=x.device) + t

        if cfg_scale != 0.0:
            with torch.cuda.amp.autocast(), torch.no_grad():
                # Pass original_image if available
                extra_cond = {"label": label, "original_image": self.current_image} if self.current_image is not None else {"label": label}
                conditional = self.model(x, t, extra=extra_cond)
                # Unconditional pass: Usually we drop the label AND the image condition?
                # For classifier-free guidance, we usually drop the condition we want to guide on.
                # If we want to guide on the image too, we should drop it.
                # But here 'cfg_scale' usually refers to Class-Free Guidance (label).
                # If we drop the image, we get "unconditional" generation (pure noise -> image).
                # If we keep the image, we get "class-guided" but "image-conditioned" generation.
                # Given the user wants to Fix the blank output, let's assuming CFG is for Class.
                # But wait, if model was trained with 'original_image' always present (except class_drop),
                # then 'unconditional' probably implies dropping BOTH or just Label?
                # In train_loop: if rand < drop_prob: conditioning = {} (Drop ALL)
                # So unconditional pass should Drop ALL.
                condition_free = self.model(x, t, extra={})
            result = (1.0 + cfg_scale) * conditional - cfg_scale * condition_free
        else:
            # Model is fully conditional, no cfg weighting needed
            # Model is fully conditional, no cfg weighting needed
            with torch.cuda.amp.autocast(), torch.no_grad():
                extra_cond = {"label": label, "original_image": self.current_image} if self.current_image is not None else {"label": label}
                result = self.model(x, t, extra=extra_cond)

        self.nfe_counter += 1
        if is_discrete:
            return torch.softmax(result.to(dtype=torch.float32), dim=-1)
        else:
            return result.to(dtype=torch.float32)

    def reset_nfe_counter(self) -> None:
        self.nfe_counter = 0

    def get_nfe(self) -> int:
        return self.nfe_counter


def eval_model(
    model: DistributedDataParallel,
    data_loader: Iterable,
    device: torch.device,
    epoch: int,
    fid_samples: int,
    args: Namespace,
):
    gc.collect()
    cfg_scaled_model = CFGScaledModel(model=model)
    cfg_scaled_model.train(False)

    if args.discrete_flow_matching:
        scheduler = PolynomialConvexScheduler(n=3.0)
        path = MixtureDiscreteProbPath(scheduler=scheduler)
        p = torch.zeros(size=[257], dtype=torch.float32, device=device)
        p[256] = 1.0
        solver = MixtureDiscreteEulerSolver(
            model=cfg_scaled_model,
            path=path,
            vocabulary_size=257,
            source_distribution_p=p,
        )
    else:
        solver = ODESolver(velocity_model=cfg_scaled_model)
        ode_opts = args.ode_options

    fid_metric = FrechetInceptionDistance(normalize=True).to(
        device=device, non_blocking=True
    )

    num_synthetic = 0
    snapshots_saved = False
    if args.output_dir:
        (Path(args.output_dir) / "snapshots").mkdir(parents=True, exist_ok=True)

    for data_iter_step, (samples, labels) in enumerate(data_loader):
        samples = samples.to(device, non_blocking=True)
        # Store current samples in the wrapper for access during ODE steps
        cfg_scaled_model.current_image = samples
        labels = labels.to(device, non_blocking=True)
        if args.compute_fid:
            fid_metric.update(samples, real=True)

        if num_synthetic < fid_samples:
            cfg_scaled_model.reset_nfe_counter()
            if args.discrete_flow_matching:
                # Discrete sampling
                x_0 = (
                    torch.zeros(samples.shape, dtype=torch.long, device=device)
                    + MASK_TOKEN
                )
                if args.sym_func:
                    sym = lambda t: 12.0 * torch.pow(t, 2.0) * torch.pow(1.0 - t, 0.25)
                else:
                    sym = args.sym
                if args.sampling_dtype == "float32":
                    dtype = torch.float32
                elif args.sampling_dtype == "float64":
                    dtype = torch.float64

                synthetic_samples = solver.sample(
                    x_init=x_0,
                    step_size=1.0 / args.discrete_fm_steps,
                    verbose=False,
                    div_free=sym,
                    dtype_categorical=dtype,
                    label=labels,
                    cfg_scale=args.cfg_scale,
                )
                # Discrete: no intermediates, direct result
                intermediates = None
                synthetic_samples_final = synthetic_samples.to(torch.float32) / 255.0
            else:
                # Continuous sampling
                # 这里修改成为图像重建：从带噪图像开始
                # x_0 = torch.randn(samples.shape, dtype=torch.float32, device=device)
                # 图像重建：从带噪图开始
                samples_scaled = samples * 2.0 - 1.0  # [0,1] -> [-1,1]
                noise = torch.randn_like(samples_scaled)
                x_0 = samples_scaled + args.noise_level * noise  # 带噪图作为起点
                if args.edm_schedule:
                    time_grid = get_time_discretization(nfes=ode_opts["nfe"])
                else:
                    # 生成包含中间步的 time_grid（用于 return_intermediates）
                    if args.num_trajectory_samples > 0:
                        # 保存轨迹时，生成多个时间点（例如每隔 0.1 保存一次）
                        time_grid = torch.linspace(0.0, 1.0, steps=11, device=device)  # 0.0, 0.1, 0.2, ..., 1.0
                    else:
                        time_grid = torch.tensor([0.0, 1.0], device=device)

                synthetic_samples = solver.sample(
                    time_grid=time_grid,
                    x_init=x_0,
                    method=args.ode_method,
                    return_intermediates=True if args.num_trajectory_samples > 0 else False,
                    atol=ode_opts["atol"] if "atol" in ode_opts else 1e-5,
                    rtol=ode_opts["rtol"] if "atol" in ode_opts else 1e-5,
                    step_size=ode_opts["step_size"]
                    if "step_size" in ode_opts
                    else None,
                    label=labels,
                    cfg_scale=args.cfg_scale,
                )

                # 处理返回的中间轨迹
                # return_intermediates=True 时：shape = (num_timesteps, batch_size, C, H, W)
                # return_intermediates=False 时：shape = (batch_size, C, H, W)
                if args.num_trajectory_samples > 0 and synthetic_samples.ndim == 5:
                    # 返回了中间轨迹 (num_timesteps, batch_size, C, H, W)
                    intermediates = [synthetic_samples[i] for i in range(synthetic_samples.shape[0] - 1)]  # 除最后一个
                    final_samples = synthetic_samples[-1]  # 最后一个时间步
                else:
                    # 没有返回中间轨迹
                    final_samples = synthetic_samples
                    intermediates = None
                
                # Scaling to [0, 1] from [-1, 1]
                synthetic_samples_final = torch.clamp(
                    final_samples * 0.5 + 0.5, min=0.0, max=1.0
                )
            
            logger.info(
                f"{samples.shape[0]} samples generated in {cfg_scaled_model.get_nfe()} evaluations."
            )
            
            # 确保 synthetic_samples_final 始终是 4D tensor (N, C, H, W)
            if synthetic_samples_final.ndim == 3:
                synthetic_samples_final = synthetic_samples_final.unsqueeze(0)
            
            if args.compute_fid:
                if num_synthetic + synthetic_samples_final.shape[0] > fid_samples:
                    synthetic_samples_final = synthetic_samples_final[: fid_samples - num_synthetic]
                fid_metric.update(synthetic_samples_final, real=False)
                num_synthetic += synthetic_samples_final.shape[0]
            
            if not snapshots_saved and args.output_dir:
                if args.num_trajectory_samples > 0 and not args.discrete_flow_matching:
                    # 保存完整去噪轨迹到独立子文件夹（仅continuous模式）
                    num_save = min(args.num_trajectory_samples, synthetic_samples_final.shape[0])
                    for sample_idx in range(num_save):
                        sample_dir = Path(args.output_dir) / "snapshots" / f"sample_{epoch}_{data_iter_step}_{sample_idx}"
                        sample_dir.mkdir(parents=True, exist_ok=True)
                        
                        # 保存原图
                        save_image(
                            samples[sample_idx],
                            fp=sample_dir / "00_original.png"
                        )
                        
                        # 保存带噪图（continuous模式才有x_0）
                        noisy_vis = torch.clamp(x_0[sample_idx] * 0.5 + 0.5, min=0.0, max=1.0)
                        save_image(
                            noisy_vis,
                            fp=sample_dir / "01_noisy_t0.png"
                        )
                        
                        # 保存中间轨迹
                        if intermediates is not None:
                            for step_idx, intermediate in enumerate(intermediates):
                                intermediate_vis = torch.clamp(intermediate[sample_idx] * 0.5 + 0.5, min=0.0, max=1.0)
                                save_image(
                                    intermediate_vis,
                                    fp=sample_dir / f"02_step_{step_idx:04d}.png"
                                )
                        
                        # 保存最终重建图
                        save_image(
                            synthetic_samples_final[sample_idx],
                            fp=sample_dir / "03_final_t1.png"
                        )
                    
                    logger.info(f"Saved {num_save} complete trajectories to {Path(args.output_dir) / 'snapshots'}")
                else:
                    # 只保存对比图
                    if not args.discrete_flow_matching:
                        # Continuous模式：保存三行对比图（原图/带噪/重建）
                        noisy_vis = torch.clamp(x_0[:synthetic_samples_final.shape[0]] * 0.5 + 0.5, min=0.0, max=1.0)
                        comparison = torch.cat([
                            samples[:synthetic_samples_final.shape[0]],  # 原图
                            noisy_vis,  # 带噪图
                            synthetic_samples_final  # 重建图
                        ], dim=0)
                        save_image(
                            comparison,
                            fp=Path(args.output_dir) / "snapshots" / f"{epoch}_{data_iter_step}.png",
                            nrow=synthetic_samples_final.shape[0],
                        )
                    else:
                        # Discrete模式：只保存生成图
                        save_image(
                            synthetic_samples_final,
                            fp=Path(args.output_dir) / "snapshots" / f"{epoch}_{data_iter_step}.png",
                        )
                
                snapshots_saved = True

            if args.save_fid_samples and args.output_dir:
                images_np = (
                    (synthetic_samples_final * 255.0)
                    .clip(0, 255)
                    .to(torch.uint8)
                    .permute(0, 2, 3, 1)
                    .cpu()
                    .numpy()
                )
                for batch_index, image_np in enumerate(images_np):
                    image_dir = Path(args.output_dir) / "fid_samples"
                    os.makedirs(image_dir, exist_ok=True)
                    image_path = (
                        image_dir
                        / f"{distributed_mode.get_rank()}_{data_iter_step}_{batch_index}.png"
                    )
                    PIL.Image.fromarray(image_np, "RGB").save(image_path)

        if not args.compute_fid:
            return {}

        if data_iter_step % PRINT_FREQUENCY == 0:
            # Sync fid metric to ensure that the processes dont deviate much.
            gc.collect()
            running_fid = fid_metric.compute()
            logger.info(
                f"Evaluating [{data_iter_step}/{len(data_loader)}] samples generated [{num_synthetic}/{fid_samples}] running fid {running_fid}"
            )

        if args.test_run:
            break

    return {"fid": float(fid_metric.compute().detach().cpu())}
