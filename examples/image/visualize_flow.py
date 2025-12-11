# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torchvision.datasets as datasets
from torchvision.utils import save_image

from models.model_configs import instantiate_model
from train_arg_parser import get_args_parser
from training import distributed_mode
from training.data_transform import get_train_transform
from training.grad_scaler import NativeScalerWithGradNormCount as NativeScaler
from training.load_and_save import load_model

logger = logging.getLogger(__name__)


def torch_pca(data, n_components=2):
    """
    Simple PCA implementation using PyTorch.
    data: (N, D) tensor
    """
    # Center data
    mean = torch.mean(data, dim=0)
    centered_data = data - mean
    
    # SVD
    U, S, V = torch.linalg.svd(centered_data, full_matrices=False)
    
    # Project
    # Principal components are columns of V.T (rows of V)
    # We want to project onto first n_components
    # Projection = centered_data @ V.T[:, :n_components]
    # But torch.linalg.svd returns V such that X = U S Vh (V hermitian/transpose)
    # So V in torch is V^T in math notation usually?
    # torch.linalg.svd returns U, S, Vh
    # X = U @ diag(S) @ Vh
    # Principal components are rows of Vh
    Vh = V
    components = Vh[:n_components]
    projected = torch.matmul(centered_data, components.T)
    return projected.cpu().numpy()



def get_args():
    parser = argparse.ArgumentParser("Flow Matching Visualization", parents=[get_args_parser()])
    parser.add_argument("--vis_steps", default=10, type=int, help="Number of time steps to visualize")
    parser.add_argument("--num_vis_samples", default=8, type=int, help="Number of samples to visualize")
    return parser.parse_args()


def visualize_velocity_maps(velocities, save_dir, step_idx):
    """
    Visualize velocity maps v_t(x).
    velocities: (B, C, H, W) tensor
    """
    # Normalize velocity for visualization: map [min, max] to [0, 1]
    # Or just simple min-max per image
    B = velocities.shape[0]
    for i in range(B):
        v = velocities[i]
        v_min, v_max = v.min(), v.max()
        v_norm = (v - v_min) / (v_max - v_min + 1e-8)
        save_image(v_norm, save_dir / f"velocity_step_{step_idx:04d}_sample_{i}.png")


def visualize_trajectories_pca(all_samples, save_dir):
    """
    Visualize trajectories projected to 2D PCA space.
    all_samples: List of (B, C, H, W) tensors, length T+1
    """
    T = len(all_samples)
    B = all_samples[0].shape[0]
    
    # Flatten samples: (T * B, D)
    flat_samples = torch.cat([s.flatten(start_dim=1) for s in all_samples], dim=0)
    
    # Fit PCA
    pca_result = torch_pca(flat_samples, n_components=2)
    
    # Reshape back to (T, B, 2)
    pca_result = pca_result.reshape(T, B, 2)
    
    plt.figure(figsize=(10, 10))
    for i in range(B):
        traj = pca_result[:, i, :]
        plt.plot(traj[:, 0], traj[:, 1], marker='.', alpha=0.5, label=f"Sample {i}" if i < 5 else None)
        # Mark start and end
        plt.scatter(traj[0, 0], traj[0, 1], c='green', s=50, marker='o') # Start (Noise)
        plt.scatter(traj[-1, 0], traj[-1, 1], c='red', s=50, marker='x') # End (Data)
        
    plt.title("Flow Matching Trajectories (PCA Projection)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True)
    plt.savefig(save_dir / "trajectories_pca.png")
    plt.close()


def visualize_vector_field_slice(model, x_start, x_end, device, save_dir, time_steps=10):
    """
    Visualize vector field on a 2D slice defined by 3 points.
    We use x_start (noise), x_end (data), and a random third point to define a plane.
    """
    # Take the first sample in the batch
    x0 = x_start[0].flatten()
    x1 = x_end[0].flatten()
    x2 = torch.randn_like(x0) # Random 3rd point
    
    # Gram-Schmidt to get orthonormal basis
    u = x1 - x0
    u = u / torch.norm(u)
    
    v = x2 - x0
    v = v - torch.dot(v, u) * u
    v = v / torch.norm(v)
    
    # Define grid
    grid_size = 20
    range_scale = 1.5 * torch.norm(x1 - x0).item()
    xs = np.linspace(-range_scale, range_scale, grid_size)
    ys = np.linspace(-range_scale, range_scale, grid_size)
    X, Y = np.meshgrid(xs, ys)
    
    # Prepare grid points in high-dim space
    grid_points = []
    for i in range(grid_size):
        for j in range(grid_size):
            # Point = Center + x*u + y*v. Let Center be (x0+x1)/2
            center = (x0 + x1) / 2
            p = center + X[i, j] * u + Y[i, j] * v
            grid_points.append(p)
            
    grid_tensor = torch.stack(grid_points).reshape(-1, *x_start.shape[1:]).to(device)
    
    # Iterate over time steps t=0, 0.1, ..., 1.0
    t_values = torch.linspace(0, 1, 11)
    
    for t_val in t_values:
        t_val = t_val.item()
        # Process in batches to avoid OOM
        batch_size = 4 # Use small batch size
        vectors_list = []
        
        with torch.no_grad():
            for i in range(0, grid_tensor.shape[0], batch_size):
                batch_grid = grid_tensor[i:i+batch_size]
                t_tensor = torch.ones(batch_grid.shape[0], device=device) * t_val
                batch_vectors = model(batch_grid, t_tensor, extra={})
                vectors_list.append(batch_vectors.cpu())
                
        vectors = torch.cat(vectors_list, dim=0).to(device)
            
        # Project vectors back to 2D plane
        vectors_flat = vectors.flatten(start_dim=1)
        U_grid = torch.matmul(vectors_flat, u).cpu().numpy().reshape(grid_size, grid_size)
        V_grid = torch.matmul(vectors_flat, v).cpu().numpy().reshape(grid_size, grid_size)
        
        plt.figure(figsize=(10, 10))
        plt.quiver(X, Y, U_grid, V_grid)
        
        # Project trajectory onto this plane
        def project(p):
            p_flat = p.flatten()
            center = (x0 + x1) / 2
            diff = p_flat - center
            return torch.dot(diff, u).item(), torch.dot(diff, v).item()
            
        p0_u, p0_v = project(x0)
        p1_u, p1_v = project(x1)
        
        plt.scatter(p0_u, p0_v, c='green', s=100, label='Start (Noise)')
        plt.scatter(p1_u, p1_v, c='red', s=100, label='End (Data)')
        
        plt.title(f"Vector Field Slice at t={t_val:.1f}")
        plt.legend()
        plt.grid(True)
        plt.savefig(save_dir / f"vector_field_slice_t_{t_val:.1f}.png")
        plt.close()


def main(args):
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s %(levelname)-8s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    device = torch.device(args.device)
    
    # Setup model
    logger.info("Initializing Model")
    model = instantiate_model(
        architechture=args.dataset,
        is_discrete=args.discrete_flow_matching,
        use_ema=args.use_ema,
    )
    model.to(device)
    model_without_ddp = model
    
    # Load checkpoint
    optimizer = torch.optim.AdamW(model.parameters()) # Dummy optimizer for loading
    lr_schedule = torch.optim.lr_scheduler.ConstantLR(optimizer) # Dummy
    loss_scaler = NativeScaler() # Dummy
    
    load_model(
        args=args,
        model_without_ddp=model_without_ddp,
        optimizer=optimizer,
        loss_scaler=loss_scaler,
        lr_schedule=lr_schedule,
    )
    
    model.eval()
    
    # Setup data (just to get one batch)
    logger.info(f"Initializing Dataset: {args.dataset}")
    transform_train = get_train_transform()
    if args.dataset == "imagenet":
        dataset = datasets.ImageFolder(args.data_path, transform=transform_train)
    elif args.dataset == "cifar10":
        dataset = datasets.CIFAR10(
            root=args.data_path,
            train=True,
            download=True,
            transform=transform_train,
        )
    else:
        raise NotImplementedError
        
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.num_vis_samples,
        shuffle=True,
        drop_last=True,
    )
    
    # Get one batch
    samples, labels = next(iter(data_loader))
    samples = samples.to(device)
    labels = labels.to(device)
    
    # Prepare for reconstruction (Noise to Data)
    # Actually, standard flow matching generates from Noise (t=0) to Data (t=1) or vice versa depending on definition
    # In this repo: 
    # t=0 is Noise (source), t=1 is Data (target) usually for generation.
    # Let's check train.py: x_1 is data, x_0 is noise? 
    # train_loop.py: t ~ U[0,1], x_t = (1-t)x_0 + t x_1? Or x_t = t x_1 + (1-t) x_0?
    # Usually x_1 is data.
    # Let's assume we want to visualize generation: Noise -> Data.
    
    # Reconstruction task: Start from Noisy Data
    # Match logic in eval_loop.py
    # x_0 = samples_scaled + args.noise_level * noise
    
    samples_scaled = samples * 2.0 - 1.0
    noise = torch.randn_like(samples_scaled)
    
    # Use noise_level from args if available, else default to 1.0 (pure generation)
    # But user likely wants reconstruction as per request.
    noise_level = getattr(args, "noise_level", 1.0)
    logger.info(f"Visualizing reconstruction with noise level: {noise_level}")
    
    x_curr = samples_scaled + noise_level * noise
    
    # We integrate from t=0 to t=1?
    # In eval_loop.py:
    # synthetic_samples = solver.sample(time_grid=time_grid, x_init=x_0, ...)
    # time_grid is [0, 1] usually.
    # So we start at x_curr (noisy) and flow to data.
    # Note: If noise_level is small, x_curr is close to data.
    # If noise_level is 1.0, it's like pure noise (if data is normalized).
    # Actually standard diffusion/flow matching:
    # t=0 is usually noise, t=1 is data? Or vice versa?
    # In this repo's train.py:
    # t = torch.rand(...)
    # x_t = (1 - (1 - sigma_min) * t) * x_0 + t * x_1  (This is just an example, need to check exact path)
    # Actually let's trust eval_loop.py which calls solver.sample with time_grid.
    # If time_grid is [0, 1], it goes from 0 to 1.
    # And x_init is passed.
    
    # So we just set x_curr = samples_scaled + noise_level * noise
    
    save_dir = Path(args.output_dir) / "vis"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Time steps
    timesteps = torch.linspace(0, 1, args.vis_steps + 1, device=device)
    dt = 1.0 / args.vis_steps
    
    all_samples = [x_curr.cpu()]
    
    logger.info("Starting integration and visualization...")
    
    with torch.no_grad():
        for i in range(args.vis_steps):
            t_val = timesteps[i]
            t_tensor = torch.ones(x_curr.shape[0], device=device) * t_val
            
            # Compute velocity
            # Note: model forward might need extra args like label
            # If conditional, we pass label. If unconditional, label might be ignored or null.
            # The code uses 'extra={"label": label}'
            velocity = model(x_curr, t_tensor, extra={"label": labels})
            
            # Visualize velocity map
            # visualize_velocity_maps(velocity.cpu(), save_dir, i)
            
            # Euler step
            x_curr = x_curr + velocity * dt
            all_samples.append(x_curr.cpu())
            
    # Visualize Trajectories
    visualize_trajectories_pca(all_samples, save_dir)
    
    # Visualize Vector Field Slice (using start and end of first sample)
    # Generate slices for t=0, 0.1, ..., 1.0
    visualize_vector_field_slice(model, all_samples[0].to(device), all_samples[-1].to(device), device, save_dir)
    
    logger.info(f"Visualizations saved to {save_dir}")

if __name__ == "__main__":
    args = get_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
