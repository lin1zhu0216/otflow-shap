import argparse
import logging
import os
import sys
from pathlib import Path

import torch
import torchvision.datasets as datasets
from torchvision.utils import save_image

from train_arg_parser import get_args_parser
from training.data_transform import get_train_transform

def main(args):
    device = torch.device(args.device)
    
    # Setup data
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
        batch_size=8,
        shuffle=True,
        drop_last=True,
    )
    
    # Get one batch
    samples, _ = next(iter(data_loader))
    samples = samples.to(device)
    
    # Scale to [-1, 1]
    samples_scaled = samples * 2.0 - 1.0
    
    noise_levels = [0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
    
    save_dir = Path(args.output_dir) / "noise_levels"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Save original
    save_image(samples, save_dir / "original.png")
    
    for nl in noise_levels:
        noise = torch.randn_like(samples_scaled)
        noisy_samples = samples_scaled + nl * noise
        
        # Clip to [-1, 1] for visualization? 
        # Usually we want to see the raw noisy data, but to save as image we need [0, 1]
        # If noise is large, values will be outside [-1, 1].
        # We clamp for visualization.
        noisy_vis = torch.clamp(noisy_samples * 0.5 + 0.5, 0, 1)
        
        save_image(noisy_vis, save_dir / f"noisy_level_{nl}.png")
        print(f"Saved noise level {nl}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Check Noise Levels", parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
