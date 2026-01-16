#!/bin/bash
# Train DenseNet-121 on CUB-50 (Stage 2: Strong Augmentation)
# Usage: bash run_densenet_stage2.sh

# Set TORCH_HOME to local directory
export TORCH_HOME=./weights
mkdir -p $TORCH_HOME

# Use GPU
export CUDA_VISIBLE_DEVICES=1

echo "Starting DenseNet-121 Stage 2 (Fine-tuning with Strong Aug)..."

python train_resnet.py \
  --arch densenet121 \
  --resume ./classifier/weights/densenet_cub50.pth \
  --save_path ./classifier/weights/densenet_cub50_stage2.pth \
  --epochs 100 \
  --batch_size 64 \
  --lr 0.0005 \
  --strong_aug
