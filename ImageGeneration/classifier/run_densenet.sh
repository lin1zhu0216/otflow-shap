#!/bin/bash
# Train DenseNet-121 on CUB-50
# Usage: bash run_densenet.sh

# Set TORCH_HOME to local directory
export TORCH_HOME=./weights
mkdir -p $TORCH_HOME

# Use GPU (Avoid 4 due to driver issues, use 1/2)
export CUDA_VISIBLE_DEVICES=1

echo "Starting DenseNet-121 training on CUB-50..."

python train_resnet.py \
  --arch densenet121 \
  --data_path /home/zhangcenwei/workspace/RectifiedFlow/assets/CUB50_32 \
  --save_path ./classifier/weights/densenet_cub50.pth \
  --epochs 100 \
  --batch_size 64 \
  --lr 0.005
