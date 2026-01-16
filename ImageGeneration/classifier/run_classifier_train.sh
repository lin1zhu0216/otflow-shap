#!/bin/bash
# Train ResNet18 (DiffuSHAP Port) on CUB-50
# Usage: bash run_classifier_train.sh

# Set TORCH_HOME to local directory to fix permission issues
export TORCH_HOME=./weights
mkdir -p $TORCH_HOME

# Use GPU (Avoid 4 due to driver issues, use 1/2)
export CUDA_VISIBLE_DEVICES=1

echo "Starting DiffuSHAP-style ResNet18 training on CUB-50..."

python train_resnet.py \
  --data_path /home/zhangcenwei/workspace/RectifiedFlow/assets/CUB50_32 \
  --save_path ./classifier/weights/resnet_cub50.pth \
  --epochs 100 \
  --batch_size 64 \
  --lr 0.001
