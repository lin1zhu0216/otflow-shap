#!/bin/bash
# Stage 2: Regularization Phase
# Load Overfit Weights -> Apply Strong Augmentation -> Fine-tune with Low LR

# Set TORCH_HOME to local directory to fix permission issues
export TORCH_HOME=./weights
mkdir -p $TORCH_HOME

# Use GPU 
export CUDA_VISIBLE_DEVICES=1

echo "Starting Stage 2: Strong Regularization on Overfit Model..."

python train_resnet.py \
  --data_path /home/zhangcenwei/workspace/RectifiedFlow/assets/CUB50_32 \
  --save_path ./classifier/weights/resnet_cub50_stage2.pth \
  --resume ./classifier/weights/resnet_cub50.pth \
  --epochs 100 \
  --batch_size 64 \
  --lr 0.0005 \
  --strong_aug
