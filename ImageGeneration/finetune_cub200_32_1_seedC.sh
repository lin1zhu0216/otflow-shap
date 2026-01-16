
# 32x32 Fine-tuning Script
# Usage: bash finetune_cub200_32.sh
# CUDA_VISIBLE_DEVICES=2,3,4,5,6
CUDA_VISIBLE_DEVICES=4,5 python ./main.py \
  --config ./configs/rectified_flow/cub200_rf_finetune_32.py \
  --mode train \
  --workdir ./logs/cub200_32_finetune_seedC \
  --config.training.resume_ckpt=./logs/1_rectified_flow/checkpoints/checkpoint_8.pth \
  --config.training.seed=123456