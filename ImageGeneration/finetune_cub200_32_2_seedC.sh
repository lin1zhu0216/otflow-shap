
# 64x64 Fine-tuning Script (Transfer from 32x32)
# Usage: bash finetune_cub200_64.sh
# CUDA_VISIBLE_DEVICES=1,2,3,4,5
CUDA_VISIBLE_DEVICES=1,2,3,4,5 python ./main.py \
  --config ./configs/rectified_flow/cub200_rf_reflow_train_32.py \
  --mode reflow \
  --workdir ./logs/cub200_32_reflow_train_seedC \
  --config.reflow.data_root ./assets/reflow_data/cub200_32_gen_data_seedC \
  --config.reflow.last_flow_ckpt ./logs/cub200_32_finetune_seedC/checkpoints/checkpoint_30.pth \
  --config.training.n_iters 150000 \
  --config.training.seed 123456 