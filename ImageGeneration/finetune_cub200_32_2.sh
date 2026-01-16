
# 64x64 Fine-tuning Script (Transfer from 32x32)
# Usage: bash finetune_cub200_64.sh
# CUDA_VISIBLE_DEVICES=2,3,4,5,6
CUDA_VISIBLE_DEVICES=4,5,6 python ./main.py \
  --config ./configs/rectified_flow/cub200_rf_reflow_train_32.py \
  --mode reflow \
  --workdir ./logs/cub200_32_reflow_train \
  --config.reflow.data_root ./assets/reflow_data/cub200_32_gen_data