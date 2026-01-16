# 1-RF 训练

CUDA_VISIBLE_DEVICES=1,2,3 python ./main.py \
  --config ./configs/rectified_flow/cub200_rf_finetune_32.py \
  --mode train \
  --workdir ./logs/cub200_32_finetune_seedA \
  --config.training.resume_ckpt=./logs/1_rectified_flow/checkpoints/checkpoint_8.pth \
  --config.training.seed=42
### config.seed = 42（A） 2026（B） 123456（C）

# 基于1-RF生成数据对
CUDA_VISIBLE_DEVICES=1,2,3,4,5 python ./main.py \
  --config ./configs/rectified_flow/cub200_rf_finetune_32_gen_data.py \
  --eval_folder eval\
  --mode reflow \
  --workdir ./logs/tmp \
  --config.reflow.last_flow_ckpt "./logs/cub200_32_finetune_seedC/checkpoints/checkpoint_30.pth" \
  --config.reflow.data_root "./assets/reflow_data/cub200_32_gen_data_seedC" \
  --config.reflow.total_number_of_samples 10000 \
  --config.seed 123456 
### config.seed 和原来1-RF保持一致 42（A） 2026（B） 123456（C）

# 2-RF训练
CUDA_VISIBLE_DEVICES=1,2,3,4,5 python ./main.py \
  --config ./configs/rectified_flow/cub200_rf_reflow_train_32.py \
  --mode reflow \
  --workdir ./logs/cub200_32_reflow_train_seedA \
  --config.reflow.data_root ./assets/reflow_data/cub200_32_gen_data_seedA \
  --config.reflow.last_flow_ckpt ./logs/cub200_32_finetune_seedA/checkpoints/checkpoint_30.pth \
  --config.training.n_iters 150000 \
  --config.training.seed 42

# 分类器测试集批量评估（计算准确率）
cd /home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/classifier

CUDA_VISIBLE_DEVICES=1 python test.py \
  --weights ./classifier/weights/resnet_cub50_stage2.pth \
  --arch resnet18 \
  --mode test
# 单张图片推理
CUDA_VISIBLE_DEVICES=1 python test.py \
  --weights ./classifier/weights/resnet_cub50_stage2.pth \
  --arch resnet18 \
  --mode single \
  --image /home/zhangcenwei/workspace/RectifiedFlow/assets/CUB50_32/test/001.Black_footed_Albatross/Black_Footed_Albatross_0003_796136.jpg

# exp3
CUDA_VISIBLE_DEVICES=1 python experiments/experiment3.py

# exp4
CUDA_VISIBLE_DEVICES=1 python experiments/experiment4.py
