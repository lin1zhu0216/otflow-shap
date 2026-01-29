🚀 Training Pipeline
1. 1-RF Fine-tuning
Train the initial Rectified Flow model.

Bash

CUDA_VISIBLE_DEVICES=1,2,3 python ./main.py \
  --config ./configs/rectified_flow/cub200_rf_finetune_32.py \
  --mode train \
  --workdir ./logs/cub200_32_finetune_seedA \
  --config.training.resume_ckpt=./logs/1_rectified_flow/checkpoints/checkpoint_8.pth \
  --config.training.seed=42
Note: Seeds available: 42 (A), 2026 (B), 123456 (C).

2. Generate Data Pairs (Reflow Data)
Generate data pairs based on the 1-RF model to prepare for the Reflow process.

Bash

CUDA_VISIBLE_DEVICES=1,2,3,4,5 python ./main.py \
  --config ./configs/rectified_flow/cub200_rf_finetune_32_gen_data.py \
  --eval_folder eval \
  --mode reflow \
  --workdir ./logs/tmp \
  --config.reflow.last_flow_ckpt "./logs/cub200_32_finetune_seedC/checkpoints/checkpoint_30.pth" \
  --config.reflow.data_root "./assets/reflow_data/cub200_32_gen_data_seedC" \
  --config.reflow.total_number_of_samples 10000 \
  --config.seed 123456 
Make sure --config.seed matches the seed used in Step 1.

3. 2-RF Training (Reflow)
Train the 2ndnd stage Rectified Flow using the generated data pairs.

Bash

CUDA_VISIBLE_DEVICES=1,2,3,4,5 python ./main.py \
  --config ./configs/rectified_flow/cub200_rf_reflow_train_32.py \
  --mode reflow \
  --workdir ./logs/cub200_32_reflow_train_seedA \
  --config.reflow.data_root ./assets/reflow_data/cub200_32_gen_data_seedA \
  --config.reflow.last_flow_ckpt ./logs/cub200_32_finetune_seedA/checkpoints/checkpoint_30.pth \
  --config.training.n_iters 150000 \
  --config.training.seed 42
📊 Evaluation & Inference
Classifier Batch Evaluation
Calculate accuracy on the test set using a pre-trained classifier.

Bash

cd ./classifier

CUDA_VISIBLE_DEVICES=1 python test.py \
  --weights ./classifier/weights/resnet_cub50_stage2.pth \
  --arch resnet18 \
  --mode test
Single Image Inference
Run inference on a specific image path.

Bash

CUDA_VISIBLE_DEVICES=1 python test.py \
  --weights ./classifier/weights/resnet_cub50_stage2.pth \
  --arch resnet18 \
  --mode single \
  --image /path/to/your/image.jpg
🧪 Experiments
Run specific experimental scripts:

Experiment 3:

Bash

CUDA_VISIBLE_DEVICES=1 python experiments/experiment3.py
Experiment 4:

Bash

CUDA_VISIBLE_DEVICES=1 python experiments/experiment4.py
