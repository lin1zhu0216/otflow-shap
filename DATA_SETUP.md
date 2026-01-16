
# Data Separation Setup Guide

This repository contains only the source code. To reproduce the experiments (Exp 1-4), you need to manually place the large asset files (Datasets, Weights, Checkpoints) in the correct locations.

## 1. Directory Structure
Please create the following directories if they don't exist:
```bash
mkdir -p ImageGeneration/assets/CUB50_32
mkdir -p ImageGeneration/classifier/classifier/weights
mkdir -p ImageGeneration/logs
```

## 2. Required Files

### A. Dataset (CUB-200 / CUB-50)
*   **Source**: Ask the project lead for the `CUB50_32` dataset folder.
*   **Destination**: `ImageGeneration/assets/CUB50_32/`
    *   Should contain `train/` and `test/` subfolders.

### B. Pretrained Classifier (ResNet-18)
*   **Source**: `resnet_cub50_stage2.pth`
*   **Destination**: `ImageGeneration/classifier/classifier/weights/resnet_cub50_stage2.pth`
*   **Usage**: Required for filtering samples and computing Shapley values.

### C. Model Checkpoints (For Exp 3 & 4)
If you want to run analysis without retraining, you need the trained Rectified Flow weights.

*   **1-RF Models** (Random Flow):
    *   `cub200_32_finetune_seedA/checkpoints/checkpoint_30.pth` -> `ImageGeneration/logs/cub200_32_finetune_seedA/checkpoints/`
    *   (Similarly for Seed B and C)

*   **2-RF Models** (Rectified Flow / Reflow):
    *   `cub200_32_reflow_train_seedA/checkpoints/checkpoint_30.pth` -> `ImageGeneration/logs/cub200_32_reflow_train_seedA/checkpoints/`
    *   (Similarly for Seed B and C)

## 3. Environment
Install dependencies:
```bash
pip install -r requirements.txt
```
