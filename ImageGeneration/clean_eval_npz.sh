#!/bin/bash
# 清理脚本：删除 eval 目录下的所有 .npz 文件
# 用途：当不想改变模型 evaluation 逻辑，但想重新运行评估生成数据时使用。

TARGET_DIR="./logs/cub200_32_finetune/eval"

if [ -d "$TARGET_DIR" ]; then
    echo "正在清理目录: $TARGET_DIR 中所有的 .npz 文件..."
    find "$TARGET_DIR" -name "*.npz" -type f -print -delete
    echo "清理完成。"
else
    echo "警告: 目录 $TARGET_DIR 不存在，跳过清理。"
fi
