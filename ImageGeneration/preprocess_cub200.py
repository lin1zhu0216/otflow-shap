
import os
import shutil
import numpy as np
from PIL import Image
from tqdm import tqdm
import random

# 配置路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, 'assets', 'CUB200')
IMAGES_DIR = os.path.join(DATA_ROOT, 'images')

# 配置输出
CONFIGS = [
    {'size': (32, 32), 'output_dir': os.path.join(PROJECT_ROOT, 'assets', 'CUB200_32')},
    {'size': (64, 64), 'output_dir': os.path.join(PROJECT_ROOT, 'assets', 'CUB200_64')},
]

def load_metadata():
    """读取 CUB-200 的元数据"""
    print("Loading metadata...")
    
    # 1. Images: ID -> Filename
    images = {}
    with open(os.path.join(DATA_ROOT, 'images.txt'), 'r') as f:
        for line in f:
            parts = line.strip().split()
            images[int(parts[0])] = parts[1]
            
    # 2. Bounding Boxes: ID -> (x, y, w, h)
    bboxes = {}
    with open(os.path.join(DATA_ROOT, 'bounding_boxes.txt'), 'r') as f:
        for line in f:
            parts = line.strip().split()
            # x, y, width, height
            bboxes[int(parts[0])] = list(map(float, parts[1:]))
            
    return images, bboxes

def process_image(img_path, bbox, output_size):
    """
    核心算法：以 BBox 为中心的最大正方形裁剪，并缩放。
    """
    try:
        img = Image.open(img_path).convert('RGB')
    except Exception as e:
        print(f"Error opening {img_path}: {e}")
        return None

    W, H = img.size
    x, y, w, h = bbox
    
    # BBox 中心点
    bbox_center_x = x + w / 2
    bbox_center_y = y + h / 2
    
    # 1. 确定裁剪正方形的边长 L
    # 为了保留最多背景且不变形，L 取原图短边长度
    L = min(W, H)
    
    # 2. 确定裁剪框的左上角 (left, top)
    # 目标是让裁剪框中心尽可能接近 BBox 中心
    # 理想 left = bbox_center_x - L / 2
    left = bbox_center_x - L / 2
    top = bbox_center_y - L / 2
    
    # 3. 边界限制 (Clamp)
    # 裁剪框不能超出原图边界
    # left 必须在 [0, W - L] 之间
    # top  必须在 [0, H - L] 之间
    left = max(0, min(left, W - L))
    top = max(0, min(top, H - L))
    
    # box = (left, upper, right, lower)
    crop_box = (left, top, left + L, top + L)
    
    # 4. 裁剪并缩放
    img_cropped = img.crop(crop_box)
    img_resized = img_cropped.resize(output_size, Image.BICUBIC)
    
    return img_resized

def main():
    if not os.path.exists(DATA_ROOT):
        print(f"Error: Data root not found at {DATA_ROOT}")
        return

    images, bboxes = load_metadata()
    all_image_ids = list(images.keys())
    
    # Shuffle and Split 80:20
    random.seed(42) # 固定随机数种子，保证可复现
    random.shuffle(all_image_ids)
    
    split_idx = int(len(all_image_ids) * 0.9)
    train_ids = set(all_image_ids[:split_idx])
    test_ids = set(all_image_ids[split_idx:])
    
    print(f"Total Images: {len(all_image_ids)}")
    print(f"Train Split (90%): {len(train_ids)}")
    print(f"Test Split (10%): {len(test_ids)}")

    for config in CONFIGS:
        output_root = config['output_dir']
        target_size = config['size']
        print(f"\nProcessing for size {target_size} -> {output_root}")
        
        # 清理旧数据 (如果存在)
        if os.path.exists(output_root):
            shutil.rmtree(output_root)
        os.makedirs(output_root)

        for image_id in tqdm(all_image_ids):
            rel_path = images[image_id]
            bbox = bboxes[image_id]
            is_train = image_id in train_ids
            
            src_path = os.path.join(IMAGES_DIR, rel_path)
            
            # 结构: OUTPUT_ROOT / train_or_test / class_name / file_name
            subset_folder = 'train' if is_train else 'test'
            class_name = os.path.dirname(rel_path)
            file_name = os.path.basename(rel_path)
            
            dst_dir = os.path.join(output_root, subset_folder, class_name)
            os.makedirs(dst_dir, exist_ok=True)
            dst_path = os.path.join(dst_dir, file_name)
            
            # 处理
            processed_img = process_image(src_path, bbox, target_size)
            
            if processed_img:
                processed_img.save(dst_path)

    print("\nDone! Datasets processed.")

if __name__ == '__main__':
    main()
