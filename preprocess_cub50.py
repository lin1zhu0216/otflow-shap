"""
将 CUB50 数据集中的所有图片按照先缩放再中心裁剪的方式处理到 64x64
"""
import os
from PIL import Image
import numpy as np
from tqdm import tqdm


def center_crop_arr(pil_image, image_size):
    """
    中心裁剪函数 - 基于 diffushap/main.py 中的实现
    先缩放图片使得最小边等于目标尺寸，然后中心裁剪
    """
    # 如果图片太小，先放大
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    # 缩放到合适的尺寸
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    # 转换为数组并中心裁剪
    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size]


def process_cub50_dataset(input_dir="./data/CUB50/train", output_dir="./data/CUB50_crop", image_size=64):
    """
    处理整个 CUB50 数据集
    """
    print(f"Processing CUB50 dataset...")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Target image size: {image_size}x{image_size}\n")

    # 获取所有类别文件夹
    class_folders = sorted([f for f in os.listdir(input_dir)
                           if os.path.isdir(os.path.join(input_dir, f))])

    print(f"Found {len(class_folders)} classes")

    total_images = 0
    processed_images = 0
    errors = 0

    # 遍历每个类别
    for class_folder in tqdm(class_folders, desc="Processing classes"):
        input_class_path = os.path.join(input_dir, class_folder)
        output_class_path = os.path.join(output_dir, class_folder)

        # 创建输出文件夹
        os.makedirs(output_class_path, exist_ok=True)

        # 获取该类别下的所有图片
        image_files = [f for f in os.listdir(input_class_path)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

        total_images += len(image_files)

        # 处理每张图片
        for image_file in image_files:
            input_image_path = os.path.join(input_class_path, image_file)
            output_image_path = os.path.join(output_class_path, image_file)

            try:
                # 读取图片
                pil_image = Image.open(input_image_path)

                # 如果是灰度图，转换为 RGB
                if pil_image.mode != 'RGB':
                    pil_image = pil_image.convert('RGB')

                # 中心裁剪
                cropped_arr = center_crop_arr(pil_image, image_size)

                # 保存处理后的图片
                cropped_image = Image.fromarray(cropped_arr)
                cropped_image.save(output_image_path)

                processed_images += 1

            except Exception as e:
                print(f"\nError processing {input_image_path}: {e}")
                errors += 1

    print(f"\n" + "=" * 60)
    print(f"Processing completed!")
    print(f"Total images: {total_images}")
    print(f"Successfully processed: {processed_images}")
    print(f"Errors: {errors}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    process_cub50_dataset(
        input_dir="./data/CUB50/train",
        output_dir="./data/CUB50_crop",
        image_size=64
    )
