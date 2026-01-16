import os
import shutil

source_root = '/home/zhangcenwei/workspace/RectifiedFlow/assets/CUB200_32'
dest_root = '/home/zhangcenwei/workspace/RectifiedFlow/assets/CUB50_32'

def create_subset(split):
    src_split = os.path.join(source_root, split)
    dst_split = os.path.join(dest_root, split)
    
    if os.path.exists(dst_split):
        shutil.rmtree(dst_split)
    os.makedirs(dst_split)
    
    # Get all classes and sort them
    classes = sorted(os.listdir(src_split))
    selected_classes = classes[:50] # Select first 50
    
    print(f"Processing {split}: Selected {len(selected_classes)} classes from {classes[0]} to {selected_classes[-1]}")
    
    for cls in selected_classes:
        src_path = os.path.join(src_split, cls)
        dst_path = os.path.join(dst_split, cls)
        os.symlink(src_path, dst_path)
    
    print(f"Linked {len(selected_classes)} classes to {dst_split}")

if __name__ == '__main__':
    create_subset('train')
    create_subset('test')
    print("CUB-50 Dataset created successfully at", dest_root)
