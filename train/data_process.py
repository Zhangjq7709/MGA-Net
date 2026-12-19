# data_process.py
# -*- coding: utf-8 -*-

import os
import numpy as np


def extract_index(filename):
    """
    386_xxx.png -> 386
    """
    base = os.path.splitext(filename)[0]
    return int(base.split('_')[0])


def get_data(split, root_dir, num_classes=5, max_samples_per_class=None):
    """
    Args:
        split: 'train' or 'test'
        root_dir: 数据集根目录
        num_classes: 类别数
        max_samples_per_class: 每个类别的最大样本数（用于平衡训练集），None表示不限制
    Returns:
        data_dict, data_len
    """

    split_dir = os.path.join(root_dir, split)

    data_post_id = []
    data_npy_info = []     # (npy_path, index)
    data_image_path = []
    data_label = []

    global_post_id = 0

    for class_id in range(num_classes):
        class_dir = os.path.join(split_dir, f'class{class_id}')
        # assert os.path.exists(class_dir), f"{class_dir} not found"
        if not os.path.exists(class_dir):
            # 允许某些类别目录不存在（例如该类目前没有样本），但仍然保留类别编号
            print(f"  ⚠️  警告: {class_dir} 不存在，将该类别视为无样本，继续其它类别。")
            continue

        gray_root = os.path.join(class_dir, 'gray_images')
        if not os.path.exists(gray_root):
            # 允许类别存在但还没有任何灰度图数据
            print(f"  ⚠️  警告: {gray_root} 不存在，将 class{class_id} 视为无样本，继续其它类别。")
            continue

        # assert os.path.exists(gray_root), f"{gray_root} not found"

        # 找到所有 batch_x 文件夹
        batch_dirs = sorted(
            [d for d in os.listdir(gray_root) if d.startswith('batch_')],
            key=lambda x: int(x.split('_')[1])
        )

        print(f"\n[数据加载] 加载 {split}/class{class_id}: 找到 {len(batch_dirs)} 个batch文件夹: {batch_dirs}")

        class_samples = []  # 临时存储当前类别的所有样本
        
        for batch_dir in batch_dirs:
            batch_id = batch_dir.split('_')[1]

            # 对应的 npy 文件
            npy_path = os.path.join(class_dir, f'matrices_{batch_id}.npy')
            if not os.path.exists(npy_path):
                print(f"  ⚠️  警告: {npy_path} 不存在，跳过 batch_{batch_id}")
                continue

            # mmap 方式加载 npy
            try:
                npy_data = np.load(npy_path, mmap_mode='r')
                npy_len = len(npy_data)
            except Exception as e:
                print(f"  ⚠️  警告: {split}/class{class_id}/batch_{batch_id}: 无法加载npy文件 {npy_path}, 错误: {e}，跳过")
                continue

            img_dir = os.path.join(gray_root, batch_dir)
            if not os.path.exists(img_dir):
                print(f"  ⚠️  警告: {img_dir} 不存在，跳过 batch_{batch_id}")
                continue
                
            img_files = sorted(
                [f for f in os.listdir(img_dir) if f.endswith('.png')],
                key=extract_index
            )
            
            # 打印每个batch的信息
            if len(img_files) == 0:
                print(f"  ⚠️  警告: class{class_id}/batch_{batch_id}: npy文件有 {npy_len} 个样本，但图片文件夹为空，跳过")
                continue

            # 对齐检查
            try:
                max_idx = max(extract_index(f) for f in img_files) if img_files else -1
                if max_idx >= npy_len:
                    print(f"  ⚠️  警告: {split}/class{class_id}/batch_{batch_id}: 图片索引 {max_idx} >= npy长度 {npy_len}，跳过该batch")
                    continue
            except Exception as e:
                print(f"  ⚠️  警告: {split}/class{class_id}/batch_{batch_id}: 解析图片索引时出错: {e}，跳过")
                continue

            # 构建样本
            batch_sample_count = 0
            for fname in img_files:
                try:
                    idx = extract_index(fname)
                    img_path = os.path.join(img_dir, fname)
                    
                    # 验证图片文件是否存在
                    if not os.path.exists(img_path):
                        print(f"  ⚠️  警告: 图片文件不存在 {img_path}，跳过")
                        continue

                    class_samples.append({
                        'post_id': global_post_id,
                        'npy_info': (npy_path, idx),
                        'image_path': img_path,
                        'label': class_id
                    })
                    global_post_id += 1
                    batch_sample_count += 1
                except Exception as e:
                    print(f"  ⚠️  警告: 处理图片 {fname} 时出错: {e}，跳过")
                    continue
            
            print(f"  ✅ {split}/class{class_id}/batch_{batch_id}: npy文件有 {npy_len} 个样本，实际加载 {batch_sample_count} 个样本 (图片数: {len(img_files)})")

        # 如果设置了最大样本数限制，且是训练集，则随机采样
        original_count = len(class_samples)
        if max_samples_per_class is not None and split == 'train' and len(class_samples) > max_samples_per_class:
            import random
            random.seed(42)  # 固定随机种子以保证可复现
            class_samples = random.sample(class_samples, max_samples_per_class)
            print(f"  [采样] class{class_id}: 从 {original_count} 个样本中随机采样 {max_samples_per_class} 个")

        print(f"  [汇总] {split}/class{class_id}: 总共加载 {len(class_samples)} 个样本\n")

        # 添加到总数据列表
        for sample in class_samples:
            data_post_id.append(sample['post_id'])
            data_npy_info.append(sample['npy_info'])
            data_image_path.append(sample['image_path'])
            data_label.append(sample['label'])

    data_dict = {
        'post_id': np.array(data_post_id),
        'npy_info': data_npy_info,
        'image_path': data_image_path,
        'label': np.array(data_label)
    }

    return data_dict, len(data_post_id)
