# -*- coding: utf-8 -*-
"""
数据集构建模块 —— 基于 TensorFlow 2.2 + Keras 的花卉识别系统
===========================================================

职责:
    1. 校验 ImageFolder 格式数据集目录结构;
    2. 获取 类别名 -> 类别索引 的映射 (与训练时一致);
    3. 用 tf.data 构建 train / val / test 数据管道 (解码 + 增强 + 归一化 + 分批);
    4. 提供单图预处理接口, 供 predict.py / find_correct.py 复用。

【实现说明 (TensorFlow 2.2)】
    - 数据管道: tf.data.Dataset.from_tensor_slices(路径, 标签) -> map(解码 + 预处理)
      -> batch -> prefetch, 避免 image_dataset_from_directory 在 2.2 中
      强制等比例缩放的限制, 保证训练 / 评估 / 推理三处预处理完全一致;
    - 图像解码: tf.io.decode_image (支持 jpg / png / bmp / webp);
    - 训练增强: 短边缩放到 256 -> 随机水平翻转 -> 随机裁剪 224;
    - 评估/推理: 短边缩放到 256 -> 中心裁剪 224 (确定性, 可复现);
    - 归一化: /255 后按 ImageNet 均值方差标准化, 输出 float32 [H, W, 3] (channels_last);
    - 标签为 int32, 与 SparseCategoricalCrossentropy(from_logits=True) 匹配。
"""

import os

import numpy as np
import tensorflow as tf

from config import IMAGE_MEAN, IMAGE_STD, INPUT_SIZE, RESIZE_SIZE

# 支持的图片扩展名
VALID_IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# 扫描时忽略的常见非数据文件 (json / 说明文档 / 系统文件), 避免误报
IGNORE_NAMES = {"class_indices.json", "README.md", ".DS_Store", "Thumbs.db"}


# ============================ 目录校验 ============================
def check_dataset_dir(data_dir, expect_classes=None, strict=False):
    """校验 ImageFolder 格式数据集目录, 返回类别文件夹名列表。

    期望结构:
        data_dir/
          ├── 类别名1/xxx.jpg ...
          ├── 类别名2/xxx.jpg ...
          └── ...

    Args:
        data_dir:       数据目录 (其下为各类别子文件夹)。
        expect_classes: 期望类别数。
        strict:         True 时类别数与期望不符直接抛 ValueError
                        (训练/评估必须开启, 否则标签含义会错乱)。

    Returns:
        list[str]: 按字母序排列的类别名列表。

    Raises:
        FileNotFoundError: 目录不存在。
        NotADirectoryError: 路径不是目录。
        ValueError: 目录下没有任何类别子文件夹, 或 strict 下类别数不符。
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(
            f"数据集目录不存在: {data_dir}\n"
            f"请按 ImageFolder 格式组织: {data_dir}/类别名/*.jpg")
    if not os.path.isdir(data_dir):
        raise NotADirectoryError(f"路径不是目录: {data_dir}")

    class_dirs = sorted(d for d in os.listdir(data_dir)
                        if os.path.isdir(os.path.join(data_dir, d)))
    if not class_dirs:
        raise ValueError(
            f"目录 {data_dir} 下没有任何类别子文件夹。\n"
            f"请按 '{data_dir}/类别名/图片文件' 的形式组织数据。")
    if expect_classes is not None and len(class_dirs) != expect_classes:
        msg = (f"{data_dir} 下发现 {len(class_dirs)} 个类别, "
               f"与预期的 {expect_classes} 类不一致")
        if strict:
            raise ValueError(
                msg + "。\n请先运行 `python scripts/resplit_dataset.py` "
                      "按类别重新划分 train/val/test, 保证三个子集都包含全部类别。")
        print(f"!!! 警告: {msg}。")
    return class_dirs


def scan_dataset(data_dir):
    """快速扫描数据目录, 提示可能引起解码失败的非图片文件 (仅按扩展名检查)。"""
    if not os.path.isdir(data_dir):
        return
    bad_files = []
    for root, _, files in os.walk(data_dir):
        for name in files:
            if name in IGNORE_NAMES:
                continue
            if not name.lower().endswith(VALID_IMAGE_EXT):
                bad_files.append(os.path.join(root, name))
    if bad_files:
        print(f"!!! 警告: {data_dir} 下检测到 {len(bad_files)} 个非图片文件, "
              f"可能导致解码失败, 例如: {bad_files[:3]}")


# ============================ 类别映射 ============================
def get_class_to_idx(data_dir):
    """获取 类别名 -> 类别索引 的映射字典。

    编号规则: 类别文件夹按名称字母序排序后, 依次编号 0, 1, 2, ...。
    训练 / 评估 / 推理必须使用同一份映射 (训练时保存为 class_indices.json)。

    Returns:
        dict[str, int]: {类别名: 类别索引}
    """
    class_dirs = check_dataset_dir(data_dir)
    return {name: idx for idx, name in enumerate(class_dirs)}


def verify_class_consistency(train_dir, eval_dirs, strict=False):
    """校验 train 与 val/test 的类别集合是否一致。

    若 val/test 中类别集合与 train 不一致, 标签含义会错乱, 必须提前发现。

    Args:
        train_dir: 训练集目录。
        eval_dirs: 评估集目录列表 (val / test)。
        strict:    True 时类别不一致直接抛出 ValueError;
                   False 时仅打印警告。
    """
    train_classes = set(check_dataset_dir(train_dir))
    for eval_dir in eval_dirs:
        if not os.path.isdir(eval_dir):
            continue
        eval_classes = set(check_dataset_dir(eval_dir))
        if eval_classes != train_classes:
            msg = (f"{eval_dir} 与 {train_dir} 的类别集合不一致! "
                   f"仅在 train: {sorted(train_classes - eval_classes)[:5]}, "
                   f"仅在 eval: {sorted(eval_classes - train_classes)[:5]}")
            if strict:
                raise ValueError(msg)
            print(f"!!! 警告: {msg}")


def set_data_seed(seed):
    """设置数据管线的随机种子 (与 config.init_env 中的 tf.random.set_seed 配合)。"""
    tf.random.set_seed(seed)


# ============================ 图像预处理 ============================
def decode_image(image_path):
    """读取并解码图片文件, 返回 float32 [H, W, 3] (取值 0~255)。"""
    raw = tf.io.read_file(image_path)
    image = tf.io.decode_image(raw, channels=3, dtype=tf.uint8)
    image.set_shape([None, None, 3])
    return tf.cast(image, tf.float32)


def _resize_short_side(image, size=RESIZE_SIZE):
    """将短边缩放到 size, 保持长宽比 (与 PIL 的等比缩放语义一致)。"""
    height = tf.cast(tf.shape(image)[0], tf.float32)
    width = tf.cast(tf.shape(image)[1], tf.float32)
    scale = tf.cast(size, tf.float32) / tf.minimum(height, width)
    # 向下取整后再用 max 兜底, 避免极小图片缩放后不足裁剪尺寸
    new_h = tf.maximum(tf.cast(tf.floor(height * scale), tf.int32), size)
    new_w = tf.maximum(tf.cast(tf.floor(width * scale), tf.int32), size)
    return tf.image.resize(image, [new_h, new_w],
                           method=tf.image.ResizeMethod.BILINEAR)


def normalize(image):
    """[0,255] -> [0,1] -> ImageNet 均值方差标准化。"""
    image = image / 255.0
    mean = tf.constant(IMAGE_MEAN, dtype=tf.float32)
    std = tf.constant(IMAGE_STD, dtype=tf.float32)
    return (image - mean) / std


def preprocess_image(image, training=True, input_size=INPUT_SIZE,
                     resize_size=RESIZE_SIZE):
    """对已解码的 float32 图像做增强 + 裁剪 + 归一化。

    训练: 短边缩放 -> 随机水平翻转 -> 随机裁剪 input_size (数据增强);
    评估: 短边缩放 -> 中心裁剪 input_size (确定性, 可复现)。
    """
    image = _resize_short_side(image, resize_size)
    if training:
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_crop(image, [input_size, input_size, 3])
    else:
        image = tf.image.resize_with_crop_or_pad(image, input_size, input_size)
    return normalize(image)


def preprocess_image_file(image_path, input_size=INPUT_SIZE, training=False):
    """单图预处理 (供推理复用), 与数据管道的评估变换严格一致。

    Returns:
        np.ndarray: [1, input_size, input_size, 3] float32 (channels_last)。
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"图片不存在: {image_path}")
    if not image_path.lower().endswith(VALID_IMAGE_EXT):
        raise ValueError(
            f"不支持的文件类型: {image_path}, 支持: {VALID_IMAGE_EXT}")
    try:
        image = decode_image(image_path)
    except Exception as e:
        raise RuntimeError(f"图片解码失败 (文件可能损坏): {image_path}\n{e}") from e
    image = preprocess_image(image, training=training, input_size=input_size)
    return image[tf.newaxis, ...].numpy().astype(np.float32)


# ============================ 样本索引 ============================
def _collect_samples(data_dir, class_to_idx, num_samples=None, seed=None,
                     strict=True):
    """遍历类别目录, 返回 (图片路径列表, 标签列表)。

    Args:
        class_to_idx: {类别名: 索引}, 决定标签编号 (与训练时保持一致)。
        strict:       True 时要求目录中的类别集合与 class_to_idx 完全一致。
    """
    found_classes = set(check_dataset_dir(data_dir))
    mapping_classes = set(class_to_idx.keys())
    if not mapping_classes:
        raise ValueError(f"类别映射为空, 无法构建数据集: {data_dir}")

    if mapping_classes != found_classes:
        msg = (f"{data_dir} 的类别集合与训练映射不一致! "
               f"仅在映射: {sorted(mapping_classes - found_classes)[:5]}, "
               f"仅在目录: {sorted(found_classes - mapping_classes)[:5]}")
        if strict:
            raise ValueError(msg)
        print(f"!!! 警告: {msg}")

    paths, labels = [], []
    for class_name in sorted(mapping_classes, key=lambda c: class_to_idx[c]):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            print(f"!!! 警告: 缺少类别目录, 已跳过: {class_dir}")
            continue
        for name in sorted(os.listdir(class_dir)):
            if name.lower().endswith(VALID_IMAGE_EXT):
                paths.append(os.path.join(class_dir, name))
                labels.append(int(class_to_idx[class_name]))

    if not paths:
        raise RuntimeError(f"数据目录中没有可用图片: {data_dir}")

    if num_samples is not None and num_samples < len(paths):
        rng = np.random.RandomState(seed if seed is not None else 0)
        chosen = rng.choice(len(paths), size=num_samples, replace=False)
        paths = [paths[i] for i in chosen]
        labels = [labels[i] for i in chosen]

    return paths, labels


# ============================ 数据管道构建 ============================
def create_dataset(data_dir, batch_size=32, training=True,
                   input_size=INPUT_SIZE, num_parallel_workers=4,
                   shuffle=None, num_samples=None, seed=None,
                   class_indexing=None, strict=True, return_paths=False):
    """构建 tf.data 数据管道。

    Args:
        data_dir:             数据目录 (其下为各类别子文件夹)。
        batch_size:           批大小。
        training:             True 为训练模式 (启用数据增强与打乱);
                              False 为评估模式 (确定性预处理)。
        input_size:           输入图像尺寸, 默认 224。
        num_parallel_workers: map 并行解码数; <=0 时使用 AUTOTUNE。
        shuffle:              是否打乱; None 表示由 training 决定。
        num_samples:          仅取指定数量的样本 (调试用), None 表示全部。
        seed:                 打乱与子采样的随机种子。
        class_indexing:       {类别名: 索引}; 评估时必须传入训练集的映射,
                              保证标签编号与训练时一致。
        strict:               类别集合不一致时是否直接报错。
        return_paths:         True 时每个元素为 (图像, 标签, 路径), 供结果分析使用。

    Returns:
        tf.data.Dataset: 元素为 (images, labels) 或 (images, labels, paths)。
    """
    class_to_idx = class_indexing if class_indexing is not None \
        else get_class_to_idx(data_dir)
    paths, labels = _collect_samples(data_dir, class_to_idx,
                                     num_samples=num_samples, seed=seed,
                                     strict=strict)
    if shuffle is None:
        shuffle = training
    if num_parallel_workers is None or num_parallel_workers <= 0:
        num_parallel_calls = tf.data.experimental.AUTOTUNE
    else:
        num_parallel_calls = int(num_parallel_workers)

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, np.asarray(labels, dtype=np.int32)))
    if shuffle and len(paths) > 1:
        buffer_size = min(len(paths), 10000)
        ds = ds.shuffle(buffer_size=buffer_size, seed=seed,
                        reshuffle_each_iteration=True)

    def _map_fn(path, label):
        image = preprocess_image(decode_image(path), training=training,
                                 input_size=input_size)
        if return_paths:
            return image, label, path
        return image, label

    ds = ds.map(_map_fn, num_parallel_calls=num_parallel_calls)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.experimental.AUTOTUNE)
    return ds


def dataset_size(dataset):
    """返回 tf.data.Dataset 的 batch 数量 (无法静态推断时返回 -1)。"""
    return int(tf.data.experimental.cardinality(dataset).numpy())


# ============================ 自检入口 ============================
if __name__ == "__main__":
    """直接运行本文件可自检数据管道: python dataset.py"""
    from config import DATA_DIR

    class_to_idx = get_class_to_idx(os.path.join(DATA_DIR, "train"))
    print(f"[dataset] 训练集类别数: {len(class_to_idx)}")

    for split in ("train", "val", "test"):
        split_dir = os.path.join(DATA_DIR, split)
        if not os.path.isdir(split_dir):
            print(f"[dataset] 跳过不存在的子集: {split_dir}")
            continue
        ds = create_dataset(split_dir, batch_size=8, training=(split == "train"),
                            class_indexing=class_to_idx, seed=42)
        images, labels = next(iter(ds))
        print(f"[dataset] {split}: {dataset_size(ds)} 个 batch | "
              f"每批图像 {images.shape} {images.dtype} | "
              f"标签 {labels.shape} {labels.dtype}")
        assert images.shape[-1] == 3 and images.shape[1] == INPUT_SIZE
    print("[dataset] 自检通过")
