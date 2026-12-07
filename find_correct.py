# -*- coding: utf-8 -*-
"""
高置信度正确样本查找 —— 基于 TensorFlow 2.2 + Keras 的花卉识别系统
=================================================================

职责:
    1. 遍历 data_v2/test 下全部测试图片 (ImageFolder 格式: test/class_XXX/*.jpg);
    2. 加载训练好的 resnet18 .h5 模型, 批量做 Top-1 推理
       (预处理复用 dataset.create_dataset 的评估变换, 与评估 / 推理完全一致);
    3. 筛出 Top-1 预测正确的图片, 按置信度从高到低排序, 取前 20 张;
    4. 输出每张图片的: 图片路径 / 真实类别(含花名) / 预测类别(含花名) / 置信度;
    5. 结果同时打印到控制台并保存到 outputs/correct_samples.txt。

使用方法:
    python find_correct.py
"""

import argparse
import os

import numpy as np

import config as C
from config import Config, init_env
from dataset import create_dataset
from predict import load_model
from utils import (get_logger, load_class_indices, load_flower_names,
                   load_index_to_class, softmax_np)

# 输出正确样本数量上限
TOP_N = 20


def build_cfg():
    """手动构造 Config (固定 resnet18, 见 config.Config 文档)。"""
    args = argparse.Namespace(
        data_dir=C.DATA_DIR,
        model="resnet18",                       # 本脚本固定使用 resnet18
        num_classes=C.NUM_CLASSES,
        batch_size=C.BATCH_SIZE,
        epochs=C.EPOCHS,
        lr=C.LEARNING_RATE,
        optimizer=C.OPTIMIZER,
        lr_scheduler=C.LR_SCHEDULER,
        device=C.DEVICE_TARGET,
        seed=C.SEED,
        top_k=1,                                # 本脚本只关心 Top-1
        pretrained=None,
    )
    return Config(args)


def show_class_name(class_key, flower_names):
    """组装类别展示文本: class_XXX (中文花名); 缺少花名时只显示编号。"""
    flower = flower_names.get(class_key)
    return f"{class_key} ({flower})" if flower else class_key


def collect_correct_samples(split_dir, model, class_to_idx, idx_to_class,
                            batch_size=C.BATCH_SIZE):
    """批量遍历测试目录推理, 返回全部 Top-1 预测正确的样本。

    Args:
        split_dir:     测试集根目录 (其下为 class_XXX 子文件夹)。
        model:         已加载权重的 Keras 模型。
        class_to_idx:  {类别名: 索引(int)} 映射, 用于构建数据集标签。
        idx_to_class:  {索引(int): 类别名} 映射, 用于由预测索引取类别名。

    Returns:
        tuple: (correct_list, total_count)
            correct_list: [(图片路径, 真实类别名, 预测类别名, 置信度), ...]
    """
    dataset = create_dataset(
        split_dir, batch_size=batch_size, training=False,
        input_size=C.INPUT_SIZE, class_indexing=class_to_idx,
        strict=True, return_paths=True)

    correct_list = []
    total_count = 0
    for images, labels, paths in dataset:
        logits = model(images, training=False).numpy()
        probs = softmax_np(logits)
        pred_idx = np.argmax(probs, axis=1)
        conf = probs[np.arange(len(pred_idx)), pred_idx]
        labels_np = labels.numpy()
        for path, true_idx, pred, prob in zip(paths.numpy(), labels_np,
                                              pred_idx, conf):
            path_str = path.decode("utf-8") if isinstance(path, bytes) \
                else str(path)
            total_count += 1
            if int(pred) == int(true_idx):
                correct_list.append((
                    path_str,
                    idx_to_class.get(int(true_idx), f"类别{int(true_idx)}"),
                    idx_to_class.get(int(pred), f"类别{int(pred)}"),
                    float(prob)))
        if total_count % 200 == 0:
            print(f"[find_correct] 已扫描 {total_count} 张, "
                  f"当前正确 {len(correct_list)} 张 ...")

    return correct_list, total_count


def build_report(correct_list, total_count, failed_count, flower_names):
    """构建结果文本 (同时用于控制台打印与写文件)。"""
    lines = []
    lines.append("=" * 70)
    lines.append("resnet18 在 data_v2/test 上的高置信度正确样本 (Top-20)")
    lines.append("=" * 70)
    lines.append(f"扫描图片总数: {total_count}")
    lines.append(f"推理失败数量: {failed_count}")
    lines.append(f"Top-1 正确数量: {len(correct_list)}")
    if total_count > 0:
        lines.append(f"Top-1 准确率: {len(correct_list) / total_count * 100:.2f}%")
    lines.append("-" * 70)

    top_n = sorted(correct_list, key=lambda x: x[3], reverse=True)[:TOP_N]
    if not top_n:
        lines.append("没有找到 Top-1 预测正确的样本。")
    for rank, (img_path, true_name, pred_name, prob) in enumerate(top_n,
                                                                   start=1):
        lines.append(f"{rank:>2}. 图片路径: {img_path}")
        lines.append(f"    真实类别: {show_class_name(true_name, flower_names)}")
        lines.append(f"    预测类别: {show_class_name(pred_name, flower_names)}")
        lines.append(f"    置信度:   {prob * 100:.2f}%")
        lines.append("-" * 70)
    return "\n".join(lines)


def main():
    cfg = build_cfg()
    init_env(cfg)
    logger = get_logger("find_correct")             # 仅控制台输出

    # ---------- 路径检查 ----------
    if not os.path.isdir(cfg.test_dir):
        raise FileNotFoundError(
            f"测试集目录不存在: {cfg.test_dir}\n"
            f"请按 ImageFolder 格式组织: data_v2/test/class_XXX/*.jpg")

    ckpt_path = cfg.best_ckpt
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"权重不存在: {ckpt_path}\n"
            f"请先运行 train.py 完成 resnet18 训练。")

    # ---------- 类别映射 + 花名映射 ----------
    class_to_idx = load_class_indices(cfg.class_indices_path)
    idx_to_class = load_index_to_class(cfg.class_indices_path)
    flower_names = load_flower_names(
        os.path.join(C.BASE_DIR, "flower_names.json"))
    logger.info(f"类别映射已加载 (共 {len(idx_to_class)} 类), "
                f"花名映射 {len(flower_names)} 项")

    # ---------- 模型 ----------
    model = load_model(cfg, ckpt_path)
    if int(model.output_shape[-1]) != len(idx_to_class):
        raise ValueError(
            f"模型输出维度 {int(model.output_shape[-1])} 与 "
            f"class_indices.json 的 {len(idx_to_class)} 类不一致。")
    logger.info(f"模型已加载: {ckpt_path} ({cfg.model_name})")

    # ---------- 批量遍历 test 推理 ----------
    logger.info(f"开始遍历测试集: {cfg.test_dir}")
    correct_list, total_count = collect_correct_samples(
        cfg.test_dir, model, class_to_idx, idx_to_class, cfg.batch_size)

    # ---------- 汇总输出 ----------
    report = build_report(correct_list, total_count, 0, flower_names)
    print(report)

    os.makedirs(cfg.output_dir, exist_ok=True)
    out_path = os.path.join(cfg.output_dir, "correct_samples.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    logger.info(f"结果已保存: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
