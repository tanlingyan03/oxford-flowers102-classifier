# -*- coding: utf-8 -*-
"""
单图推理模块 —— 基于 TensorFlow 2.2 + Keras 的花卉识别系统
=========================================================

职责:
    1. 加载训练保存的 .h5 模型;
    2. 对单张 (或多张) 图片做预处理与网络前向;
    3. 输出 Top-k 类别名与置信度 (读取 class_indices.json 做索引->类别名映射)。

使用方法:
    python predict.py --image path/to/flower.jpg
    python predict.py --image img1.jpg img2.jpg --top-k 3
    python predict.py --ckpt checkpoints/resnet50_c102_flowers_best.h5 --image img.jpg

说明:
    app.py (Tkinter 界面) 与 find_correct.py 复用本模块的 load_model / predict_image,
    修改这两个函数签名时请同步更新调用方。

【预处理一致性】
    单图预处理直接复用 dataset.preprocess_image_file (tf.data 同一套算子),
    与训练 / 评估时的 "短边缩放 256 -> 中心裁剪 224 -> 归一化" 完全一致。
"""

import argparse
import os

import numpy as np
import tensorflow as tf

import config as C
from config import Config, init_env
from dataset import preprocess_image_file
from utils import (get_logger, load_flower_names, load_index_to_class,
                   topk_probs)


# ============================ 参数解析 ============================
def parse_predict_args():
    """解析推理专用参数。"""
    parser = argparse.ArgumentParser(
        description="基于 TensorFlow 2.2 + Keras ResNet 的花卉识别 —— 单图推理")
    parser.add_argument("--image", type=str, nargs="+", required=True,
                        help="待预测的图片路径 (可传多张)")
    parser.add_argument("--model", type=str, default=C.MODEL_NAME,
                        choices=["resnet18", "resnet34", "resnet50"],
                        help="模型类型（必须与训练时一致）")
    parser.add_argument("--ckpt", type=str, default=None,
                        help=".h5 权重路径 "
                             "(默认 checkpoints/{model}_c{num_classes}_flowers_best.h5)")
    parser.add_argument("--top-k", type=int, default=C.TOP_K,
                        help="输出前 k 个预测结果")
    parser.add_argument("--data-dir", type=str, default=C.DATA_DIR,
                        help="数据集根目录 (仅用于定位路径配置)")
    return parser.parse_args()


def build_cfg(predict_args):
    """手动构造 Config (见 config.Config 文档: eval/predict 手动传入 Namespace)。"""
    args = argparse.Namespace(
        data_dir=predict_args.data_dir,
        model=predict_args.model,
        num_classes=C.NUM_CLASSES,
        batch_size=C.BATCH_SIZE,
        epochs=C.EPOCHS,
        lr=C.LEARNING_RATE,
        optimizer=C.OPTIMIZER,
        lr_scheduler=C.LR_SCHEDULER,
        device=C.DEVICE_TARGET,
        seed=C.SEED,
        top_k=predict_args.top_k,
        pretrained=None,
    )
    return Config(args)


# ============================ 模型加载 ============================
def load_model(cfg, ckpt_path):
    """加载完整 Keras 模型 (推理模式)。

    Raises:
        FileNotFoundError: 权重文件不存在。
        ValueError:        模型输出维度与 class_indices.json 类别数不一致。
    """
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"权重不存在: {ckpt_path}\n"
            f"请先运行 train.py 完成训练, 或用 --ckpt 指定权重路径。")
    model = tf.keras.models.load_model(ckpt_path, compile=False)
    return model


# ============================ 图片预处理 ============================
def preprocess_image(image_path, input_size=C.INPUT_SIZE):
    """单图预处理, 与训练 / 评估时的评估变换严格一致。

    流程: 解码 RGB -> 短边缩放到 256 -> 中心裁剪 input_size -> 归一化。

    Returns:
        np.ndarray: [1, input_size, input_size, 3] float32 (channels_last)。

    Raises:
        FileNotFoundError: 图片不存在。
        ValueError: 非图片文件。
        RuntimeError: 图片解码失败 (损坏文件)。
    """
    return preprocess_image_file(image_path, input_size=input_size,
                                 training=False)


# ============================ 单图推理 ============================
def predict_image(image_path, model, idx_to_class, top_k=5,
                  input_size=C.INPUT_SIZE):
    """对单张图片推理, 返回 Top-k [(类别名, 置信度), ...]。

    Args:
        image_path:  图片路径。
        model:       已加载权重的 Keras 模型。
        idx_to_class: {索引(int): 类别名} 映射。
        top_k:       返回前 k 个结果。
        input_size:  输入尺寸, 默认 224。

    Returns:
        list[tuple[str, float]]: [(类别名, 置信度 0~1), ...] 按置信度降序。
    """
    arr = preprocess_image(image_path, input_size)
    logits = model(arr, training=False).numpy()
    results = topk_probs(logits, top_k=top_k)
    return [(idx_to_class.get(idx, f"类别{idx}"), prob)
            for idx, prob in results]


# ============================ 主流程 ============================
def main():
    predict_args = parse_predict_args()
    # 未指定 --ckpt 时, 按 --model 推导默认最佳权重路径
    if predict_args.ckpt is None:
        # 与 train.py 的保存命名保持一致 (含类别数), 避免误加载不同类别数的旧权重
        predict_args.ckpt = C.best_ckpt_path(
            predict_args.model, C.NUM_CLASSES, C.CKPT_DIR)
    cfg = build_cfg(predict_args)
    init_env(cfg)
    logger = get_logger("predict")                 # 仅控制台输出

    # ---------- 类别映射 (训练生成, 推理必须与训练一致) ----------
    idx_to_class = load_index_to_class(cfg.class_indices_path)
    logger.info(f"类别映射已加载: {os.path.abspath(cfg.class_indices_path)} "
                f"(共 {len(idx_to_class)} 类)")

    # ---------- 花名映射 (class_XXX -> 真实花名, 缺失时自动回退为类别编号) ----------
    flower_names = load_flower_names(
        os.path.join(C.BASE_DIR, "flower_names.json"))

    # ---------- 模型 ----------
    model = load_model(cfg, predict_args.ckpt)
    output_units = int(model.output_shape[-1])
    if output_units != len(idx_to_class):
        raise ValueError(
            f"模型输出维度 {output_units} 与 class_indices.json 的 "
            f"{len(idx_to_class)} 类不一致, 请检查权重与映射文件是否配套。")
    logger.info(f"模型已加载: {predict_args.ckpt} ({cfg.model_name})")

    # ---------- 逐张预测 ----------
    for image_path in predict_args.image:
        try:
            results = predict_image(image_path, model, idx_to_class,
                                    top_k=cfg.top_k)
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            logger.error(f"预测失败: {image_path}\n    {e}")
            continue
        logger.info(f"图片: {image_path} -> 预测结果 (Top-{len(results)}):")
        for rank, (name, prob) in enumerate(results, start=1):
            flower = flower_names.get(name, name)
            logger.info(f"    {rank}. {flower}  {prob * 100:.2f}%")


if __name__ == "__main__":
    main()
