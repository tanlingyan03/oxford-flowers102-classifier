# -*- coding: utf-8 -*-
"""
评估入口模块 —— 基于 TensorFlow 2.2 + Keras + scikit-learn 的花卉识别系统
========================================================================

职责:
    1. 加载训练保存的 .h5 模型;
    2. 在 val / test 数据集上计算损失、Top1 / Top5 准确率;
    3. 用 scikit-learn 输出准确率、分类报告 (precision/recall/F1) 与混淆矩阵;
    4. 可选生成混淆矩阵图 (--confusion)。

使用方法:
    python eval.py                                    # 评估 test 集 (最佳权重)
    python eval.py --split val                        # 评估 val 集
    python eval.py --ckpt checkpoints/resnet18_c102_flowers_best.h5 --confusion

【指标说明】
    - accuracy_score / classification_report / confusion_matrix: scikit-learn;
    - Top-5 准确率: 对每个 batch 的 logits 排序后统计 (NumPy 实现);
    - 损失: model.evaluate 返回的 SparseCategoricalCrossentropy。
"""

import argparse
import json
import os

import numpy as np
import tensorflow as tf

import config as C
from config import Config, init_env
from dataset import (check_dataset_dir, create_dataset, dataset_size,
                     get_class_to_idx, verify_class_consistency)
from utils import (check_ckpt_num_classes, compute_confusion_matrix,
                   get_logger, load_flower_names, load_index_to_class,
                   plot_confusion_matrix, set_seed)


# ============================ 参数解析 ============================
def parse_eval_args():
    """解析评估专用参数 (与训练参数解耦, 避免 sys.argv 冲突)。"""
    parser = argparse.ArgumentParser(
        description="基于 TensorFlow 2.2 + Keras ResNet 的花卉识别 —— 模型评估")
    parser.add_argument("--model", type=str, default=C.MODEL_NAME,
                        choices=["resnet18", "resnet34", "resnet50"],
                        help="模型类型（必须与训练时一致）")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="待评估的 .h5 权重路径 "
                             "(默认 checkpoints/{model}_c{num_classes}_flowers_best.h5)")
    parser.add_argument("--split", type=str, choices=["val", "test"],
                        default="test", help="评估所用数据集子集")
    parser.add_argument("--data-dir", type=str, default=C.DATA_DIR,
                        help="数据集根目录 (其下应有 train/val/test)")
    parser.add_argument("--batch-size", type=int, default=C.BATCH_SIZE,
                        help="评估批大小")
    parser.add_argument("--top-k", type=int, default=C.TOP_K,
                        help="Top-K 准确率中的 K")
    parser.add_argument("--confusion", action="store_true",
                        help="是否生成混淆矩阵图 (102 类较多, 建议按需开启)")
    return parser.parse_args()


def build_cfg(eval_args):
    """手动构造 Config (见 config.Config 文档: eval/predict 手动传入 Namespace)。"""
    args = argparse.Namespace(
        data_dir=eval_args.data_dir,
        model=eval_args.model,
        num_classes=C.NUM_CLASSES,
        batch_size=eval_args.batch_size,
        epochs=C.EPOCHS,
        lr=C.LEARNING_RATE,
        optimizer=C.OPTIMIZER,
        lr_scheduler=C.LR_SCHEDULER,
        device=C.DEVICE_TARGET,
        seed=C.SEED,
        top_k=eval_args.top_k,
        pretrained=None,
    )
    return Config(args)


# ============================ 模型加载 ============================
def load_model(ckpt_path, cfg, logger=None):
    """加载完整 Keras 模型并重新编译 (便于计算 test loss)。

    Raises:
        FileNotFoundError: 权重文件不存在。
        ValueError:        分类头类别数不匹配。
    """
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"权重不存在: {ckpt_path}\n"
            f"请先运行 train.py 完成训练, 或用 --ckpt 指定权重路径。")

    check_ckpt_num_classes(ckpt_path, cfg.num_classes, logger)
    model = tf.keras.models.load_model(ckpt_path, compile=False)

    output_units = int(model.output_shape[-1])
    if output_units != cfg.num_classes:
        raise ValueError(
            f"模型输出维度为 {output_units}, 与 NUM_CLASSES={cfg.num_classes} "
            f"不一致: {ckpt_path}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    return model


# ============================ 评估核心 ============================
def collect_predictions(model, dataset, top_k=5):
    """在数据集上前向推理, 返回逐样本标签、预测与 Top-K 命中统计。

    Returns:
        tuple: (y_true, y_pred, topk_acc)
            y_true / y_pred: np.ndarray, 真实标签与 Top1 预测;
            topk_acc: float, Top-K 准确率。
    """
    y_true_all, y_pred_all = [], []
    topk_hits, total = 0, 0
    for images, labels in dataset:
        logits = model(images, training=False).numpy()
        labels_np = labels.numpy().astype(np.int64)
        preds = np.argmax(logits, axis=1)
        k = min(top_k, logits.shape[1])
        topk = np.argsort(-logits, axis=1)[:, :k]
        topk_hits += int(np.sum([t in row for t, row in
                                 zip(labels_np, topk)]))
        total += len(labels_np)
        y_true_all.append(labels_np)
        y_pred_all.append(preds)
    if total == 0:
        raise RuntimeError("评估集为空, 请检查数据目录。")
    return (np.concatenate(y_true_all), np.concatenate(y_pred_all),
            topk_hits / total)


# ============================ 主流程 ============================
def main():
    eval_args = parse_eval_args()
    cfg = build_cfg(eval_args)

    # ---------- 1. 环境与日志 ----------
    init_env(cfg)
    set_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)
    logger = get_logger("eval", os.path.join(cfg.output_dir, "eval.log"))

    # 未指定 --ckpt 时, 按 "模型名_类别数" 推导默认最佳权重路径,
    # 与 train.py 的命名保持一致 (如 resnet18_c102_flowers_best.h5)
    if eval_args.ckpt is None:
        eval_args.ckpt = C.best_ckpt_path(eval_args.model, cfg.num_classes,
                                          cfg.ckpt_dir)
    logger.info(f"评估权重: {os.path.abspath(eval_args.ckpt)}")
    logger.info(f"评估子集: {eval_args.split} | 模型: {cfg.model_name} | "
                f"类别数: {cfg.num_classes}")

    # ---------- 2. 数据管道 ----------
    # 硬性校验: 被评估子集的类别集合必须与训练集一致, 且通过训练集的
    # class_indexing 映射编号, 否则标签语义错位会让准确率失去意义
    verify_class_consistency(cfg.train_dir, [cfg.val_dir, cfg.test_dir],
                             strict=True)
    class_to_idx = get_class_to_idx(cfg.train_dir)
    if len(class_to_idx) != cfg.num_classes:
        raise ValueError(
            f"训练集类别数为 {len(class_to_idx)}, 与 NUM_CLASSES="
            f"{cfg.num_classes} 不一致, 请重新划分数据集或调整配置。")
    data_dir = cfg.val_dir if eval_args.split == "val" else cfg.test_dir
    dataset = create_dataset(data_dir, batch_size=cfg.batch_size,
                             training=False, input_size=cfg.input_size,
                             num_parallel_workers=cfg.num_parallel_workers,
                             class_indexing=class_to_idx, strict=True)
    logger.info(f"评估数据: {os.path.abspath(data_dir)} | "
                f"{dataset_size(dataset)} 个 batch")

    # ---------- 3. 加载模型并评估 ----------
    model = load_model(eval_args.ckpt, cfg, logger)
    test_loss, keras_acc = model.evaluate(dataset, verbose=0)
    y_true, y_pred, topk_acc = collect_predictions(model, dataset,
                                                   top_k=eval_args.top_k)

    # ---------- 4. scikit-learn 指标 ----------
    from sklearn.metrics import accuracy_score, classification_report

    top1 = accuracy_score(y_true, y_pred)
    # 报告标签改为中文花名 (映射: class_indices.json + flower_names.json);
    # 花名缺失时回退为类别编号, 并保留原索引信息; 顺序仍与类别索引 0..N-1 一致
    idx_to_class = load_index_to_class(cfg.class_indices_path)
    flower_names = load_flower_names(
        os.path.join(C.BASE_DIR, "flower_names.json"))
    target_names = []
    for i in range(len(class_to_idx)):
        cls_name = idx_to_class.get(i, f"class_{i:03d}")
        target_names.append(
            flower_names.get(cls_name, f"{cls_name} (索引 {i})"))
    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_to_idx))),
        target_names=target_names, digits=4, zero_division=0)
    logger.info(f"评估完成: 样本数={len(y_true)} | loss={test_loss:.4f} | "
                f"Top1={top1:.4f} | Top{cfg.top_k}={topk_acc:.4f} | "
                f"Keras accuracy={keras_acc:.4f}")
    logger.info("分类报告 (scikit-learn):\n" + report)

    report_path = os.path.join(cfg.output_dir,
                               f"classification_report_{eval_args.split}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"split: {eval_args.split}\n")
        f.write(f"checkpoint: {os.path.abspath(eval_args.ckpt)}\n")
        f.write(f"samples: {len(y_true)}\n")
        f.write(f"loss: {test_loss:.6f}\n")
        f.write(f"top1_accuracy: {top1:.6f}\n")
        f.write(f"top{cfg.top_k}_accuracy: {topk_acc:.6f}\n\n")
        f.write(report + "\n")
    logger.info(f"分类报告已保存: {os.path.abspath(report_path)}")

    # ---------- 5. 混淆矩阵 (scikit-learn 计算) ----------
    num_classes = len(class_to_idx)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    cm_path = os.path.join(cfg.output_dir,
                           f"confusion_matrix_{eval_args.split}.npy")
    np.save(cm_path, cm)
    logger.info(f"混淆矩阵已保存: {os.path.abspath(cm_path)}")

    if eval_args.confusion:
        # 类别顺序必须与训练时一致: 优先用训练保存的 class_indices.json
        if os.path.exists(cfg.class_indices_path):
            idx_to_name = load_index_to_class(cfg.class_indices_path)
            class_names = [idx_to_name[i] for i in range(len(idx_to_name))]
        else:
            logger.warning("未找到 class_indices.json, 使用 train 目录类别名。")
            class_names = sorted(check_dataset_dir(cfg.train_dir))
        # 文件名带 split, 避免 val / test 两次评估互相覆盖混淆矩阵图
        plot_confusion_matrix(cm, class_names,
                              os.path.join(cfg.output_dir,
                                           f"confusion_matrix_{eval_args.split}.png"))
    # 兼容旧文档/脚本引用的固定名: 仅当评估 test 集时更新 confusion_matrix.png
    if eval_args.confusion and eval_args.split == "test":
        plot_confusion_matrix(cm, class_names,
                              os.path.join(cfg.output_dir,
                                           "confusion_matrix.png"))

    # ---------- 6. 指标汇总 json (便于报告与 notebook 引用) ----------
    metrics_path = os.path.join(cfg.output_dir,
                                f"eval_metrics_{eval_args.split}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({
            "split": eval_args.split,
            "checkpoint": os.path.abspath(eval_args.ckpt),
            "samples": int(len(y_true)),
            "loss": round(float(test_loss), 6),
            "top1_accuracy": round(float(top1), 6),
            f"top{cfg.top_k}_accuracy": round(float(topk_acc), 6),
            "keras_accuracy": round(float(keras_acc), 6),
        }, f, ensure_ascii=False, indent=2)
    logger.info(f"指标汇总已保存: {os.path.abspath(metrics_path)}")


if __name__ == "__main__":
    main()
