# -*- coding: utf-8 -*-
"""
训练入口模块 —— 基于 TensorFlow 2.2 + Keras 的花卉识别系统
=========================================================

职责:
    1. 初始化运行环境 (init_env) 与全局随机种子;
    2. 构建 train / val 数据管道, 保存 class_indices.json;
    3. 构建 ResNet 网络 (可选加载初始权重);
    4. 交叉熵损失 + Adam/SGD + 余弦退火/StepLR 学习率;
    5. model.fit 训练, ModelCheckpoint 保存验证集最优权重;
    6. 每个 epoch 输出训练 / 验证的 loss 与 accuracy (CSVLogger 落盘);
    7. 训练结束绘制 Loss / Accuracy 曲线 (训练集 + 验证集)。

使用方法:
    python train.py                                   # 默认配置 (data_v2, 30 epochs)
    python train.py --model resnet18 --epochs 5       # 快速跑通流程
    python train.py --data-dir D:/data --batch-size 16

【TensorFlow 2.2 API 说明】
    - 损失: SparseCategoricalCrossentropy(from_logits=True), 标签为 int32;
    - 指标: SparseCategoricalAccuracy(name="accuracy");
    - 回调: ModelCheckpoint / CSVLogger / LearningRateScheduler 均来自
      tf.keras.callbacks (2.2 完全支持);
    - 权重: 保存完整 Keras 模型为 .h5, 评估/推理时可直接 load_model。
"""

import math
import os
import time

import tensorflow as tf
from tensorflow.keras import callbacks, losses, metrics, optimizers

from config import get_config, init_env
from dataset import (create_dataset, dataset_size, get_class_to_idx,
                     verify_class_consistency)
from model import build_model
from utils import get_logger, plot_loss_acc, save_class_indices, set_seed


# ============================ 学习率调度 ============================
def build_lr_schedule(cfg):
    """按配置构建学习率调度函数 (LearningRateScheduler 使用, epoch 从 0 开始)。

    cosine: 余弦退火 (lr -> min_lr); step: 每 step_size 个 epoch 衰减 gamma 倍;
    none:   固定学习率 (返回 None)。
    """
    if cfg.lr_scheduler == "cosine":
        total = max(1, cfg.epochs - 1)

        def cosine_schedule(epoch, lr=None):
            t = min(epoch, total) / total
            return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (
                1 + math.cos(math.pi * t))

        return cosine_schedule

    if cfg.lr_scheduler == "step":
        def step_schedule(epoch, lr=None):
            return cfg.lr * (cfg.gamma ** (epoch // cfg.step_size))

        return step_schedule

    return None  # none: 固定学习率


def build_optimizer(cfg, lr_schedule):
    """按配置构建优化器 (权重衰减已由模型内的 L2 正则实现)。"""
    initial_lr = lr_schedule(0, cfg.lr) if lr_schedule else cfg.lr
    if cfg.optimizer == "momentum":
        return optimizers.SGD(learning_rate=initial_lr,
                              momentum=cfg.momentum, nesterov=False)
    if cfg.optimizer == "adam":
        return optimizers.Adam(learning_rate=initial_lr)
    raise ValueError(f"未知优化器: {cfg.optimizer}, 可选: momentum / adam")


# ============================ 自定义回调 ============================
class EpochLogCallback(callbacks.Callback):
    """把每个 epoch 的 loss / accuracy / 学习率写入日志文件。"""

    def __init__(self, logger):
        super(EpochLogCallback, self).__init__()
        self.logger = logger
        self._epoch_start = None

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_start = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        lr = float(tf.keras.backend.get_value(self.model.optimizer.lr))
        elapsed = time.time() - self._epoch_start if self._epoch_start else 0
        self.logger.info(
            f"Epoch {epoch + 1}/{self.params.get('epochs', '?')} | "
            f"loss={logs.get('loss', float('nan')):.4f} | "
            f"acc={logs.get('accuracy', float('nan')):.4f} | "
            f"val_loss={logs.get('val_loss', float('nan')):.4f} | "
            f"val_acc={logs.get('val_accuracy', float('nan')):.4f} | "
            f"lr={lr:.2e} | {elapsed:.1f}s")


# ============================ 预训练权重 ============================
def load_pretrained(model, weights_path, logger):
    """加载初始权重 (可选), 便于在小数据集上微调。"""
    if not weights_path:
        logger.info("未指定初始权重, 将从零开始训练。")
        return
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"初始权重不存在: {weights_path}")
    model.load_weights(weights_path)
    logger.info(f"初始权重加载成功: {weights_path}")


# ============================ 主流程 ============================
def main():
    cfg = get_config()

    # ---------- 1. 环境与日志 ----------
    init_env(cfg)                                  # 设备配置 + 随机种子
    set_seed(cfg.seed)                             # 额外固定 random / numpy
    os.makedirs(cfg.ckpt_dir, exist_ok=True)       # 先建目录再落盘
    os.makedirs(cfg.output_dir, exist_ok=True)
    # ---------- 每次训练使用独立目录, 禁止覆盖/混入历史记录 ----------
    # 目录名含时间戳与关键超参, 便于区分不同 run (如 20261107_220000_resnet18_e25_lr0.001)
    run_dir = os.path.join(
        cfg.output_dir, "runs",
        f"{time.strftime('%Y%m%d_%H%M%S')}_{cfg.model_name}"
        f"_e{cfg.epochs}_lr{cfg.lr:g}")
    os.makedirs(run_dir, exist_ok=True)
    logger = get_logger("train", os.path.join(run_dir, "train.log"))
    logger.info(f"本次运行目录: {os.path.abspath(run_dir)}")
    logger.info(f"模型: {cfg.model_name} | 类别数: {cfg.num_classes} | "
                f"batch_size: {cfg.batch_size} | epochs: {cfg.epochs} | "
                f"lr: {cfg.lr} | optimizer: {cfg.optimizer} | "
                f"lr_scheduler: {cfg.lr_scheduler} | device: {cfg.device_target}")

    # ---------- 2. 数据管道 ----------
    # 硬性校验: train/val/test 三个子集的类别集合必须完全一致且等于 NUM_CLASSES,
    # 否则标签语义错位, 验证集准确率完全失真。
    verify_class_consistency(cfg.train_dir, [cfg.val_dir, cfg.test_dir],
                             strict=True)
    class_to_idx = get_class_to_idx(cfg.train_dir)
    if len(class_to_idx) != cfg.num_classes:
        raise ValueError(
            f"训练集类别数为 {len(class_to_idx)}, 与配置 NUM_CLASSES="
            f"{cfg.num_classes} 不一致。\n"
            f"请先运行 `python scripts/resplit_dataset.py` 重新划分数据集, "
            f"或用 --num-classes 指定与数据匹配的类别数。")
    save_class_indices(class_to_idx, cfg.class_indices_path)

    train_ds = create_dataset(
        cfg.train_dir, batch_size=cfg.batch_size, training=True,
        input_size=cfg.input_size,
        num_parallel_workers=cfg.num_parallel_workers,
        seed=cfg.seed, class_indexing=class_to_idx, strict=True)
    # 验证集: 复用训练集的 class_indexing, 保证标签编号完全一致
    val_ds = create_dataset(
        cfg.val_dir, batch_size=cfg.batch_size, training=False,
        input_size=cfg.input_size,
        num_parallel_workers=cfg.num_parallel_workers,
        class_indexing=class_to_idx, strict=True)
    steps_per_epoch = dataset_size(train_ds)
    val_steps = dataset_size(val_ds)
    logger.info(f"训练集: {steps_per_epoch} 个 batch | "
                f"验证集: {val_steps} 个 batch | 类别数: {len(class_to_idx)}")
    if steps_per_epoch <= 0:
        raise RuntimeError("训练集为空或样本数不足一个 batch, 请检查数据目录。")

    # ---------- 3. 网络与权重 ----------
    model = build_model(cfg.model_name, cfg.num_classes, cfg.input_size)
    load_pretrained(model, cfg.pretrained_ckpt, logger)

    # ---------- 4. 损失 / 学习率 / 优化器 ----------
    lr_schedule = build_lr_schedule(cfg)
    optimizer = build_optimizer(cfg, lr_schedule)
    model.compile(
        optimizer=optimizer,
        loss=losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[metrics.SparseCategoricalAccuracy(name="accuracy")])
    logger.info(f"模型参数量: {model.count_params():,}")

    # ---------- 5. 回调 ----------
    # 权重文件名带类别数 (如 resnet18_c102_flowers_best.h5),
    # 避免历史目录里不同类别数的权重混在一起、加载时静默错配
    ckpt_callbacks = [
        callbacks.ModelCheckpoint(
            filepath=cfg.best_ckpt, monitor="val_accuracy",
            save_best_only=True, verbose=1),
        # 每轮覆盖保存最新权重, 便于与最优权重对比
        callbacks.ModelCheckpoint(
            filepath=cfg.last_ckpt, monitor="val_accuracy",
            save_best_only=False, verbose=0),
        # 早停: 连续 patience 轮验证集准确率无提升则停止, 并恢复最佳权重
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, mode="max",
            restore_best_weights=True, verbose=1),
    ]

    log_callbacks = [
        callbacks.CSVLogger(os.path.join(run_dir, "train_log.csv"),
                            separator=",", append=False),
        EpochLogCallback(logger),
    ]
    if lr_schedule is not None:
        log_callbacks.append(
            callbacks.LearningRateScheduler(lr_schedule, verbose=0))

    # ---------- 6. 训练 ----------
    logger.info(f"开始训练, 共 {cfg.epochs} 个 epoch ...")
    history = model.fit(
        train_ds,
        epochs=cfg.epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        validation_steps=val_steps,
        callbacks=ckpt_callbacks + log_callbacks,
        verbose=2)

    # ---------- 7. 收尾: 曲线图与汇总 ----------
    hist = history.history
    epochs = list(range(1, len(hist.get("loss", [])) + 1))
    if hist.get("loss"):
        plot_loss_acc(epochs, hist["loss"],
                      hist.get("accuracy", hist["loss"]),
                      run_dir,
                      val_losses=hist.get("val_loss"),
                      val_accs=hist.get("val_accuracy"))
    else:
        logger.warning("训练记录为空, 跳过曲线绘制")

    best_val_acc = max(hist.get("val_accuracy", [0.0]))
    logger.info(f"训练结束! 最佳验证集 Top1 准确率: {best_val_acc:.4f}")
    logger.info(f"最佳权重: {os.path.abspath(cfg.best_ckpt)}")
    logger.info(f"最后一轮权重: {os.path.abspath(cfg.last_ckpt)}")
    logger.info(f"训练日志: {os.path.abspath(os.path.join(run_dir, 'train.log'))}")
    logger.info(f"训练曲线与 CSV: {os.path.abspath(run_dir)}")


if __name__ == "__main__":
    main()
