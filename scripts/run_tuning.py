# -*- coding: utf-8 -*-
"""超参对比实验: 4 组配置各训练 3 轮, 产物只写 outputs/tuning/<config>/。

【重要】本脚本不读写 checkpoints/, 权重仅保存在各组目录内,
不会覆盖正式训练产物 checkpoints/resnet18_c102_flowers_best.h5。

【用法】
    python scripts/run_tuning.py --config base
    python scripts/run_tuning.py --config lr_low
    python scripts/run_tuning.py --config lr_high
    python scripts/run_tuning.py --config sgd
    python scripts/run_tuning.py --summary      # 生成 comparison.md / comparison.csv
"""
import argparse
import json
import math
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks, losses, metrics

import config as C
from config import Config, init_env
from dataset import (create_dataset, dataset_size, get_class_to_idx,
                     verify_class_consistency)
from model import build_model
from train import (EpochLogCallback, build_lr_schedule, build_optimizer)
from utils import get_logger, plot_loss_acc, set_seed

TUNING_ROOT = os.path.join(C.OUTPUT_DIR, "tuning")

CONFIGS = {
    "base": {"desc": "Adam lr=0.001", "optimizer": "adam", "lr": 1e-3},
    "lr_low": {"desc": "Adam lr=0.0001", "optimizer": "adam", "lr": 1e-4},
    "lr_high": {"desc": "Adam lr=0.003", "optimizer": "adam", "lr": 3e-3},
    "sgd": {"desc": "SGD momentum=0.9 lr=0.01", "optimizer": "momentum",
            "lr": 1e-2},
}
ORDER = ["base", "lr_low", "lr_high", "sgd"]


class TuningMonitor(callbacks.Callback):
    """记录单轮耗时, 并在明显发散时提前终止。"""

    def __init__(self, logger):
        super(TuningMonitor, self).__init__()
        self.logger = logger
        self.epoch_seconds = []
        self.divergent = False
        self._t0 = None

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        dt = time.time() - self._t0 if self._t0 else 0.0
        self.epoch_seconds.append(round(dt, 1))
        loss = logs.get("loss")
        val_acc = logs.get("val_accuracy")
        self.logger.info(
            f"Epoch {epoch + 1} | loss={loss} | val_acc={val_acc} | "
            f"lr={float(tf.keras.backend.get_value(self.model.optimizer.lr)):.2e} | "
            f"{dt:.1f}s")
        if loss is None or not math.isfinite(float(loss)):
            self.divergent = True
            self.model.stop_training = True
            self.logger.warning("检测到 loss 非有限值, 提前终止该配置。")
        elif loss > 20.0:
            self.divergent = True
            self.model.stop_training = True
            self.logger.warning("检测到 loss 暴涨 (>20), 提前终止该配置。")
        elif epoch >= 1 and val_acc is not None and val_acc < 0.02:
            self.divergent = True
            self.model.stop_training = True
            self.logger.warning("val_acc 仍接近随机水平, 提前终止该配置。")


def eval_on_val(model, val_ds):
    """返回 (loss, top1, top5, samples)。"""
    loss, keras_acc = model.evaluate(val_ds, verbose=0)
    hits, total = 0, 0
    for images, labels in val_ds:
        logits = model(images, training=False).numpy()
        y = labels.numpy().astype(np.int64)
        top5 = np.argsort(-logits, axis=1)[:, :5]
        hits += int(np.sum([t in row for t, row in zip(y, top5)]))
        total += len(y)
    return float(loss), float(keras_acc), hits / total, total


def run_one(name, epochs):
    meta = CONFIGS[name]
    run_dir = os.path.join(TUNING_ROOT, name)
    os.makedirs(run_dir, exist_ok=True)
    logger = get_logger(f"tuning_{name}",
                        os.path.join(run_dir, "train.log"))
    logger.info(f"配置: {name} | {meta['desc']} | epochs={epochs} | "
                f"batch=32 | input=224 | data={C.DATA_DIR}")

    args = argparse.Namespace(
        data_dir=C.DATA_DIR, model="resnet18", num_classes=C.NUM_CLASSES,
        batch_size=C.BATCH_SIZE, epochs=epochs, lr=meta["lr"],
        optimizer=meta["optimizer"],
        lr_scheduler=C.LR_SCHEDULER,   # 与正式训练一致: cosine
        device=C.DEVICE_TARGET, seed=C.SEED, top_k=C.TOP_K, pretrained=None)
    cfg = Config(args)
    init_env(cfg)
    set_seed(cfg.seed)

    verify_class_consistency(cfg.train_dir, [cfg.val_dir, cfg.test_dir],
                             strict=True)
    class_to_idx = get_class_to_idx(cfg.train_dir)
    train_ds = create_dataset(
        cfg.train_dir, batch_size=cfg.batch_size, training=True,
        input_size=cfg.input_size,
        num_parallel_workers=cfg.num_parallel_workers,
        seed=cfg.seed, class_indexing=class_to_idx, strict=True)
    val_ds = create_dataset(
        cfg.val_dir, batch_size=cfg.batch_size, training=False,
        input_size=cfg.input_size,
        num_parallel_workers=cfg.num_parallel_workers,
        class_indexing=class_to_idx, strict=True)
    steps = dataset_size(train_ds)
    val_steps = dataset_size(val_ds)

    model = build_model(cfg.model_name, cfg.num_classes, cfg.input_size)
    lr_schedule = build_lr_schedule(cfg)
    optimizer = build_optimizer(cfg, lr_schedule)
    model.compile(
        optimizer=optimizer,
        loss=losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[metrics.SparseCategoricalAccuracy(name="accuracy")])
    logger.info(f"训练集 {steps} batch | 验证集 {val_steps} batch | "
                f"参数量 {model.count_params():,}")

    monitor = TuningMonitor(logger)
    cbs = [
        monitor,
        callbacks.ModelCheckpoint(
            filepath=os.path.join(run_dir, "best.h5"),
            monitor="val_accuracy", save_best_only=True, verbose=1),
        callbacks.CSVLogger(os.path.join(run_dir, "train_log.csv"),
                            separator=",", append=False),
        EpochLogCallback(logger),
    ]
    if lr_schedule is not None:
        cbs.append(callbacks.LearningRateScheduler(lr_schedule, verbose=0))

    t_start = time.time()
    history = model.fit(
        train_ds, epochs=epochs, steps_per_epoch=steps,
        validation_data=val_ds, validation_steps=val_steps,
        callbacks=cbs, verbose=2)
    total_s = time.time() - t_start

    hist = history.history
    epochs_run = len(hist.get("loss", []))
    plot_loss_acc(list(range(1, epochs_run + 1)), hist["loss"],
                  hist.get("accuracy", hist["loss"]), run_dir,
                  val_losses=hist.get("val_loss"),
                  val_accs=hist.get("val_accuracy"))

    # 用该组最佳权重在 val 上最终评估 (不碰 checkpoints/)
    best_path = os.path.join(run_dir, "best.h5")
    best_model = tf.keras.models.load_model(best_path, compile=False)
    best_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    val_loss, val_top1, val_top5, n_samples = eval_on_val(best_model, val_ds)

    record = {
        "config": name,
        "desc": meta["desc"],
        "optimizer": meta["optimizer"],
        "lr": meta["lr"],
        "epochs_planned": epochs,
        "epochs_run": epochs_run,
        "stopped_early": epochs_run < epochs,
        "divergent": bool(monitor.divergent),
        "epoch_seconds": monitor.epoch_seconds,
        "total_seconds": round(total_s, 1),
        "val": {"samples": int(n_samples), "loss": round(val_loss, 6),
                "top1": round(val_top1, 6), "top5": round(val_top5, 6)},
        "best_ckpt": os.path.abspath(best_path),
    }
    with open(os.path.join(run_dir, "val_metrics.json"), "w",
              encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    with open(os.path.join(run_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)

    logger.info(f"完成 {name}: epochs_run={epochs_run} | "
                f"val_top1={val_top1:.4f} | val_top5={val_top5:.4f} | "
                f"val_loss={val_loss:.4f} | 总耗时 {total_s:.0f}s | "
                f"发散={record['divergent']}")


def read_per_epoch(name):
    import csv
    path = os.path.join(TUNING_ROOT, name, "train_log.csv")
    rows = []
    if os.path.isfile(path):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    return rows


def write_summary():
    names = [n for n in ORDER if os.path.isfile(
        os.path.join(TUNING_ROOT, n, "run.json"))]
    lines = ["# 超参对比实验 (每组 3 轮, ResNet18, 224, batch 32)",
             "",
             "| 配置 | 优化器 | lr | 第1轮 val_top1 | 第2轮 val_top1 | "
             "第3轮 val_top1 | 最终 val Top1 | 最终 val Top5 | val_loss | "
             "平均单轮耗时(s) | 是否发散 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    csv_rows = [["config", "desc", "optimizer", "lr", "val_top1_epoch1",
                 "val_top1_epoch2", "val_top1_epoch3", "val_top1",
                 "val_top5", "val_loss", "avg_epoch_seconds", "divergent"]]
    for name in names:
        with open(os.path.join(TUNING_ROOT, name, "run.json"),
                  encoding="utf-8") as f:
            r = json.load(f)
        rows = read_per_epoch(name)
        tops = [f"{float(x['val_accuracy']):.4f}" if x.get("val_accuracy")
                else "-" for x in rows]
        tops += ["-"] * (3 - len(tops))
        avg_s = (f"{sum(r['epoch_seconds']) / len(r['epoch_seconds']):.1f}"
                 if r["epoch_seconds"] else "-")
        lines.append(
            f"| {name} | {r['optimizer']} | {r['lr']:g} | {tops[0]} | "
            f"{tops[1]} | {tops[2]} | {r['val']['top1']:.4f} | "
            f"{r['val']['top5']:.4f} | {r['val']['loss']:.4f} | {avg_s} | "
            f"{'是' if r['divergent'] else '否'} |")
        csv_rows.append([name, r["desc"], r["optimizer"], r["lr"],
                         tops[0], tops[1], tops[2], r["val"]["top1"],
                         r["val"]["top5"], r["val"]["loss"], avg_s,
                         "yes" if r["divergent"] else "no"])

    with open(os.path.join(TUNING_ROOT, "comparison.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(TUNING_ROOT, "comparison.csv"), "w",
              encoding="utf-8", newline="") as f:
        import csv
        csv.writer(f).writerows(csv_rows)
    print("\n".join(lines))
    print(f"\n已写入: {os.path.join(TUNING_ROOT, 'comparison.md')}")


def main():
    ap = argparse.ArgumentParser(description="超参对比实验")
    ap.add_argument("--config", choices=ORDER, help="只跑指定配置")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--summary", action="store_true", help="生成汇总对比表")
    a = ap.parse_args()
    if a.summary:
        write_summary()
        return
    if not a.config:
        ap.error("需要 --config 或 --summary")
    run_one(a.config, a.epochs)


if __name__ == "__main__":
    main()
