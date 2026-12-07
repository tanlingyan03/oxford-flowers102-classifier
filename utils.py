# -*- coding: utf-8 -*-
"""
公共工具模块 —— 基于 TensorFlow 2.2 + Keras 的花卉识别系统
=========================================================

职责:
    1. set_seed: 固定 Python / NumPy / TensorFlow 随机种子 (提升可复现性);
    2. get_logger: 训练日志 (同时输出到控制台与文件, UTF-8 编码);
    3. save_class_indices / load_class_indices:
       class_indices.json 的保存与加载 (类别名 <-> 索引, 推理与 UI 使用);
    4. softmax_np / topk_probs: 推理阶段计算置信度并解析 Top-k;
    5. compute_confusion_matrix / plot_confusion_matrix:
       基于 scikit-learn 的混淆矩阵计算与绘图;
    6. plot_loss_acc: 训练 Loss / Accuracy 曲线绘图;
    7. check_ckpt_num_classes: 校验 .h5 权重的分类头类别数。
"""

import json
import logging
import os
import random

import numpy as np
import matplotlib

matplotlib.use("Agg")  # 无界面后端, 服务器 / 无显示环境下也能正常保存图片
import matplotlib.pyplot as plt


# ============================ 随机种子 ============================
def set_seed(seed):
    """固定 Python / NumPy / TensorFlow 的全局随机种子。

    说明: config.init_env 中已设置一次, 本函数幂等, 便于单独调用。
    """
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)
    print(f"[utils] 随机种子已固定: seed={seed}")


# ============================ 训练日志 ============================
def get_logger(name, log_file=None):
    """创建同时输出到控制台与文件的日志器。

    Args:
        name:     日志器名称 (如 "train" / "eval")。
        log_file: 日志文件路径; None 时只输出到控制台。
                  文件以 UTF-8 编码写入 (Windows 下默认 GBK 会乱码)。

    Returns:
        logging.Logger: 配置好的日志器 (重复调用不会叠加 handler)。
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    # 避免重复调用时 handler 叠加导致日志重复打印
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S")

    # 控制台输出
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    # 文件输出
    if log_file is not None:
        log_dir = os.path.dirname(os.path.abspath(log_file))
        os.makedirs(log_dir, exist_ok=True)            # 先建目录再落盘
        # mode="w": 每次运行写入独立文件 (调用方保证路径唯一), 不追加历史内容
        file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        print(f"[utils] 日志文件: {os.path.abspath(log_file)}")

    return logger


# ============================ 类别映射 (class_indices.json) ============================
def save_class_indices(class_to_idx, path):
    """保存 类别名 -> 索引 映射到 json 文件。

    使用 ensure_ascii=False, 保证中文类别名可读 (而非 \\u 转义)。
    """
    save_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(save_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, ensure_ascii=False, indent=2)
    print(f"[utils] 类别映射已保存: {os.path.abspath(path)} "
          f"(共 {len(class_to_idx)} 类)")


def load_class_indices(path):
    """加载 class_indices.json, 返回 {类别名: 索引} 字典。

    Raises:
        FileNotFoundError: 映射文件不存在 (训练后才会生成)。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"类别映射文件不存在: {path}\n"
            f"请先运行训练 (train.py) 生成该文件, 或检查路径配置。")
    with open(path, "r", encoding="utf-8") as f:
        class_to_idx = json.load(f)
    return class_to_idx


def load_index_to_class(path):
    """加载 class_indices.json 并反转为 {索引(int): 类别名}。"""
    class_to_idx = load_class_indices(path)
    return {int(idx): name for name, idx in class_to_idx.items()}


def load_flower_names(json_path):
    """加载花名映射表 {class_XXX: 花名}。
    文件不存在时返回空字典，调用方需处理 fallback。
    """
    if not os.path.isfile(json_path):
        print(f"[utils] 警告: 花名文件不存在: {json_path}, 将使用类别编号显示")
        return {}
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================ Top-k 解析 ============================
def softmax_np(logits, axis=-1):
    """数值稳定的 softmax (纯 NumPy 实现, 用于推理阶段)。

    Args:
        logits: ndarray, 任意形状 (通常是 [N, num_classes] 或 [num_classes])。
        axis:   归一化的维度。

    Returns:
        ndarray: 与输入同形状的概率分布 (每行/每轴和为 1)。
    """
    logits = np.asarray(logits, dtype=np.float64)
    # 减去最大值防止 exp 溢出
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def topk_probs(logits, top_k=5):
    """对单个样本的 logits 做 softmax 并解析 Top-k。

    Args:
        logits: ndarray / list, 形状 [num_classes] 或 [1, num_classes] 的
                网络输出 (未经 softmax)。
        top_k:  返回前 k 个类别。

    Returns:
        list[tuple[int, float]]: [(类别索引, 置信度), ...] 按置信度降序。
    """
    logits = np.asarray(logits).reshape(-1)        # 统一为一维 [num_classes]
    probs = softmax_np(logits, axis=-1)
    order = np.argsort(probs)[::-1][:top_k]
    return [(int(idx), float(probs[idx])) for idx in order]


# ============================ 混淆矩阵 ============================
def compute_confusion_matrix(y_true, y_pred, num_classes):
    """用 scikit-learn 计算混淆矩阵。

    Args:
        y_true: 真实标签序列 (int)。
        y_pred: 预测标签序列 (int)。
        num_classes: 类别数。

    Returns:
        np.ndarray: [num_classes, num_classes], 行为真实类别、列为预测类别。
    """
    from sklearn.metrics import confusion_matrix

    labels = list(range(num_classes))
    return confusion_matrix(y_true, y_pred, labels=labels)


def plot_confusion_matrix(cm, class_names, save_path, dpi=150):
    """绘制并保存混淆矩阵图 (适配大类别数: 大尺寸 + 小字号)。

    Args:
        cm:          混淆矩阵 (np.ndarray 或嵌套 list)。
        class_names: 类别名列表 (与矩阵行列顺序一致)。
        save_path:   图片保存路径。
        dpi:         分辨率。
    """
    cm = np.asarray(cm)
    n = cm.shape[0]
    # 根据类别数自适应画布尺寸, 避免 102 类时文字挤压
    size = max(12, min(30, n * 0.25))
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title("Confusion Matrix", fontsize=14)
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)

    # 刻度标签: 类别很多时省略文字, 只保留位置
    if n <= 40:
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(class_names, rotation=90, fontsize=6)
        ax.set_yticklabels(class_names, fontsize=6)
    else:
        step = max(1, n // 20)
        ax.set_xticks(range(0, n, step))
        ax.set_yticks(range(0, n, step))
        ax.set_xticklabels(range(0, n, step), fontsize=7)
        ax.set_yticklabels(range(0, n, step), fontsize=7)
        ax.set_xlabel("Predicted label (index interval)", fontsize=12)
        ax.set_ylabel("True label (index interval)", fontsize=12)

    fig.tight_layout()
    save_dir = os.path.dirname(os.path.abspath(save_path))
    os.makedirs(save_dir, exist_ok=True)           # 先建目录再落盘
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[utils] 混淆矩阵已保存: {os.path.abspath(save_path)}")


# ============================ 训练曲线 ============================
def plot_loss_acc(epochs, losses, accs, save_dir, val_losses=None,
                  val_accs=None):
    """绘制并保存 Loss / Accuracy 随 epoch 变化的曲线。

    Args:
        epochs:     epoch 序号列表, 如 [1, 2, 3, ...]; None 时自动生成。
        losses:     每个 epoch 的训练损失。
        accs:       每个 epoch 的训练准确率。
        save_dir:   图片输出目录 (loss.png 与 acc.png)。
        val_losses: 每个 epoch 的验证损失 (可选)。
        val_accs:   每个 epoch 的验证准确率 (可选)。
    """
    os.makedirs(save_dir, exist_ok=True)           # 先建目录再落盘
    if epochs is None:
        if len(losses) != len(accs):
            raise ValueError(
                f"losses 与 accs 长度不一致 ({len(losses)} vs {len(accs)}), "
                f"请显式传入 epochs")
        epochs = list(range(1, len(losses) + 1))
    else:
        epochs = list(epochs)
        if not (len(epochs) == len(losses) == len(accs)):
            raise ValueError(
                f"epochs/losses/accs 长度不一致: "
                f"{len(epochs)} / {len(losses)} / {len(accs)}")

    # ---------- Loss 曲线 ----------
    fig = plt.figure(figsize=(8, 5))
    plt.plot(epochs, losses, "b-o", label="Train Loss")
    if val_losses is not None and len(val_losses) == len(epochs):
        plt.plot(epochs, val_losses, "r-s", label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    loss_path = os.path.join(save_dir, "loss.png")
    fig.tight_layout()
    fig.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[utils] Loss 曲线已保存: {os.path.abspath(loss_path)}")

    # ---------- Accuracy 曲线 ----------
    fig = plt.figure(figsize=(8, 5))
    plt.plot(epochs, accs, "g-o", label="Train Accuracy")
    if val_accs is not None and len(val_accs) == len(epochs):
        plt.plot(epochs, val_accs, "m-s", label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.ylim(0, 1)                                 # 准确率固定 0~1, 便于观察
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    acc_path = os.path.join(save_dir, "acc.png")
    fig.tight_layout()
    fig.savefig(acc_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[utils] Accuracy 曲线已保存: {os.path.abspath(acc_path)}")


# ============================ 权重校验 ============================
def check_ckpt_num_classes(ckpt_path, expect_num_classes, logger=None):
    """校验 Keras .h5 权重的分类头类别数是否与配置一致。

    背景: 历史目录中同时存在不同类别数的权重, 直接加载会因分类头维度不匹配
    而报错, 或"部分加载成功"后给出错误预测。此处在加载前读取分类头 kernel
    的第 1 维 (num_classes), 提前给出可定位的报错。

    Args:
        ckpt_path:           .h5 权重文件路径。
        expect_num_classes:  期望类别数 (通常取自 config.num_classes)。
        logger:              可选日志器, 为 None 时用 print。

    Returns:
        int | None: 权重中识别到的类别数; 无法识别时返回 None。

    Raises:
        FileNotFoundError: 权重文件不存在。
        ValueError:        类别数与期望不一致。
    """
    inform = logger.info if logger else print

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"权重文件不存在: {ckpt_path}")

    if not ckpt_path.lower().endswith((".h5", ".hdf5")):
        inform(f"[utils] {os.path.basename(ckpt_path)} 不是 Keras .h5 权重, "
               f"跳过类别数校验。")
        return None

    import h5py

    ckpt_classes = [None]

    def _visit(name, obj):
        if ckpt_classes[0] is not None:
            return
        if not isinstance(obj, h5py.Dataset) or len(obj.shape) != 2:
            return
        low = name.lower()
        # Keras 保存的权重名常带 ":0" 后缀, 例如 end_point/end_point/kernel:0
        if low.endswith(":0"):
            low = low[:-2]
        # 分类头命名为 end_point; 兼容 classifier / fc / dense 等常见命名
        if low.endswith(("kernel", "weight")) and \
                any(key in low for key in ("end_point", "classifier", "fc",
                                          "dense")):
            ckpt_classes[0] = int(obj.shape[1])

    with h5py.File(ckpt_path, "r") as f:
        root = f["model_weights"] if "model_weights" in f else f
        root.visititems(_visit)

    if ckpt_classes[0] is None:
        inform(f"[utils] 未能从 {os.path.basename(ckpt_path)} 识别分类头, "
               f"跳过类别数校验。")
        return None

    if ckpt_classes[0] != expect_num_classes:
        raise ValueError(
            f"权重类别数与配置不一致: {os.path.basename(ckpt_path)} 为 "
            f"{ckpt_classes[0]} 类, 而 NUM_CLASSES={expect_num_classes}。\n"
            f"请改用与当前数据集类别数匹配的权重 (文件名形如 "
            f"resnet18_c{expect_num_classes}_flowers_best.h5)。")

    inform(f"[utils] 权重类别数校验通过: {ckpt_classes[0]} 类")
    return ckpt_classes[0]


# ============================ 自检入口 ============================
if __name__ == "__main__":
    """直接运行本文件可自检工具函数: python utils.py (不依赖数据集)"""
    from config import OUTPUT_DIR

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # 自检专用映射文件: 绝不能写入训练生成的 class_indices.json, 否则会覆盖真实标签映射
    selftest_path = os.path.join(OUTPUT_DIR, "utils_selftest_class_indices.json")

    # ---------- 1. 日志 ----------
    logger = get_logger("utils_selftest",
                        os.path.join(OUTPUT_DIR, "utils_selftest.log"))
    logger.info("日志器自检: 控制台与文件应同时出现本行")

    # ---------- 2. 类别映射读写 ----------
    demo = {"class_001": 0, "class_002": 1, "玫瑰": 2}
    save_class_indices(demo, selftest_path)
    loaded = load_class_indices(selftest_path)
    assert loaded == demo, "类别映射读写不一致!"
    idx_map = load_index_to_class(selftest_path)
    assert idx_map[2] == "玫瑰"
    print("[utils] 类别映射读写自检通过")

    # ---------- 3. Top-k 解析 ----------
    fake_logits = np.array([[0.1, 0.2, 5.0, 1.0, -0.3, 2.0]])
    result = topk_probs(fake_logits, top_k=3)
    print(f"[utils] Top-3 结果 (索引, 置信度): {result}")
    assert result[0][0] == 2, "Top-1 应为索引 2"
    print("[utils] Top-k 解析自检通过")

    # ---------- 4. 混淆矩阵 (scikit-learn) ----------
    y_true = [0, 1, 2, 2, 1]
    y_pred = [0, 1, 2, 1, 1]
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=3)
    assert cm[2, 1] == 1 and cm[1, 1] == 2
    plot_confusion_matrix(cm, ["a", "b", "c"],
                          os.path.join(OUTPUT_DIR, "confusion_selftest.png"))
    print("[utils] 混淆矩阵自检通过")

    # ---------- 5. 训练曲线 ----------
    # 自检曲线写入独立子目录, 避免覆盖真实训练产生的 loss.png / acc.png
    plot_loss_acc(None, [2.0, 1.5, 1.1, 0.8], [0.3, 0.45, 0.6, 0.72],
                  os.path.join(OUTPUT_DIR, "selftest"))
    print("\n>>> utils 自检全部完成。")
