# -*- coding: utf-8 -*-
"""
全局配置文件 —— 基于 TensorFlow 2.2 + Keras 的花卉识别系统
=========================================================

集中管理所有超参数、路径、设备配置, 其他模块统一从此文件 import。
支持命令行参数覆盖默认值 (见 parse_args / Config)。

【技术栈说明 (课程设计要求)】
    1. 深度学习框架: TensorFlow 2.2.0 + Keras (tf.keras);
    2. 评估指标: scikit-learn;
    3. 数据处理 / 绘图: numpy / pandas / matplotlib;
    4. 开发环境: Anaconda + Python 3.8 + Jupyter Notebook;
    5. 图像任务: 卷积神经网络 (ResNet18 / ResNet34 / ResNet50, 从零实现)。
"""

import os
import argparse

# 必须在 import tensorflow 之前设置, 减少无用的 C++ 日志输出
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


# ======================== 路径配置 ========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据集根目录 (ImageFolder 格式: train/val/test/类别名/*.jpg)
# data_v2 为按类别分层的重划版本 (train/val/test 均包含全部 102 类)
DATA_DIR = os.path.join(BASE_DIR, "data_v2")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")

# 训练产物目录
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")          # 保存 .h5 (Keras 权重)
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")            # 日志、曲线图、混淆矩阵

# 类别索引 -> 类别名 映射文件 (推理与 UI 使用)
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "class_indices.json")

# 预训练 / 初始权重路径 (None 表示完全从零训练)
PRETRAINED_CKPT = None


# ======================== 模型配置 ========================
MODEL_NAME = "resnet18"       # 可选: resnet18 / resnet34 / resnet50
NUM_CLASSES = 102              # Oxford Flowers102 类别数
INPUT_SIZE = 224               # 输入图像尺寸 224x224
RESIZE_SIZE = 256              # 预处理时短边缩放尺寸


# ======================== 训练超参数 ========================
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-3
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4            # L2 正则系数 (仅作用于卷积/全连接 kernel)
OPTIMIZER = "adam"             # adam / momentum (SGD + momentum)
LR_SCHEDULER = "cosine"        # cosine / step / none
MIN_LR = 1e-6                  # 余弦退火最低学习率
STEP_SIZE = 10                 # StepLR 衰减周期 (单位: epoch)
GAMMA = 0.1                    # StepLR 衰减系数


# ======================== 运行配置 ========================
DEVICE_TARGET = "CPU"          # CPU / GPU (无可用 GPU 时自动回退 CPU)
SEED = 42
NUM_PARALLEL_WORKERS = 4       # tf.data map 并行解码数
SAVE_BEST_ONLY = True          # 仅保存验证集最优权重


# ======================== 图像归一化 (ImageNet 统计量) ========================
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]


# ======================== 推理配置 ========================
TOP_K = 5                      # 单图预测时输出 Top-K 类别与置信度


# ======================== 权重命名约定 ========================
def best_ckpt_path(model_name=MODEL_NAME, num_classes=NUM_CLASSES,
                   ckpt_dir=CKPT_DIR):
    """最佳权重路径: checkpoints/{model}_c{num_classes}_flowers_best.h5。

    文件名中保留类别数段 (c102), 避免历史目录中不同类别数的权重混在一起、
    加载时静默错配。
    """
    return os.path.join(ckpt_dir,
                        f"{model_name}_c{num_classes}_flowers_best.h5")


def last_ckpt_path(model_name=MODEL_NAME, num_classes=NUM_CLASSES,
                   ckpt_dir=CKPT_DIR):
    """最后一轮权重路径: checkpoints/{model}_c{num_classes}_flowers_last.h5。"""
    return os.path.join(ckpt_dir,
                        f"{model_name}_c{num_classes}_flowers_last.h5")


# ======================== 命令行参数解析 ========================
def parse_args():
    """解析命令行参数, 用于覆盖默认配置。"""
    parser = argparse.ArgumentParser(
        description="基于 TensorFlow 2.2 + Keras ResNet 的花卉识别系统")
    # 路径
    parser.add_argument("--data-dir", type=str, default=DATA_DIR,
                        help="数据集根目录 (其下应有 train/val/test 子目录)")
    # 模型
    parser.add_argument("--model", type=str, default=MODEL_NAME,
                        choices=["resnet18", "resnet34", "resnet50"],
                        help="ResNet 模型类型")
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES,
                        help="类别数")
    # 训练
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="批大小")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="训练轮数")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE,
                        help="初始学习率")
    parser.add_argument("--optimizer", type=str, default=OPTIMIZER,
                        choices=["adam", "momentum"], help="优化器")
    parser.add_argument("--lr-scheduler", type=str, default=LR_SCHEDULER,
                        choices=["cosine", "step", "none"], help="学习率调度")
    # 运行
    parser.add_argument("--device", type=str, default=DEVICE_TARGET,
                        choices=["CPU", "GPU"], help="运行设备")
    parser.add_argument("--seed", type=int, default=SEED, help="随机种子")
    # 推理
    parser.add_argument("--top-k", type=int, default=TOP_K, help="推理 Top-K")
    parser.add_argument("--pretrained", type=str, default=PRETRAINED_CKPT,
                        help="初始权重路径 (.h5, 不指定则从零训练)")
    return parser.parse_args()


class Config:
    """配置类, 整合默认值与命令行覆盖。

    args 为 None 时自动解析 sys.argv (训练入口直接 Config() 即可);
    eval / predict / app 中可手动构造 argparse.Namespace 传入,
    避免强制解析 sys.argv。
    """

    def __init__(self, args=None):
        if args is None:
            args = parse_args()
        # ---------- 路径 ----------
        self.data_dir = args.data_dir
        self.train_dir = os.path.join(args.data_dir, "train")
        self.val_dir = os.path.join(args.data_dir, "val")
        self.test_dir = os.path.join(args.data_dir, "test")
        self.ckpt_dir = CKPT_DIR
        self.output_dir = OUTPUT_DIR
        self.class_indices_path = CLASS_INDICES_PATH
        self.pretrained_ckpt = args.pretrained if args.pretrained else None

        # ---------- 模型 ----------
        self.model_name = args.model
        self.num_classes = args.num_classes
        self.input_size = INPUT_SIZE
        self.resize_size = RESIZE_SIZE

        # ---------- 训练 ----------
        self.batch_size = args.batch_size
        self.epochs = args.epochs
        self.lr = args.lr
        self.momentum = MOMENTUM
        self.weight_decay = WEIGHT_DECAY
        self.optimizer = args.optimizer
        self.lr_scheduler = args.lr_scheduler
        self.min_lr = MIN_LR
        self.step_size = STEP_SIZE
        self.gamma = GAMMA

        # ---------- 运行 ----------
        self.device_target = args.device
        self.seed = args.seed
        self.num_parallel_workers = NUM_PARALLEL_WORKERS
        self.save_best_only = SAVE_BEST_ONLY

        # ---------- 归一化 ----------
        self.image_mean = IMAGE_MEAN
        self.image_std = IMAGE_STD

        # ---------- 推理 ----------
        self.top_k = args.top_k

        # ---------- 权重路径 ----------
        self.best_ckpt = best_ckpt_path(self.model_name, self.num_classes,
                                        self.ckpt_dir)
        self.last_ckpt = last_ckpt_path(self.model_name, self.num_classes,
                                        self.ckpt_dir)

    def __repr__(self):
        """打印配置摘要。"""
        lines = ["=" * 60, ">>> 当前配置:"]
        for k, v in self.__dict__.items():
            lines.append(f"    {k}: {v}")
        lines.append("=" * 60)
        return "\n".join(lines)


def get_config(args=None):
    """获取全局配置对象 (可传入手动构造的 args)。"""
    return Config(args)


def init_env(cfg):
    """初始化 TensorFlow 运行环境 (train / eval / predict 入口统一调用一次)。

    说明:
        - CPU 模式下屏蔽 GPU, 避免在无 GPU 机器上触发显存探测报错;
        - GPU 模式下开启按需增长显存 (Windows 上 TF2.2 仅支持按需分配);
        - 固定全局随机种子, 提升实验可复现性。
    """
    import random

    import numpy as np
    import tensorflow as tf

    if cfg.device_target.upper() == "CPU":
        try:
            tf.config.set_visible_devices([], "GPU")
        except RuntimeError:
            # 已经有张量创建后无法再修改设备, 忽略即可 (CPU 仍可正常训练)
            pass
    else:
        gpus = tf.config.list_physical_devices("GPU")
        if not gpus:
            print("[config] 未检测到 GPU, 自动回退到 CPU。")
            cfg.device_target = "CPU"
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    tf.random.set_seed(cfg.seed)

    print(f"[config] TensorFlow {tf.__version__} | Keras "
          f"{tf.keras.__version__} | device={cfg.device_target} | "
          f"seed={cfg.seed}")


if __name__ == "__main__":
    # 直接运行 config.py 可查看当前生效的配置
    cfg = get_config()
    print(cfg)
