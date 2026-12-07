# -*- coding: utf-8 -*-
"""
网络定义模块 —— 基于 TensorFlow 2.2 + Keras 的花卉识别系统
=========================================================

职责:
    1. 从零实现 ResNet (BasicBlock / Bottleneck / ResNet 主干, Keras 函数式 API);
    2. 提供 resnet18 / resnet34 / resnet50 工厂函数与统一构建入口 build_model。

【实现说明】
    - 使用 tf.keras (TensorFlow 2.2 内置, 版本标识 2.3.0-tf);
    - 卷积: Conv2D(use_bias=False) + BatchNormalization, 与 ResNet 惯例一致;
    - 卷积核初始化: he_normal (适合 ReLU 网络);
    - 权重衰减: 以 L2 正则实现, 仅作用于卷积/全连接 kernel (BN 与 bias 不受影响);
    - 网络末层直接输出 logits (不做 softmax):
      训练用 SparseCategoricalCrossentropy(from_logits=True),
      推理时 softmax 由 utils.topk_probs 用 NumPy 实现 (数值稳定);
    - 分类头层名固定为 "end_point", 与 utils.check_ckpt_num_classes 的
      类别数校验逻辑对应, 便于识别 .h5 权重是否与当前数据集匹配。
"""

import tensorflow as tf
from tensorflow.keras import layers, regularizers
from tensorflow.keras.models import Model

from config import INPUT_SIZE, WEIGHT_DECAY


# ============================ 基础组件 ============================
def _conv(filters, kernel_size, strides=1, name=None):
    """创建卷积层 (无 bias, 后接 BN; HeNormal 初始化 + L2 权重衰减)。"""
    return layers.Conv2D(
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        padding="same" if kernel_size > 1 else "valid",
        use_bias=False,
        kernel_initializer="he_normal",
        kernel_regularizer=regularizers.l2(WEIGHT_DECAY),
        name=name)


def _bn(name=None):
    """创建批归一化层 (epsilon/momentum 与 ResNet 原论文设置一致)。"""
    return layers.BatchNormalization(epsilon=1e-5, momentum=0.9, name=name)


def _conv_bn(x, filters, kernel_size, strides, name):
    """卷积 + BN (不含激活)。"""
    x = _conv(filters, kernel_size, strides, name=f"{name}_conv")(x)
    return _bn(name=f"{name}_bn")(x)


def _conv_bn_relu(x, filters, kernel_size, strides, name):
    """卷积 + BN + ReLU。"""
    x = _conv_bn(x, filters, kernel_size, strides, name)
    return layers.ReLU(name=f"{name}_relu")(x)


# ============================ 残差块 ============================
def _basic_block(x, filters, stride, name):
    """ResNet18/34 的 BasicBlock: 两个 3x3 卷积 + 残差连接。"""
    shortcut = x
    y = _conv_bn_relu(x, filters, 3, stride, f"{name}_conv1")
    y = _conv_bn(y, filters, 3, 1, f"{name}_conv2")
    # 捷径分支: 维度不一致时用 1x1 卷积 + BN 对齐
    if stride != 1 or x.shape[-1] != filters:
        shortcut = _conv_bn(x, filters, 1, stride, f"{name}_downsample")
    y = layers.Add(name=f"{name}_add")([y, shortcut])
    return layers.ReLU(name=f"{name}_out")(y)


def _bottleneck_block(x, filters, stride, name):
    """ResNet50 的 Bottleneck: 1x1 降维 -> 3x3 提特征 -> 1x1 升维 (expansion=4)。"""
    out_channels = filters * 4
    shortcut = x
    y = _conv_bn_relu(x, filters, 1, 1, f"{name}_conv1")
    y = _conv_bn_relu(y, filters, 3, stride, f"{name}_conv2")
    y = _conv_bn(y, out_channels, 1, 1, f"{name}_conv3")
    if stride != 1 or x.shape[-1] != out_channels:
        shortcut = _conv_bn(x, out_channels, 1, stride, f"{name}_downsample")
    y = layers.Add(name=f"{name}_add")([y, shortcut])
    return layers.ReLU(name=f"{name}_out")(y)


def _make_layer(x, block_fn, filters, block_num, stride, layer_name):
    """构建一个残差层 (由 block_num 个残差块堆叠而成)。"""
    x = block_fn(x, filters, stride, f"{layer_name}_0")
    for i in range(1, block_num):
        x = block_fn(x, filters, 1, f"{layer_name}_{i}")
    return x


# ============================ ResNet 主干 ============================
def resnet(block_fn, layer_nums, num_classes=1000, input_size=INPUT_SIZE,
           model_name="resnet"):
    """构建 ResNet 主干网络。

    结构: 7x7 卷积 -> BN -> ReLU -> MaxPool -> 4 个残差层
          -> 全局平均池化 -> 全连接 (输出 logits)。
    """
    if len(layer_nums) != 4:
        raise ValueError(f"layer_nums 必须包含 4 个元素, 收到: {layer_nums}")

    inputs = layers.Input(shape=(input_size, input_size, 3), name="input")

    # ---------- 网络头部 (stem) ----------
    x = _conv(64, 7, 2, name="conv1")(inputs)      # 224 -> 112
    x = _bn(name="bn1")(x)
    x = layers.ReLU(name="relu1")(x)
    x = layers.MaxPooling2D(pool_size=3, strides=2, padding="same",
                            name="maxpool")(x)      # 112 -> 56

    # ---------- 四个残差层 (通道数 64/128/256/512, 后三层下采样) ----------
    expansion = 4 if block_fn is _bottleneck_block else 1
    filters = 64
    for idx, (block_num, stride) in enumerate(
            zip(layer_nums, [1, 2, 2, 2]), start=1):
        x = _make_layer(x, block_fn, filters, block_num, stride,
                        f"layer{idx}")
        filters *= 2

    # ---------- 分类头: 全局平均池化 + 全连接 (输出 logits) ----------
    x = layers.GlobalAveragePooling2D(name="pool")(x)
    logits = layers.Dense(
        num_classes,
        kernel_initializer="he_normal",
        kernel_regularizer=regularizers.l2(WEIGHT_DECAY),
        name="end_point")(x)

    return Model(inputs=inputs, outputs=logits,
                 name=f"{model_name}_c{num_classes}")


# ============================ 工厂函数 ============================
def resnet18(num_classes=1000, input_size=INPUT_SIZE):
    """ResNet18: BasicBlock, 每层块数 [2, 2, 2, 2]。"""
    return resnet(_basic_block, [2, 2, 2, 2], num_classes=num_classes,
                  input_size=input_size, model_name="resnet18")


def resnet34(num_classes=1000, input_size=INPUT_SIZE):
    """ResNet34: BasicBlock, 每层块数 [3, 4, 6, 3]。"""
    return resnet(_basic_block, [3, 4, 6, 3], num_classes=num_classes,
                  input_size=input_size, model_name="resnet34")


def resnet50(num_classes=1000, input_size=INPUT_SIZE):
    """ResNet50: Bottleneck, 每层块数 [3, 4, 6, 3]。"""
    return resnet(_bottleneck_block, [3, 4, 6, 3], num_classes=num_classes,
                  input_size=input_size, model_name="resnet50")


def build_model(model_name, num_classes, input_size=INPUT_SIZE):
    """按名称构建 ResNet 网络。

    Args:
        model_name:  "resnet18" / "resnet34" / "resnet50"。
        num_classes: 类别数。
        input_size:  输入图像尺寸 (默认 224)。

    Returns:
        tf.keras.Model: 网络实例 (输出 logits, 未做 softmax)。

    Raises:
        ValueError: 未知的模型名称。
    """
    builders = {
        "resnet18": resnet18,
        "resnet34": resnet34,
        "resnet50": resnet50,
    }
    if model_name not in builders:
        raise ValueError(
            f"未知模型: {model_name}, 可选: {sorted(builders.keys())}")
    return builders[model_name](num_classes=num_classes, input_size=input_size)


# ============================ 自检入口 ============================
if __name__ == "__main__":
    """直接运行本文件可自检网络前向: python model.py"""
    import numpy as np

    from config import get_config, init_env

    cfg = get_config()
    init_env(cfg)

    model = build_model(cfg.model_name, cfg.num_classes, cfg.input_size)
    model.summary()

    fake = np.zeros((2, cfg.input_size, cfg.input_size, 3), dtype=np.float32)
    out = model(fake, training=False)
    print(f"[model] 输入 {fake.shape} -> 输出 {out.shape} "
          f"(应为 [2, {cfg.num_classes}])")
    assert tuple(out.shape) == (2, cfg.num_classes), "输出维度不符合预期"
    print("[model] 自检通过")
