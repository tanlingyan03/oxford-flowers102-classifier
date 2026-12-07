# -*- coding: utf-8 -*-
"""
GUI 界面模块 —— 基于 TensorFlow 2.2 + Keras 的花卉识别系统 (Tkinter)
===================================================================

职责:
    1. 选择本地图片并预览 (缩放显示);
    2. 点击"开始预测"调用 predict.py 的推理接口;
    3. 在结果区显示 Top-k 类别名与置信度。

使用方法:
    python app.py            # 需先完成 train.py 训练 (依赖 checkpoints 与 class_indices.json)

【设计说明】
    - Tkinter 为 Python 标准库, 无需额外安装;
    - Pillow 仅用于图片加载与界面缩放显示;
    - 推理逻辑复用 predict.load_model / predict_image, 与命令行推理保持一致;
    - 预测在主线程执行 (CPU 单图推理耗时可接受), 期间按钮置禁用防止重复点击。
"""

import argparse
import os
import threading

import config as C
from config import Config, init_env
from predict import load_model, predict_image
from utils import get_logger, load_index_to_class, load_flower_names

import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk


# ============================ 应用主窗口 ============================
class FlowerApp:
    """花卉识别 Tkinter 界面。"""

    def __init__(self, root, cfg, network, idx_to_class, logger):
        self.root = root
        self.cfg = cfg
        self.network = network
        self.idx_to_class = idx_to_class
        self.flower_names = load_flower_names(
            os.path.join(C.BASE_DIR, "flower_names.json"))
        self.logger = logger
        self.image_path = None        # 当前选择的图片路径
        self.preview_photo = None     # 保持 PhotoImage 引用, 防止被 GC 回收

        root.title("基于 TensorFlow 2.2 + Keras 的花卉识别系统")
        root.geometry("640x640")
        root.resizable(False, False)
        self._build_widgets()

    def _build_widgets(self):
        """构建界面控件。"""
        # ---------- 顶部: 选择图片 ----------
        top = tk.Frame(self.root)
        top.pack(pady=10)
        tk.Button(top, text="选择图片", width=14,
                  command=self.choose_image).pack(side=tk.LEFT, padx=8)
        self.path_label = tk.Label(top, text="未选择图片", width=60,
                                   anchor="w", fg="gray")
        self.path_label.pack(side=tk.LEFT)

        # ---------- 中部: 图片预览 ----------
        self.preview = tk.Label(self.root, text="图片预览区",
                                width=56, height=18,
                                bg="#f0f0f0", relief=tk.GROOVE)
        self.preview.pack(pady=6)

        # ---------- 预测按钮 ----------
        self.predict_btn = tk.Button(self.root, text="开始预测", width=14,
                                     state=tk.DISABLED,
                                     command=self.start_predict)
        self.predict_btn.pack(pady=6)

        # ---------- 底部: 结果显示 ----------
        tk.Label(self.root, text="预测结果 (Top-%d):" % self.cfg.top_k
                 ).pack(anchor="w", padx=16)
        self.result_text = tk.Text(self.root, height=12, width=76,
                                   state=tk.DISABLED, font=("Consolas", 11))
        self.result_text.pack(padx=12, pady=6)

    # ---------- 事件: 选择图片 ----------
    def choose_image(self):
        """打开文件对话框选择图片并显示预览。"""
        filetypes = [("图片文件", "*.jpg *.jpeg *.png *.bmp *.webp"),
                     ("所有文件", "*.*")]
        path = filedialog.askopenfilename(title="选择花卉图片",
                                          filetypes=filetypes)
        if not path:
            return
        self.image_path = path
        self.path_label.config(text=path, fg="black")
        self.predict_btn.config(state=tk.NORMAL)
        self._show_preview(path)

    def _show_preview(self, path):
        """加载图片并等比缩放到预览区 (约 440x340)。"""
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("图片加载失败", f"无法打开图片:\n{e}")
            self.image_path = None
            self.predict_btn.config(state=tk.DISABLED)
            return
        max_w, max_h = 440, 340
        w, h = img.size
        if w <= 0 or h <= 0:
            messagebox.showerror("图片异常", f"图片尺寸异常: {w}x{h}")
            return
        scale = min(max_w / w, max_h / h, 1.0)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                         Image.BILINEAR)
        self.preview_photo = ImageTk.PhotoImage(img)
        self.preview.config(image=self.preview_photo, text="",
                            width=img.width, height=img.height)

    # ---------- 事件: 预测 ----------
    def start_predict(self):
        """禁用按钮后在工作线程执行推理, 避免界面卡死。"""
        if self.image_path is None:
            return
        self.predict_btn.config(state=tk.DISABLED, text="预测中...")
        self._set_result("正在预测, 请稍候 (CPU 单图推理约需数秒)...\n")
        # 工作线程执行推理, 主线程只做 UI 更新 (Tkinter 非线程安全)
        worker = threading.Thread(target=self._run_predict, daemon=True)
        worker.start()

    def _run_predict(self):
        """工作线程: 调用 predict.predict_image 完成推理。"""
        try:
            results = predict_image(self.image_path, self.network,
                                    self.idx_to_class, top_k=self.cfg.top_k)
            lines = [f"图片: {os.path.basename(self.image_path)}",
                     "-" * 46]
            for rank, (name, prob) in enumerate(results, start=1):
                flower = self.flower_names.get(name, name)
                bar = "#" * int(round(prob * 30))
                lines.append(f"{rank:>2}. {flower:<20s} {prob * 100:6.2f}%  {bar}")
            text = "\n".join(lines)
            self.root.after(0, self._show_result, text, True)
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            self.root.after(0, self._show_result, f"预测失败:\n{e}", False)
        except Exception as e:
            self.root.after(0, self._show_result, f"未知错误:\n{e}", False)

    def _show_result(self, text, success):
        """主线程: 刷新结果区与按钮状态。"""
        self._set_result(text)
        self.predict_btn.config(state=tk.NORMAL, text="开始预测")
        if not success:
            messagebox.showerror("预测失败", text)

    def _set_result(self, text):
        """更新结果区内容 (Text 需先解禁再写回禁用状态)。"""
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete("1.0", tk.END)
        self.result_text.insert(tk.END, text)
        self.result_text.config(state=tk.DISABLED)


# ============================ 启动入口 ============================
def main():
    """初始化模型与界面, 进入 Tkinter 主循环。"""
    # ---------- 手动构造 Config (无需命令行参数, 见 config.Config 文档) ----------
    args = argparse.Namespace(
        data_dir=C.DATA_DIR,
        model=C.MODEL_NAME,
        num_classes=C.NUM_CLASSES,
        batch_size=C.BATCH_SIZE,
        epochs=C.EPOCHS,
        lr=C.LEARNING_RATE,
        optimizer=C.OPTIMIZER,
        lr_scheduler=C.LR_SCHEDULER,
        device=C.DEVICE_TARGET,
        seed=C.SEED,
        top_k=C.TOP_K,
        pretrained=None,
    )
    cfg = Config(args)

    # ---------- 初始化运行环境与日志 ----------
    init_env(cfg)                                  # 设备配置 + 随机种子
    logger = get_logger("app")                     # 仅控制台输出
    # 与 train.py 的保存命名保持一致 (含类别数), 避免误加载不同类别数的旧权重
    ckpt_path = cfg.best_ckpt

    # ---------- 模型与类别映射 (缺失时给出明确指引, 不让界面带病启动) ----------
    if not os.path.exists(cfg.class_indices_path):
        raise FileNotFoundError(
            f"类别映射不存在: {cfg.class_indices_path}\n"
            f"请先运行 train.py 完成训练后再启动界面。")
    idx_to_class = load_index_to_class(cfg.class_indices_path)
    logger.info(f"类别映射已加载 (共 {len(idx_to_class)} 类)")

    network = load_model(cfg, ckpt_path)
    logger.info(f"模型已加载: {ckpt_path} ({cfg.model_name})")

    # ---------- 启动界面 ----------
    root = tk.Tk()
    FlowerApp(root, cfg, network, idx_to_class, logger)
    root.mainloop()


if __name__ == "__main__":
    main()
