# -*- coding: utf-8 -*-
"""按类别分层重新划分 train / val / test, 修复三个子集类别数不一致的问题。

【问题背景】
当前 data/ 目录实测为: train 98 类、val 19 类、test 102 类, 而 config.NUM_CLASSES=102。
ImageFolderDataset 按"各自子目录的字母序"给标签编号, 于是:
    - val 里的 class_020 会被编成 0, 而训练时 0 代表 class_001;
    - 验证集准确率因此完全失真, 早停会保存一个"错误指标下最优"的权重。
本脚本把 train/val/test 中所有图片汇总成"类别池", 再按类别分层重新划分,
保证三个子集都包含 102 个类别、且类别集合完全一致。

【用法】
    # 默认输出到 data_v2/ (不动原数据), 之后用 --data-dir data_v2 训练
    python scripts/resplit_dataset.py

    # 直接覆盖原 data/ (原目录先备份为 data_backup_<时间戳>)
    python scripts/resplit_dataset.py --in-place

【输出】
    data_v2/train, data_v2/val, data_v2/test   (ImageFolder 格式)
"""

import argparse
import os
import random
import shutil
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
IGNORE_DIRS = {"__pycache__", ".ipynb_checkpoints"}


def collect_images(split_dir):
    """收集某个子集下 "类别名 -> 图片绝对路径列表" 的映射。"""
    per_class = {}
    if not os.path.isdir(split_dir):
        print(f"[警告] 子集目录不存在, 跳过: {split_dir}")
        return per_class
    for class_name in sorted(os.listdir(split_dir)):
        class_path = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_path) or class_name in IGNORE_DIRS:
            continue
        files = []
        for name in sorted(os.listdir(class_path)):
            if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                files.append(os.path.join(class_path, name))
        if files:
            per_class[class_name] = files
    return per_class


def merge_pools(source_splits, data_root):
    """把多个子集的图片合并成一个类别池 (同一路径只保留一份, 避免重复计入)。"""
    pool = {}
    for split in source_splits:
        per_class = collect_images(os.path.join(data_root, split))
        for class_name, files in per_class.items():
            bucket = pool.setdefault(class_name, [])
            seen = set(bucket)
            for f in files:
                real = os.path.realpath(f)
                if real not in seen:
                    bucket.append(f)
                    seen.add(real)
    return pool


def split_one_class(files, ratio, rng):
    """对单个类别的图片按比例分层切分, 保证每个子集至少 1 张。"""
    rng.shuffle(files)
    n = len(files)
    n_val = max(1, int(round(n * ratio["val"])))
    n_test = max(1, int(round(n * ratio["test"])))
    # 保证训练集至少留 1 张
    if n - n_val - n_test < 1:
        n_val, n_test = 1, 1
        if n < 3:
            return None                       # 样本过少, 无法三分
    rest = n - n_val - n_test
    return (files[:rest], files[rest:rest + n_val], files[rest + n_val:])


def copy_files(files, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for src in files:
        shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))


def main():
    parser = argparse.ArgumentParser(
        description="按类别分层重新划分 train/val/test, 保证三个子集类别集合一致")
    parser.add_argument("--data-root", default=os.path.join(PROJECT_ROOT, "data"),
                        help="原始数据根目录 (其下有 train/val/test)")
    parser.add_argument("--source-splits", nargs="+", default=["train", "val", "test"],
                        help="参与合并的原始子集名, 默认 train val test")
    parser.add_argument("--output-root", default=os.path.join(PROJECT_ROOT, "data_v2"),
                        help="输出根目录, 默认 <项目>/data_v2")
    parser.add_argument("--in-place", action="store_true",
                        help="直接覆盖原 data/ 目录 (会先备份为 data_backup_<时间戳>)")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="验证集比例")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="测试集比例")
    parser.add_argument("--min-images", type=int, default=3,
                        help="参与划分的类别每类最少图片数, 不足则跳过该类别")
    parser.add_argument("--seed", type=int, default=42, help="划分随机种子")
    args = parser.parse_args()

    ratio = {"val": args.val_ratio, "test": args.test_ratio}
    if ratio["val"] + ratio["test"] >= 1:
        raise ValueError("val-ratio + test-ratio 必须小于 1")

    print(f"[1/4] 扫描 {args.data_root} 下的 {args.source_splits} ...")
    pool = merge_pools(args.source_splits, args.data_root)
    if not pool:
        raise RuntimeError(f"{args.data_root} 下没有找到任何类别图片")

    print(f"      合并后共 {len(pool)} 个类别")
    skipped = [c for c, f in pool.items() if len(f) < args.min_images]
    if skipped:
        print(f"[警告] 以下 {len(skipped)} 个类别图片数 < {args.min_images}, 将被跳过: "
              f"{skipped[:5]}{' ...' if len(skipped) > 5 else ''}")

    rng = random.Random(args.seed)

    print(f"[2/4] 按类别分层划分 (val={ratio['val']:.0%}, test={ratio['test']:.0%}, "
          f"seed={args.seed}) ...")
    splits = {"train": [], "val": [], "test": []}
    kept_classes = []
    for class_name in sorted(pool.keys()):
        files = list(pool[class_name])
        if len(files) < args.min_images:
            continue
        parts = split_one_class(files, ratio, rng)
        if parts is None:
            continue
        kept_classes.append(class_name)
        for split_name, part in zip(("train", "val", "test"), parts):
            splits[split_name].append((class_name, part))

    if not kept_classes:
        raise RuntimeError("没有任何类别满足最少图片数要求, 请调小 --min-images")

    print(f"      有效类别数: {len(kept_classes)}")

    # ---------- 确定输出目录 ----------
    if args.in_place:
        backup = os.path.join(os.path.dirname(args.data_root.rstrip("\\/")),
                              f"data_backup_{time.strftime('%Y%m%d_%H%M%S')}")
        print(f"[3/4] 备份原数据: {args.data_root} -> {backup}")
        shutil.move(args.data_root, backup)
        output_root = args.data_root
    else:
        output_root = args.output_root
        if os.path.exists(output_root):
            shutil.rmtree(output_root)
        print(f"[3/4] 输出到新目录: {output_root} (原 data/ 保持不变)")

    # ---------- 落盘 ----------
    for split_name in ("train", "val", "test"):
        for class_name, files in splits[split_name]:
            copy_files(files, os.path.join(output_root, split_name, class_name))

    # ---------- 汇总 ----------
    print("[4/4] 划分完成, 结果如下:")
    print(f"      {'子集':<6}{'类别数':<8}{'图片数':<8}")
    total = 0
    for split_name in ("train", "val", "test"):
        cls = len({c for c, _ in splits[split_name]})
        cnt = sum(len(f) for _, f in splits[split_name])
        total += cnt
        print(f"      {split_name:<8}{cls:<10}{cnt:<8}")
    print(f"      合计图片数: {total} | 类别数: {len(kept_classes)}")
    print()
    if args.in_place:
        print("已覆盖原 data/ 目录, 可直接运行 python train.py")
    else:
        print(f"下一步: python train.py --data-dir {output_root}")
        print("      (确认效果无误后, 再把 data_v2 重命名为 data 覆盖原目录)")


if __name__ == "__main__":
    main()
