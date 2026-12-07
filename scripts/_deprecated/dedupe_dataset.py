# -*- coding: utf-8 -*-
"""对 data_v2 做全量哈希查重, 并按优先级移除跨子集重复图片。

【背景】
按类别分层重划 (scripts/resplit_dataset.py) 后, 实测有少量图片同时出现在
val 与 test, 会让 test 指标偏乐观。本脚本用 SHA-256 对所有图片做全量比对,
确认重复范围后按 "train > val > test" 的优先级保留, 从靠后的子集中移除。

【用法】
    # 只审计, 不删除 (默认)
    python scripts/dedupe_dataset.py

    # 确认无误后执行移除 (被移除的文件会备份, 不直接删除)
    python scripts/dedupe_dataset.py --apply

【输出】
    - 控制台: 各子集图片数、重复分组明细、移除计划;
    - --apply 时: 备份目录 <项目>/_dedup_backup/<时间戳>/<split>/<类别>/<文件>
"""

import argparse
import hashlib
import os
import shutil
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
IGNORE_DIRS = {"__pycache__", ".ipynb_checkpoints"}
SPLITS = ("train", "val", "test")


def file_sha256(path):
    """计算单个文件的 SHA-256 (分块读取, 避免大图占内存)。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_split_images(data_root):
    """返回 {split: [(类别名, 文件绝对路径), ...]}。"""
    result = {}
    for split in SPLITS:
        split_dir = os.path.join(data_root, split)
        items = []
        if not os.path.isdir(split_dir):
            print(f"[警告] 子集目录不存在: {split_dir}")
            result[split] = items
            continue
        for class_name in sorted(os.listdir(split_dir)):
            class_path = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_path) or class_name in IGNORE_DIRS:
                continue
            for name in sorted(os.listdir(class_path)):
                if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                    items.append((class_name, os.path.join(class_path, name)))
        result[split] = items
    return result


def build_hash_index(images):
    """{sha256: [(split, 类别名, 路径), ...]}, 仅保留出现次数 > 1 的哈希。"""
    index = {}
    for split, items in images.items():
        for class_name, path in items:
            index.setdefault(file_sha256(path), []).append((split, class_name, path))
    return {h: entries for h, entries in index.items() if len(entries) > 1}


def plan_removal(duplicate_groups):
    """按 train > val > test 优先级保留, 返回需要移除的 (split, 类别名, 路径) 列表。"""
    to_remove = []
    for entries in duplicate_groups.values():
        keep_rank = min(SPLITS.index(split) for split, _, _ in entries)
        for split, class_name, path in entries:
            if SPLITS.index(split) != keep_rank:
                to_remove.append((split, class_name, path))
    return to_remove


def main():
    parser = argparse.ArgumentParser(description="data_v2 全量哈希查重与去重")
    parser.add_argument("--data-root", default=os.path.join(PROJECT_ROOT, "data_v2"),
                        help="数据集根目录 (其下有 train/val/test)")
    parser.add_argument("--apply", action="store_true",
                        help="执行移除 (文件先备份到 _dedup_backup/<时间戳>/)")
    args = parser.parse_args()

    print(f"[1/3] 扫描: {args.data_root}")
    images = collect_split_images(args.data_root)
    for split in SPLITS:
        n_cls = len({c for c, _ in images[split]})
        print(f"      {split:<6} 类别数={n_cls:<4} 图片数={len(images[split])}")

    print("[2/3] 计算 SHA-256 并分组 ...")
    groups = build_hash_index(images)
    print(f"      重复哈希组数: {len(groups)}")

    if not groups:
        print("[3/3] 未发现重复图片, 三份子集互斥。")
        return

    to_remove = plan_removal(groups)
    print("[3/3] 重复明细:")
    for i, (h, entries) in enumerate(sorted(groups.items()), start=1):
        print(f"  #{i} 哈希 {h[:16]}...")
        for split, class_name, path in entries:
            mark = "移除" if (split, class_name, path) in to_remove else "保留"
            print(f"     [{mark}] {split}/{class_name}/{os.path.basename(path)}")

    print(f"      计划移除 {len(to_remove)} 张 "
          f"(其余 {sum(len(e) for e in groups.values()) - len(to_remove)} 张保留)")

    if not args.apply:
        print("\n仅审计模式。确认无误后加 --apply 执行移除。")
        return

    backup_root = os.path.join(PROJECT_ROOT, "_dedup_backup",
                               time.strftime("%Y%m%d_%H%M%S"))
    for split, class_name, path in to_remove:
        dst_dir = os.path.join(backup_root, split, class_name)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, os.path.basename(path))
        shutil.move(path, dst)
        print(f"      已移除并备份: {split}/{class_name}/{os.path.basename(path)}")

    print("\n去重后统计:")
    images = collect_split_images(args.data_root)
    for split in SPLITS:
        print(f"      {split:<6} 类别数={len({c for c, _ in images[split]}):<4} "
              f"图片数={len(images[split])}")

    # 复核: 去重后不应再有任何重复
    groups = build_hash_index(images)
    print(f"复核: 剩余重复哈希组数 = {len(groups)} "
          f"({'通过' if not groups else '仍有重复, 需人工检查'})")
    print(f"备份目录: {backup_root}")


if __name__ == "__main__":
    main()
