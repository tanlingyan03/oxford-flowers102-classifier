# -*- coding: utf-8 -*-
"""
数据集准备统一入口 —— 下载整理 / 分层重划 / 哈希去重
=========================================================

本脚本由 prepare_flowers102.py、resplit_dataset.py、dedupe_dataset.py 合并而来,
三个步骤的行为、参数名、默认值与随机种子均与原脚本保持一致。

【用法】
    # 默认 all: 依次执行 prepare -> split -> dedupe
    python scripts/prepare_data.py

    # 分步执行
    python scripts/prepare_data.py --step prepare
    python scripts/prepare_data.py --step split
    python scripts/prepare_data.py --step dedupe

【各步骤说明】
    prepare  下载 Oxford Flowers102, 解压并按官方划分整理为
             data/{train,val,test}/class_XXX/*.jpg (需 scipy)
    split    汇总 data/ 三份子集后按类别分层重划, 输出 data_v2/,
             保证三份子集类别集合一致 (默认 val=0.1, test=0.2, seed=42)
    dedupe   对 data_v2/ 做全量 SHA-256 查重并按 train>val>test 优先级移除,
             默认仅审计, 加 --apply 才真正移动文件 (先备份到 _dedup_backup/)

【参数示例】
    python scripts/prepare_data.py --step prepare --download-dir downloads --out-dir data
    python scripts/prepare_data.py --step prepare --keep-archive
    python scripts/prepare_data.py --step split --val-ratio 0.1 --test-ratio 0.2 --seed 42
    python scripts/prepare_data.py --step split --in-place
    python scripts/prepare_data.py --step dedupe --apply
"""

import argparse
import hashlib
import os
import random
import shutil
import sys
import tarfile
import time
import urllib.request

# 项目根目录与 scripts/ 目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = BASE_DIR
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Oxford Flowers102 官方下载地址
URLS = {
    "images": "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz",
    "labels": "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat",
    "setid": "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/setid.mat",
}

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
IGNORE_DIRS = {"__pycache__", ".ipynb_checkpoints"}
SPLITS = ("train", "val", "test")


# ============================ 步骤 1: 下载与整理 ============================
def download(url, save_path):
    """下载文件 (已存在则跳过), 先写 .part 临时文件再重命名, 防止残留损坏文件。"""
    if os.path.exists(save_path):
        print(f">>> 已存在, 跳过下载: {save_path}")
        return
    tmp_path = save_path + ".part"
    print(f">>> 开始下载: {url}")
    print(f"    保存至: {save_path}")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, \
                open(tmp_path, "wb") as f:
            total = int(resp.headers.get("Content-Length", 0))
            received = 0
            while True:
                chunk = resp.read(1024 * 256)          # 256KB 每块
                if not chunk:
                    break
                f.write(chunk)
                received += len(chunk)
                if total > 0:
                    percent = received * 100 // total
                    print(f"\r    进度: {percent:3d}% "
                          f"({received / 1024 / 1024:.1f} / "
                          f"{total / 1024 / 1024:.1f} MB)",
                          end="", flush=True)
        print()
        os.replace(tmp_path, save_path)                # 下载完整后再重命名
        print(f">>> 下载完成。")
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise RuntimeError(f"下载失败: {url}\n{e}\n"
                           f"可手动下载后放到对应路径, 再重新运行本脚本。") from e


def extract_tgz(tgz_path, dest_dir):
    """解压 tgz (目标目录已存在则跳过)。"""
    done_flag = os.path.join(dest_dir, "jpg")
    if os.path.isdir(done_flag):
        print(f">>> 已解压, 跳过: {dest_dir}")
        return
    print(f">>> 解压 {tgz_path} -> {dest_dir} ...")
    os.makedirs(dest_dir, exist_ok=True)
    with tarfile.open(tgz_path, "r:gz") as tar:
        try:
            tar.extractall(dest_dir, filter="data")   # Python 3.12+ 推荐
        except TypeError:
            tar.extractall(dest_dir)                  # Python 3.9 兼容
    print(f">>> 解压完成。")


def organize(download_dir, out_dir, keep_archive):
    """按官方划分将图片复制到 {train,val,test}/class_XXX/ 目录。

    Raises:
        ImportError: 未安装 scipy (读取 .mat 标注需要)。
    """
    try:
        from scipy.io import loadmat
    except ImportError as e:
        raise ImportError(
            "本脚本需要 scipy 读取 .mat 标注文件, 请先安装: pip install scipy") from e

    # ---------- 读取标注 ----------
    labels_path = os.path.join(download_dir, "imagelabels.mat")
    setid_path = os.path.join(download_dir, "setid.mat")
    labels = loadmat(labels_path)["labels"][0]         # [8189], 取值 1~102
    splits = {
        "train": loadmat(setid_path)["trnid"][0],      # [1020]
        "val": loadmat(setid_path)["valid"][0],        # [1020]
        "test": loadmat(setid_path)["tstid"][0],       # [6149]
    }

    jpg_dir = os.path.join(download_dir, "102flowers", "jpg")
    if not os.path.isdir(jpg_dir):
        raise FileNotFoundError(f"未找到图片目录: {jpg_dir}\n"
                                f"请确认压缩包已正确解压。")

    # ---------- 逐划分复制 ----------
    for split_name, ids in splits.items():
        split_dir = os.path.join(out_dir, split_name)
        os.makedirs(split_dir, exist_ok=True)
        copied = 0
        for img_id in ids:
            src = os.path.join(jpg_dir, f"image_{int(img_id):05d}.jpg")
            if not os.path.isfile(src):
                print(f"!!! 警告: 缺少图片, 跳过: {src}")
                continue
            label = int(labels[int(img_id) - 1])       # 1~102
            class_name = f"class_{label:03d}"
            class_dir = os.path.join(split_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
            dst = os.path.join(class_dir, os.path.basename(src))
            if not os.path.exists(dst):                # 断点续传: 已存在则跳过
                shutil.copy2(src, dst)
            copied += 1
        print(f">>> {split_name}: {copied} 张图片已就绪。")

    # ---------- 统计类别数 ----------
    for split_name in splits:
        split_dir = os.path.join(out_dir, split_name)
        num_classes = len([d for d in os.listdir(split_dir)
                           if os.path.isdir(os.path.join(split_dir, d))])
        print(f"    {split_dir}: {num_classes} 个类别")
    print(">>> 数据集整理完成, 可运行: python train.py")

    # ---------- 可选: 清理压缩包与解压目录 ----------
    if not keep_archive:
        try:
            tgz = os.path.join(download_dir, "102flowers.tgz")
            if os.path.exists(tgz):
                os.remove(tgz)
                print(f">>> 已删除压缩包: {tgz}")
            extracted = os.path.join(download_dir, "102flowers")
            if os.path.isdir(extracted):
                shutil.rmtree(extracted)
                print(f">>> 已删除解压目录: {extracted}")
        except Exception as e:
            print(f"!!! 清理失败 (不影响数据集使用): {e}")


def run_prepare(args):
    """执行 prepare 步骤 (原 prepare_flowers102.py 行为)。"""
    os.makedirs(args.download_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    # ---------- 1. 下载 ----------
    download(URLS["images"], os.path.join(args.download_dir, "102flowers.tgz"))
    download(URLS["labels"], os.path.join(args.download_dir, "imagelabels.mat"))
    download(URLS["setid"], os.path.join(args.download_dir, "setid.mat"))

    # ---------- 2. 解压 ----------
    extract_tgz(os.path.join(args.download_dir, "102flowers.tgz"),
                os.path.join(args.download_dir, "102flowers"))

    # ---------- 3. 整理 ----------
    organize(args.download_dir, args.out_dir, args.keep_archive)


# ============================ 步骤 2: 分层重划 ============================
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


def run_split(args, data_root):
    """执行 split 步骤 (原 resplit_dataset.py 行为)。"""
    ratio = {"val": args.val_ratio, "test": args.test_ratio}
    if ratio["val"] + ratio["test"] >= 1:
        raise ValueError("val-ratio + test-ratio 必须小于 1")

    print(f"[1/4] 扫描 {data_root} 下的 {args.source_splits} ...")
    pool = merge_pools(args.source_splits, data_root)
    if not pool:
        raise RuntimeError(f"{data_root} 下没有找到任何类别图片")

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
        backup = os.path.join(os.path.dirname(data_root.rstrip("\\/")),
                              f"data_backup_{time.strftime('%Y%m%d_%H%M%S')}")
        print(f"[3/4] 备份原数据: {data_root} -> {backup}")
        shutil.move(data_root, backup)
        output_root = data_root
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


# ============================ 步骤 3: 哈希去重 ============================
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


def run_dedupe(args, data_root):
    """执行 dedupe 步骤 (原 dedupe_dataset.py 行为)。"""
    print(f"[1/3] 扫描: {data_root}")
    images = collect_split_images(data_root)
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
    images = collect_split_images(data_root)
    for split in SPLITS:
        print(f"      {split:<6} 类别数={len({c for c, _ in images[split]}):<4} "
              f"图片数={len(images[split])}")

    # 复核: 去重后不应再有任何重复
    groups = build_hash_index(images)
    print(f"复核: 剩余重复哈希组数 = {len(groups)} "
          f"({'通过' if not groups else '仍有重复, 需人工检查'})")
    print(f"备份目录: {backup_root}")


# ============================ 主流程 ============================
def build_parser():
    parser = argparse.ArgumentParser(
        description="数据集准备统一入口: 下载整理 / 分层重划 / 哈希去重")
    parser.add_argument("--step", choices=["prepare", "split", "dedupe", "all"],
                        default="all",
                        help="执行步骤, 默认 all (prepare -> split -> dedupe)")
    # ---- prepare 参数 (沿用 prepare_flowers102.py) ----
    parser.add_argument("--download-dir", type=str,
                        default=os.path.join(BASE_DIR, "downloads"),
                        help="[prepare] 下载与解压的临时目录")
    parser.add_argument("--out-dir", type=str,
                        default=os.path.join(BASE_DIR, "data"),
                        help="[prepare] 整理后的数据集输出目录 (ImageFolder 格式)")
    parser.add_argument("--keep-archive", action="store_true",
                        help="[prepare] 整理完成后保留压缩包与解压目录 (默认删除)")
    # ---- split 参数 (沿用 resplit_dataset.py) ----
    parser.add_argument("--data-root", default=None,
                        help="[split/dedupe] 数据集根目录; split 默认 <项目>/data, "
                             "dedupe 默认 <项目>/data_v2")
    parser.add_argument("--source-splits", nargs="+",
                        default=["train", "val", "test"],
                        help="[split] 参与合并的原始子集名, 默认 train val test")
    parser.add_argument("--output-root", default=os.path.join(PROJECT_ROOT, "data_v2"),
                        help="[split] 输出根目录, 默认 <项目>/data_v2")
    parser.add_argument("--in-place", action="store_true",
                        help="[split] 直接覆盖原 data/ 目录 (会先备份为 data_backup_<时间戳>)")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="[split] 验证集比例")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="[split] 测试集比例")
    parser.add_argument("--min-images", type=int, default=3,
                        help="[split] 参与划分的类别每类最少图片数, 不足则跳过该类别")
    parser.add_argument("--seed", type=int, default=42, help="[split] 划分随机种子")
    # ---- dedupe 参数 (沿用 dedupe_dataset.py) ----
    parser.add_argument("--apply", action="store_true",
                        help="[dedupe] 执行移除 (文件先备份到 _dedup_backup/<时间戳>/)")
    return parser


def main():
    args = build_parser().parse_args()

    if args.step in ("prepare", "all"):
        run_prepare(args)
    split_root = args.data_root or os.path.join(PROJECT_ROOT, "data")
    if args.step in ("split", "all"):
        run_split(args, split_root)
    if args.step == "dedupe":
        run_dedupe(args, args.data_root or os.path.join(PROJECT_ROOT, "data_v2"))
    elif args.step == "all":
        # all 模式下, 对刚划分出的目录去重 (in_place 时即原 data 目录)
        run_dedupe(args, split_root if args.in_place else args.output_root)


if __name__ == "__main__":
    main()
