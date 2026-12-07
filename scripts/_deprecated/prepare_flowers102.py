# -*- coding: utf-8 -*-
"""
Oxford Flowers102 数据集下载与整理脚本
=========================================

功能:
    1. 下载官方 102flowers.tgz (约 330MB) 与 imagelabels.mat / setid.mat;
    2. 解压并按官方划分 (train 1020 / val 1020 / test 6149 张) 整理为
       ImageFolder 格式: out_dir/{train,val,test}/class_XXX/*.jpg;
    3. 支持断点续传 (已下载/已复制的文件自动跳过)。

使用方法 (需额外安装 scipy: pip install scipy):
    python scripts/prepare_flowers102.py
    python scripts/prepare_flowers102.py --download-dir downloads --out-dir data
    python scripts/prepare_flowers102.py --keep-archive   # 整理后保留压缩包

说明:
    - 类别名为 class_001 ~ class_102 (Oxford 官方无类别花名, 用编号代替);
    - 标签为 1~102, 整理时减 1 转为 0~101, 与按文件夹字母序编号的
      类别映射一致 (class_001 -> 0, ..., class_102 -> 101)。
"""

import argparse
import os
import shutil
import tarfile
import urllib.request

# 项目根目录 (scripts/ 的上一级)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Oxford Flowers102 官方下载地址
URLS = {
    "images": "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz",
    "labels": "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat",
    "setid": "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/setid.mat",
}

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ============================ 下载与解压 ============================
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


# ============================ 整理为 ImageFolder ============================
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


# ============================ 主流程 ============================
def main():
    parser = argparse.ArgumentParser(
        description="Oxford Flowers102 数据集下载与整理 (ImageFolder 格式)")
    parser.add_argument("--download-dir", type=str,
                        default=os.path.join(BASE_DIR, "downloads"),
                        help="下载与解压的临时目录")
    parser.add_argument("--out-dir", type=str,
                        default=os.path.join(BASE_DIR, "data"),
                        help="整理后的数据集输出目录 (ImageFolder 格式)")
    parser.add_argument("--keep-archive", action="store_true",
                        help="整理完成后保留压缩包与解压目录 (默认删除)")
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
