from __future__ import annotations

import argparse
import shutil
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve


IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def download_file(url: str, save_path: Path) -> None:
    if save_path.exists():
        print(f"已存在文件，跳过下载: {save_path}")
        return
    print(f"开始下载: {url}")
    urlretrieve(url, save_path)
    print(f"下载完成: {save_path}")


def extract_tar_gz(tar_path: Path, target_dir: Path) -> None:
    print(f"开始解压: {tar_path}")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(target_dir)
    print(f"解压完成: {target_dir}")


def extract_zip(zip_path: Path, target_dir: Path) -> None:
    print(f"开始解压: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    print(f"解压完成: {target_dir}")


def prepare_imdb(project_root: Path, force: bool = False) -> None:
    """IMDB 自动下载并整理到 data/imdb。"""
    data_root = project_root / "data" / "imdb"
    ensure_dir(data_root)

    tar_path = data_root / "aclImdb_v1.tar.gz"
    imdb_root = data_root / "aclImdb"

    if force and imdb_root.exists():
        print(f"force 模式：删除旧目录 {imdb_root}")
        shutil.rmtree(imdb_root)

    download_file(IMDB_URL, tar_path)

    if not imdb_root.exists():
        extract_tar_gz(tar_path, data_root)
    else:
        print(f"检测到已解压目录，跳过解压: {imdb_root}")

    # 校验关键目录
    needed = [
        imdb_root / "train" / "pos",
        imdb_root / "train" / "neg",
        imdb_root / "test" / "pos",
        imdb_root / "test" / "neg",
    ]
    for d in needed:
        if not d.exists():
            raise FileNotFoundError(f"IMDB 目录结构异常，缺少: {d}")

    print("IMDB 数据集准备完成。")


def _find_class_dirs(root: Path) -> list[Path]:
    return sorted([p for p in root.iterdir() if p.is_dir() and not p.name.startswith("__")])


def _copy_tree(src: Path, dst: Path) -> None:
    ensure_dir(dst)
    for file in src.rglob("*.txt"):
        rel = file.relative_to(src)
        out_file = dst / rel
        ensure_dir(out_file.parent)
        shutil.copy2(file, out_file)


def prepare_thucnews(
    project_root: Path,
    thuc_zip: Path | None = None,
    thuc_dir: Path | None = None,
    keep_classes: int = 5,
    force: bool = False,
) -> None:
    """
    THUCNews 准备方式：
    1) 传 --thuc-zip: 自动解压
    2) 传 --thuc-dir: 使用本地已解压目录

    会将前 keep_classes 个类别（按目录名排序）复制到 data/thucnews 下。
    """
    dst_root = project_root / "data" / "thucnews"
    ensure_dir(dst_root)

    tmp_extract_root = project_root / "data" / "_thuc_tmp_extract"

    if force:
        for p in dst_root.iterdir():
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()

    source_root: Path | None = None

    if thuc_zip is not None:
        if not thuc_zip.exists():
            raise FileNotFoundError(f"THUCNews 压缩包不存在: {thuc_zip}")
        if tmp_extract_root.exists():
            shutil.rmtree(tmp_extract_root)
        ensure_dir(tmp_extract_root)
        extract_zip(thuc_zip, tmp_extract_root)

        # 压缩包常见为外层目录包裹，这里自动下探到第一个含有类别子目录的位置
        candidates = [tmp_extract_root] + [p for p in tmp_extract_root.rglob("*") if p.is_dir()]
        for c in candidates:
            class_dirs = _find_class_dirs(c)
            if class_dirs:
                txt_cnt = sum(1 for d in class_dirs for _ in d.rglob("*.txt"))
                if txt_cnt > 0:
                    source_root = c
                    break

    elif thuc_dir is not None:
        if not thuc_dir.exists():
            raise FileNotFoundError(f"THUCNews 目录不存在: {thuc_dir}")
        source_root = thuc_dir

    if source_root is None:
        raise ValueError("请提供 --thuc-zip 或 --thuc-dir 之一。")

    class_dirs = _find_class_dirs(source_root)
    class_dirs = [d for d in class_dirs if any(d.rglob("*.txt"))]
    if not class_dirs:
        raise RuntimeError(f"在 {source_root} 下未找到有效类别目录（包含 txt 文件）。")

    selected = class_dirs[:keep_classes]
    print("THUCNews 选用类别:")
    for d in selected:
        print(f"- {d.name}")

    for cdir in selected:
        _copy_tree(cdir, dst_root / cdir.name)

    if tmp_extract_root.exists():
        shutil.rmtree(tmp_extract_root)

    # 生成一个基础停用词文件（若不存在）
    stop_file = dst_root / "stopwords.txt"
    if not stop_file.exists():
        stop_file.write_text("的\n了\n和\n是\n在\n就\n都\n而\n及\n与\n", encoding="utf-8")

    print("THUCNews 数据集准备完成。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="一键准备 IMDB / THUCNews 数据集")
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["all", "imdb", "thucnews"],
        help="选择要准备的数据集",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="项目根目录（默认自动识别）",
    )
    parser.add_argument("--thuc-zip", type=Path, default=None, help="THUCNews 压缩包路径（zip）")
    parser.add_argument("--thuc-dir", type=Path, default=None, help="THUCNews 已解压目录路径")
    parser.add_argument("--keep-classes", type=int, default=5, help="THUCNews 保留类别数（默认5）")
    parser.add_argument("--force", action="store_true", help="强制覆盖已有数据")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.dataset in ("all", "imdb"):
        prepare_imdb(project_root=args.project_root, force=args.force)

    if args.dataset in ("all", "thucnews"):
        prepare_thucnews(
            project_root=args.project_root,
            thuc_zip=args.thuc_zip,
            thuc_dir=args.thuc_dir,
            keep_classes=args.keep_classes,
            force=args.force,
        )

    print("全部任务完成。")


if __name__ == "__main__":
    main()
