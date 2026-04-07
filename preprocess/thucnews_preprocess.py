from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import jieba
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from preprocess.vocab import Vocabulary


@dataclass
class THUCSample:
    text: str
    label: int


class TextClassificationDataset(Dataset):
    """将编码后的文本和标签封装为可直接训练的 Dataset。"""

    def __init__(self, input_ids: List[List[int]], labels: List[int]) -> None:
        self.input_ids = torch.tensor(input_ids, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return self.input_ids[idx], self.labels[idx]


def _read_stopwords(stopwords_file: Path) -> set[str]:
    if stopwords_file.exists():
        return set(
            line.strip() for line in stopwords_file.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()
        )
    # 若用户未提供停用词表，使用一个很小的默认集合
    return {"的", "了", "和", "是", "在", "就", "都", "而", "及", "与"}


def _read_thucnews_files(thuc_dir: Path, max_classes: int = 5) -> Tuple[List[str], List[int], List[str]]:
    """
    THUCNews 常见结构：thucnews/类别名/*.txt
    要求五分类：默认按目录名字典序取前 5 个类别。
    """
    class_dirs = sorted([p for p in thuc_dir.iterdir() if p.is_dir()])
    if not class_dirs:
        raise FileNotFoundError(f"未在 {thuc_dir} 下找到类别目录。")

    selected_class_dirs = class_dirs[:max_classes]
    class_names = [p.name for p in selected_class_dirs]

    texts: List[str] = []
    labels: List[int] = []

    for label, cdir in enumerate(selected_class_dirs):
        for fp in cdir.rglob("*.txt"):
            text = fp.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                texts.append(text)
                labels.append(label)

    if not texts:
        raise RuntimeError("THUCNews 目录存在，但未读取到有效文本样本。")

    return texts, labels, class_names


def _tokenize_thuc_text(text: str, stop_words: set[str]) -> List[str]:
    # 任务要求：jieba 分词 + 中文停用词过滤
    tokens = jieba.lcut(text)
    tokens = [t.strip() for t in tokens if t.strip()]
    tokens = [t for t in tokens if t not in stop_words]
    return tokens


def build_thucnews_dataloaders(
    thuc_dir: Path,
    batch_size: int,
    max_len: int,
    min_freq: int,
    max_vocab_size: int,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[DataLoader, DataLoader, DataLoader, Vocabulary, List[str]]:
    stop_words = _read_stopwords(thuc_dir / "stopwords.txt")
    texts, labels, class_names = _read_thucnews_files(thuc_dir, max_classes=5)
    tokenized = [_tokenize_thuc_text(t, stop_words) for t in texts]

    # 严格 70/10/20 划分
    x_train, x_tmp, y_train, y_tmp = train_test_split(
        tokenized,
        labels,
        test_size=(1 - train_ratio),
        random_state=seed,
        stratify=labels,
    )
    val_portion_in_tmp = val_ratio / (val_ratio + (1 - train_ratio - val_ratio))
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp,
        y_tmp,
        test_size=(1 - val_portion_in_tmp),
        random_state=seed,
        stratify=y_tmp,
    )

    vocab = Vocabulary(min_freq=min_freq, max_size=max_vocab_size)
    vocab.build(x_train)

    train_ids = [vocab.encode(tokens, max_len=max_len, add_cls=True) for tokens in x_train]
    val_ids = [vocab.encode(tokens, max_len=max_len, add_cls=True) for tokens in x_val]
    test_ids = [vocab.encode(tokens, max_len=max_len, add_cls=True) for tokens in x_test]

    train_ds = TextClassificationDataset(train_ids, y_train)
    val_ds = TextClassificationDataset(val_ids, y_val)
    test_ds = TextClassificationDataset(test_ids, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, vocab, class_names
