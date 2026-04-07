from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import nltk
import torch
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from preprocess.vocab import Vocabulary


@dataclass
class IMDBSample:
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


def _ensure_nltk_resource() -> None:
    needed = ["punkt", "stopwords"]
    for pkg in needed:
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            try:
                nltk.data.find(f"corpora/{pkg}")
            except LookupError:
                nltk.download(pkg)


def _read_imdb_files(imdb_dir: Path) -> List[IMDBSample]:
    """
    兼容两种常见结构：
    1) aclImdb/train/pos, aclImdb/train/neg, aclImdb/test/pos, aclImdb/test/neg
    2) imdb/pos, imdb/neg
    """
    samples: List[IMDBSample] = []

    txt_files = list(imdb_dir.rglob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"未在 {imdb_dir} 下找到 IMDB 文本文件 (*.txt)")

    for fp in txt_files:
        parent_name = fp.parent.name.lower()
        if parent_name == "pos":
            label = 1
        elif parent_name == "neg":
            label = 0
        else:
            # 忽略无关目录
            continue
        text = fp.read_text(encoding="utf-8", errors="ignore")
        samples.append(IMDBSample(text=text, label=label))

    if not samples:
        raise RuntimeError("检测到 txt 文件，但未在 pos/neg 目录中找到有效样本。")
    return samples


def _tokenize_imdb_text(text: str, stop_words: set[str]) -> List[str]:
    # 任务要求：英文小写 + NLTK 分词 + 停用词过滤
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha()]
    tokens = [t for t in tokens if t not in stop_words]
    return tokens


def build_imdb_dataloaders(
    imdb_dir: Path,
    batch_size: int,
    max_len: int,
    min_freq: int,
    max_vocab_size: int,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> Tuple[DataLoader, DataLoader, DataLoader, Vocabulary]:
    _ensure_nltk_resource()

    samples = _read_imdb_files(imdb_dir)
    stop_words = set(stopwords.words("english"))

    tokenized = [_tokenize_imdb_text(s.text, stop_words) for s in samples]
    labels = [s.label for s in samples]

    # 先拆 train 与临时集，再将临时集拆 val/test，严格满足 70/10/20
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

    return train_loader, val_loader, test_loader, vocab
