from collections import Counter
from dataclasses import dataclass
from typing import Iterable, List


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
CLS_TOKEN = "<cls>"


@dataclass
class Vocabulary:
    """通用词汇表：支持构建、编码、解码。"""

    min_freq: int = 1
    max_size: int | None = None

    def __post_init__(self) -> None:
        self.token_to_idx = {
            PAD_TOKEN: 0,
            UNK_TOKEN: 1,
            CLS_TOKEN: 2,
        }
        self.idx_to_token = [PAD_TOKEN, UNK_TOKEN, CLS_TOKEN]
        self.freqs = Counter()

    @property
    def pad_idx(self) -> int:
        return self.token_to_idx[PAD_TOKEN]

    @property
    def unk_idx(self) -> int:
        return self.token_to_idx[UNK_TOKEN]

    @property
    def cls_idx(self) -> int:
        return self.token_to_idx[CLS_TOKEN]

    def __len__(self) -> int:
        return len(self.idx_to_token)

    def build(self, tokenized_texts: Iterable[List[str]]) -> None:
        for tokens in tokenized_texts:
            self.freqs.update(tokens)

        # 过滤低频词，再按频次排序，最后截断 max_size
        candidates = [
            (tok, freq)
            for tok, freq in self.freqs.items()
            if freq >= self.min_freq and tok not in self.token_to_idx
        ]
        candidates.sort(key=lambda x: x[1], reverse=True)

        if self.max_size is not None:
            reserved = len(self.idx_to_token)
            candidates = candidates[: max(0, self.max_size - reserved)]

        for tok, _ in candidates:
            self.token_to_idx[tok] = len(self.idx_to_token)
            self.idx_to_token.append(tok)

    def encode(self, tokens: List[str], max_len: int, add_cls: bool = True) -> List[int]:
        # 统一在序列首部添加 <cls>
        if add_cls:
            tokens = [CLS_TOKEN] + tokens

        ids = [self.token_to_idx.get(tok, self.unk_idx) for tok in tokens]

        # 长度对齐：超长截断，不足补 pad
        if len(ids) > max_len:
            ids = ids[:max_len]
        else:
            ids = ids + [self.pad_idx] * (max_len - len(ids))
        return ids

    def decode(self, ids: List[int]) -> List[str]:
        return [self.idx_to_token[i] if 0 <= i < len(self.idx_to_token) else UNK_TOKEN for i in ids]
