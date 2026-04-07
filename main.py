from __future__ import annotations

import random
from pathlib import Path
from time import time
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from config import config
from models.improvements import build_enhanced_position_transformer, build_lightweight_transformer
from models.lstm import BiLSTMTextClassifier
from models.transformer import TransformerTextClassifier
from preprocess.imdb_preprocess import build_imdb_dataloaders
from preprocess.thucnews_preprocess import build_thucnews_dataloaders
from utils.metrics import count_parameters, format_metric
from utils.trainer import Trainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_data(cfg) -> tuple:
    if cfg.dataset_name.lower() == "imdb":
        train_loader, val_loader, test_loader, vocab = build_imdb_dataloaders(
            imdb_dir=cfg.dataset_dir,
            batch_size=cfg.batch_size,
            max_len=cfg.max_len,
            min_freq=cfg.min_freq,
            max_vocab_size=cfg.max_vocab_size,
            train_ratio=cfg.train_ratio,
            val_ratio=cfg.val_ratio,
            seed=cfg.seed,
        )
        class_names = ["neg", "pos"]
        return train_loader, val_loader, test_loader, vocab, class_names

    if cfg.dataset_name.lower() == "thucnews":
        train_loader, val_loader, test_loader, vocab, class_names = build_thucnews_dataloaders(
            thuc_dir=cfg.dataset_dir,
            batch_size=cfg.batch_size,
            max_len=cfg.max_len,
            min_freq=cfg.min_freq,
            max_vocab_size=cfg.max_vocab_size,
            train_ratio=cfg.train_ratio,
            val_ratio=cfg.val_ratio,
            seed=cfg.seed,
        )
        return train_loader, val_loader, test_loader, vocab, class_names

    raise ValueError("dataset_name 仅支持 'imdb' 或 'thucnews'")


def build_models(cfg, vocab_size: int, pad_idx: int) -> Dict[str, torch.nn.Module]:
    base = TransformerTextClassifier(
        vocab_size=vocab_size,
        num_classes=cfg.num_classes,
        pad_idx=pad_idx,
        embed_dim=cfg.embed_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        ff_hidden_dim=cfg.ff_hidden_dim,
        dropout=cfg.dropout,
        max_len=cfg.max_len,
        pos_encoding_type="sinusoidal",
        use_relative_position_bias=False,
    )

    light = build_lightweight_transformer(
        vocab_size=vocab_size,
        num_classes=cfg.num_classes,
        pad_idx=pad_idx,
        embed_dim=cfg.embed_dim,
        ff_hidden_dim=cfg.ff_hidden_dim,
        dropout=cfg.dropout,
        max_len=cfg.max_len,
    )

    enhanced = build_enhanced_position_transformer(
        vocab_size=vocab_size,
        num_classes=cfg.num_classes,
        pad_idx=pad_idx,
        embed_dim=cfg.embed_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        ff_hidden_dim=cfg.ff_hidden_dim,
        dropout=cfg.dropout,
        max_len=cfg.max_len,
    )

    bilstm = BiLSTMTextClassifier(
        vocab_size=vocab_size,
        num_classes=cfg.num_classes,
        pad_idx=pad_idx,
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.embed_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    )

    return {
        "base_transformer": base,
        "light_transformer": light,
        "enhanced_position_transformer": enhanced,
        "bilstm": bilstm,
    }


def save_comparison_curves(histories: Dict[str, Dict[str, List[float]]], save_path: Path) -> None:
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    for name, hist in histories.items():
        epochs = range(1, len(hist["val_acc"]) + 1)
        plt.plot(epochs, hist["val_acc"], label=name)
    plt.title("Validation Accuracy Comparison")
    plt.xlabel("Epoch")
    plt.ylabel("Val Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    for name, hist in histories.items():
        epochs = range(1, len(hist["train_loss"]) + 1)
        plt.plot(epochs, hist["train_loss"], label=name)
    plt.title("Train Loss Comparison")
    plt.xlabel("Epoch")
    plt.ylabel("Train Loss")
    plt.legend()

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()


def main() -> None:
    set_seed(config.seed)
    config.run_output_dir.mkdir(parents=True, exist_ok=True)
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config.figure_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前设备: {device}")
    print(f"当前数据集: {config.dataset_name}")

    train_loader, val_loader, test_loader, vocab, class_names = prepare_data(config)
    models = build_models(config, vocab_size=len(vocab), pad_idx=vocab.pad_idx)

    histories: Dict[str, Dict[str, List[float]]] = {}
    results = []

    for key, model in models.items():
        show_name = config.model_names.get(key, key)
        params = count_parameters(model)
        print("=" * 90)
        print(f"开始训练: {show_name}")
        print(f"模型参数量: {params:,}")

        trainer = Trainer(
            model=model,
            model_name=key,
            num_classes=config.num_classes,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            max_epochs=config.max_epochs,
            patience=config.early_stop_patience,
            checkpoint_dir=config.checkpoint_dir,
            figure_dir=config.figure_dir,
            device=device,
        )

        start = time()
        history = trainer.train(train_loader, val_loader)
        test_metrics = trainer.test(test_loader, class_names=class_names)
        elapsed = time() - start

        histories[key] = history
        results.append(
            {
                "model_key": key,
                "model_name": show_name,
                "params": params,
                "accuracy": test_metrics["accuracy"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
                "train_time_sec": elapsed,
            }
        )

        print(
            f"[{show_name}] Test -> "
            f"Acc {format_metric(test_metrics['accuracy'])}, "
            f"Prec {format_metric(test_metrics['precision'])}, "
            f"Recall {format_metric(test_metrics['recall'])}, "
            f"F1 {format_metric(test_metrics['f1'])}"
        )

    # 结果表格输出并保存
    df = pd.DataFrame(results)
    csv_path = config.run_output_dir / "result_comparison.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print("\n最终对比结果:")
    print(df.to_string(index=False))
    print(f"\n结果已保存: {csv_path}")

    # 绘制所有模型训练曲线对比
    compare_curve_path = config.figure_dir / "all_models_curve_comparison.png"
    save_comparison_curves(histories, compare_curve_path)
    print(f"训练曲线对比图已保存: {compare_curve_path}")


if __name__ == "__main__":
    main()
