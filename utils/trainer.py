from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from utils.metrics import calculate_metrics, save_confusion_matrix


class Trainer:
    """通用训练器：支持 AMP、早停、日志记录、曲线保存与测试评估。"""

    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        num_classes: int,
        learning_rate: float,
        weight_decay: float,
        max_epochs: int,
        patience: int,
        checkpoint_dir: Path,
        figure_dir: Path,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.model_name = model_name
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.device = device

        self.checkpoint_dir = checkpoint_dir
        self.figure_dir = figure_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.figure_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.criterion = nn.BCEWithLogitsLoss() if num_classes == 2 else nn.CrossEntropyLoss()

        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.best_model_path = self.checkpoint_dir / f"{self.model_name}_best.pt"

    def _compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.num_classes == 2:
            labels = labels.float().unsqueeze(1)
            return self.criterion(logits, labels)
        return self.criterion(logits, labels)

    def _logits_to_pred(self, logits: torch.Tensor) -> torch.Tensor:
        if self.num_classes == 2:
            probs = torch.sigmoid(logits.squeeze(1))
            return (probs >= 0.5).long()
        return torch.argmax(logits, dim=1)

    def _run_one_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        self.model.train()

        total_loss = 0.0
        total_correct = 0
        total_count = 0

        for input_ids, labels in train_loader:
            input_ids = input_ids.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=self.use_amp):
                logits = self.model(input_ids)
                loss = self._compute_loss(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            preds = self._logits_to_pred(logits)
            total_loss += loss.item() * labels.size(0)
            total_correct += (preds == labels).sum().item()
            total_count += labels.size(0)

        return {
            "loss": total_loss / max(total_count, 1),
            "acc": total_correct / max(total_count, 1),
        }

    @torch.no_grad()
    def _evaluate_loader(self, data_loader: DataLoader) -> Dict[str, object]:
        self.model.eval()

        total_loss = 0.0
        total_correct = 0
        total_count = 0

        y_true: List[int] = []
        y_pred: List[int] = []

        for input_ids, labels in data_loader:
            input_ids = input_ids.to(self.device)
            labels = labels.to(self.device)

            with torch.cuda.amp.autocast(enabled=self.use_amp):
                logits = self.model(input_ids)
                loss = self._compute_loss(logits, labels)

            preds = self._logits_to_pred(logits)

            total_loss += loss.item() * labels.size(0)
            total_correct += (preds == labels).sum().item()
            total_count += labels.size(0)

            y_true.extend(labels.tolist())
            y_pred.extend(preds.tolist())

        return {
            "loss": total_loss / max(total_count, 1),
            "acc": total_correct / max(total_count, 1),
            "y_true": y_true,
            "y_pred": y_pred,
        }

    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, List[float]]:
        history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

        best_val_acc = -1.0
        patience_count = 0

        for epoch in range(1, self.max_epochs + 1):
            train_metrics = self._run_one_epoch(train_loader)
            val_metrics = self._evaluate_loader(val_loader)

            history["train_loss"].append(train_metrics["loss"])
            history["train_acc"].append(train_metrics["acc"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc"].append(val_metrics["acc"])

            print(
                f"[{self.model_name}] Epoch {epoch:02d}/{self.max_epochs} | "
                f"Train Loss {train_metrics['loss']:.4f} Acc {train_metrics['acc']:.4f} | "
                f"Val Loss {val_metrics['loss']:.4f} Acc {val_metrics['acc']:.4f}"
            )

            if val_metrics["acc"] > best_val_acc:
                best_val_acc = val_metrics["acc"]
                patience_count = 0
                torch.save(self.model.state_dict(), self.best_model_path)
            else:
                patience_count += 1

            # 早停：验证集准确率连续 patience 轮不提升则停止
            if patience_count >= self.patience:
                print(f"[{self.model_name}] 触发早停：验证集准确率连续 {self.patience} 轮不提升")
                break

        self._save_learning_curves(history)
        return history

    def _save_learning_curves(self, history: Dict[str, Sequence[float]]) -> None:
        epochs = list(range(1, len(history["train_loss"]) + 1))

        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, history["train_loss"], label="Train Loss")
        plt.plot(epochs, history["val_loss"], label="Val Loss")
        plt.title(f"{self.model_name} Loss Curve")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(epochs, history["train_acc"], label="Train Acc")
        plt.plot(epochs, history["val_acc"], label="Val Acc")
        plt.title(f"{self.model_name} Acc Curve")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()

        plt.tight_layout()
        save_path = self.figure_dir / f"{self.model_name}_curves.png"
        plt.savefig(save_path, dpi=200)
        plt.close()

    @torch.no_grad()
    def test(self, test_loader: DataLoader, class_names: Sequence[str]) -> Dict[str, float]:
        # 测试前加载最佳权重
        if self.best_model_path.exists():
            self.model.load_state_dict(torch.load(self.best_model_path, map_location=self.device))

        test_out = self._evaluate_loader(test_loader)
        y_true = test_out["y_true"]
        y_pred = test_out["y_pred"]

        metrics = calculate_metrics(y_true=y_true, y_pred=y_pred, num_classes=self.num_classes)

        cm_path = self.figure_dir / f"{self.model_name}_confusion_matrix.png"
        save_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            class_names=class_names,
            save_path=cm_path,
            title=f"{self.model_name} Confusion Matrix",
        )

        return metrics
