from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


@dataclass
class Config:
    """统一实验配置：通过 dataset_name 切换 IMDB / THUCNews。"""

    # 数据集切换："imdb" 或 "thucnews"
    dataset_name: str = "imdb"

    # 基础路径
    project_root: Path = Path(__file__).resolve().parent
    data_dir: Path = project_root / "data"
    output_dir: Path = project_root / "outputs"

    # 训练超参数（所有模型保持一致，保证公平对比）
    batch_size: int = 32
    max_epochs: int = 20
    learning_rate: float = 5e-5
    weight_decay: float = 1e-2
    dropout: float = 0.1
    early_stop_patience: int = 3

    # 模型公共超参数
    embed_dim: int = 256
    ff_hidden_dim: int = 512
    num_layers: int = 4
    num_heads: int = 8

    # 词表与数据
    min_freq: int = 2
    max_vocab_size: int = 50000
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    test_ratio: float = 0.2

    # 序列长度
    imdb_max_len: int = 256
    thuc_max_len: int = 128

    # 随机种子
    seed: int = 42

    # 输出文件夹名称
    ckpt_dirname: str = "checkpoints"
    fig_dirname: str = "figures"

    # 可选：启用卷积增强（默认关闭）
    enable_conv_enhance: bool = False

    # 模型名称映射（用于主流程展示）
    model_names: Dict[str, str] = field(
        default_factory=lambda: {
            "base_transformer": "基础Transformer",
            "light_transformer": "改进1-精简Transformer",
            "enhanced_position_transformer": "改进2-增强位置信息Transformer",
            "bilstm": "BiLSTM",
        }
    )

    @property
    def dataset_dir(self) -> Path:
        return self.data_dir / self.dataset_name

    @property
    def max_len(self) -> int:
        if self.dataset_name.lower() == "imdb":
            return self.imdb_max_len
        return self.thuc_max_len

    @property
    def num_classes(self) -> int:
        if self.dataset_name.lower() == "imdb":
            return 2
        return 5

    @property
    def run_output_dir(self) -> Path:
        return self.output_dir / self.dataset_name

    @property
    def checkpoint_dir(self) -> Path:
        return self.run_output_dir / self.ckpt_dirname

    @property
    def figure_dir(self) -> Path:
        return self.run_output_dir / self.fig_dirname


config = Config()
