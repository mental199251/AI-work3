# Transformer 文本分类实验项目（简化版）

本项目根据实验任务书实现了一个可复现实验框架，支持：

- 英文 IMDB 二分类
- 中文 THUCNews 五分类

并提供以下模型对比：

- 基础 Transformer（手写自注意力 + 多头注意力 + Encoder）
- 改进1：精简 Transformer（层数与头数减少）
- 改进2：增强位置信息 Transformer（可学习位置编码 + 相对位置偏置）
- BiLSTM 对比模型

---

## 1. 项目结构

transformer_text_cls/
├── config.py
├── data/
│   ├── imdb/
│   └── thucnews/
├── preprocess/
│   ├── imdb_preprocess.py
│   ├── thucnews_preprocess.py
│   └── vocab.py
├── models/
│   ├── transformer.py
│   ├── improvements.py
│   └── lstm.py
├── utils/
│   ├── trainer.py
│   └── metrics.py
├── main.py
├── requirements.txt
└── README.md

---

## 2. 数据准备

### 2.1 IMDB

将 IMDB 文本放在 `data/imdb/` 下，支持两种结构：

1) `aclImdb/train/pos`, `aclImdb/train/neg`, `aclImdb/test/pos`, `aclImdb/test/neg`
2) `imdb/pos`, `imdb/neg`

程序会自动递归读取 `pos/neg` 目录中的 `.txt` 文件。

### 2.2 THUCNews

将 THUCNews 精简数据放在 `data/thucnews/`，建议结构：

- `data/thucnews/体育/*.txt`
- `data/thucnews/财经/*.txt`
- ...

程序默认按目录名字典序取前 5 个类别进行五分类。

可选：在 `data/thucnews/stopwords.txt` 放置中文停用词表（每行一个词）。

---

## 3. 安装依赖

```bash
pip install -r requirements.txt
```

---

## 3.1 一键准备数据集（推荐）

项目提供脚本：`preprocess/prepare_datasets.py`

### 仅准备 IMDB（自动下载）

```bash
python preprocess/prepare_datasets.py --dataset imdb
```

### 准备 THUCNews（从本地压缩包）

```bash
python preprocess/prepare_datasets.py --dataset thucnews --thuc-zip /你的路径/thucnews.zip
```

### 准备 THUCNews（从本地已解压目录）

```bash
python preprocess/prepare_datasets.py --dataset thucnews --thuc-dir /你的路径/thucnews
```

### 同时准备两个数据集

```bash
python preprocess/prepare_datasets.py --dataset all --thuc-dir /你的路径/thucnews
```

脚本行为说明：

- IMDB 会下载并解压到 `data/imdb/aclImdb`
- THUCNews 会复制前 5 个类别（按目录名字典序）到 `data/thucnews/`
- 若 `data/thucnews/stopwords.txt` 不存在，脚本会自动生成一个基础版本

---

## 4. 运行实验

### 4.1 选择数据集

在 `config.py` 中设置：

- `dataset_name = "imdb"` 运行 IMDB 二分类
- `dataset_name = "thucnews"` 运行 THUCNews 五分类

### 4.2 启动

```bash
python main.py
```

主流程会依次训练：

1. 基础 Transformer
2. 改进1（精简）
3. 改进2（增强位置信息）
4. BiLSTM

---

## 5. 输出结果

输出目录：`outputs/<dataset_name>/`

- `checkpoints/*_best.pt`：各模型最优权重
- `figures/*_curves.png`：各模型训练曲线
- `figures/*_confusion_matrix.png`：测试集混淆矩阵
- `figures/all_models_curve_comparison.png`：多模型训练曲线对比
- `result_comparison.csv`：模型对比结果表（Accuracy/Precision/Recall/F1/参数量/训练时间）

终端会打印：

- 每个模型参数量
- 每轮训练与验证日志
- 测试集完整指标
- 最终对比表

---

## 6. 实验要求对应说明

- 手写 Transformer 核心模块：`models/transformer.py`
- IMDB 与 THUCNews 双数据集：`preprocess/*.py`
- 公平对比：统一训练超参由 `config.py` 控制
- 混合精度训练：`utils/trainer.py` 中启用 `torch.cuda.amp`
- 早停策略：验证准确率连续 3 轮不提升停止

---

## 7. 实验结果截图占位

- 训练曲线截图：请插入 `outputs/<dataset_name>/figures/all_models_curve_comparison.png`
- 混淆矩阵截图：请插入任一 `*_confusion_matrix.png`
- 结果表截图：请插入 `result_comparison.csv` 对应表格截图
