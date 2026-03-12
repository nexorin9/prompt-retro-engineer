# Prompt Retro Engineer

从 LLM 输出反推原始 prompt 的结构特征（任务类型、风格、复杂度等），研究输出与输入之间的隐式关联。

## 项目简介

Prompt Retro Engineer 是一个研究型项目，旨在通过分析 LLM 的输出结果，反向推断原始 prompt 的特征。项目使用机器学习方法，从输出文本的结构、长度、词汇等特征出发，预测 prompt 的任务类型和风格。

### 核心功能

- **特征提取**：从输出文本中提取长度、结构、词汇等多维度特征
- **任务分类**：预测输出对应的 prompt 任务类型（instruction/summarization/qna/codeGeneration等）
- **CLI 工具**：命令行工具，支持文本或文件输入
- **可视化分析**：特征分布、相关性、PCA 降维可视化
- **Web Demo**：基于 FastAPI 的 Web 界面，支持在线分析

## 安装

```bash
cd prompt-retro-engineer

# 安装依赖
pip install -r requirements.txt

# 下载 NLTK 数据（可选，用于词性标注）
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

## 使用方法

### CLI 工具

分析单段文本：
```bash
python -m src.cli --text "你的输出内容"
```

批量分析文件（CSV 格式）：
```bash
python -m src.cli --file data/alpaca_cleaned.csv --output result.json
```

显示详细结果：
```bash
python -m src.cli --text "您的文本" --verbose
```

查看帮助：
```bash
python -m src.cli --help
```

### Web Demo

启动服务器：
```bash
python -m src.server --host 127.0.0.1 --port 8000
```

访问 Web 界面：
```
http://127.0.0.1:8000/ui
```

API 文档：
```
http://127.0.0.1:8000/api-docs
```

### 可视化分析

生成特征分布图表：
```bash
python -m src.visualize
```

### 模型训练

重新训练模型：
```bash
python -m src.train_classifier
```

模型优化对比（逻辑回归 vs 随机森林）：
```bash
python -m src.optimize
```

## 项目结构

```
prompt-retro-engineer/
├── src/                  # 源代码
│   ├── cli.py            # CLI 工具
│   ├── features.py       # 特征提取模块
│   ├── classifier.py     # 分类器（支持 LR 和 Random Forest）
│   ├── visualize.py      # 可视化模块
│   ├── train_classifier.py  # 模型训练脚本
│   ├── optimize.py       # 模型优化（对比多种模型）
│   ├── cross_model.py    # 跨模型测试
│   ├── expand_data.py    # 数据扩展
│   └── server.py         # FastAPI Web 服务器
├── data/                 # 数据集
│   ├── alpaca_cleaned.csv        # Alpaca 数据集（清洗后）
│   ├── alpaca_train.csv          # 训练集（70%）
│   ├── alpaca_val.csv            # 验证集（15%）
│   ├── alpaca_test.csv           # 测试集（15%）
│   ├── expanded.csv              # 扩展数据集（11种任务类型）
│   ├── model.pkl                 # 默认模型（逻辑回归）
│   ├── model_lr.pkl              # 逻辑回归模型
│   ├── model_rf.pkl              # 随机森林模型
│   ├── evaluation_report.json    # 评估报告
│   └── plots/                    # 可视化图表
│       ├── length_distribution.png
│       ├── correlation_heatmap.png
│       ├── pca_visualization.png
│       ├── box_plots.png
│       └── analysis_report.md
└── requirements.txt      # 依赖列表
```

## 数据集

项目使用以下数据集：

| 数据集 | 样本数 | 描述 |
|--------|--------|------|
| Alpaca 52K | 52,002 | 标准指令-following 数据集 |
| Expanded | 5,500 | 扩展的多样任务类型数据集 |

### 任务类型

- **instruction**：开放式指令
- **summarization**：摘要任务
- **qna**：问答任务
- **codeGeneration**：代码生成
- **classification**：分类任务
- **translation**：翻译任务
- **creativeWriting**：创意写作
- **editing**：编辑任务
- **brainstorming**：头脑风暴
- **comparision**：比较任务
- **analysis**：分析任务
- **reasoning**：推理任务

## 模型性能

### 逻辑回归 (LR)

| 指标 | 数值 |
|------|------|
| 准确率 | ~84% |
| F1 Macro | ~0.31 |

### 随机森林 (RF)

| 指标 | 数值 |
|------|------|
| 准确率 | ~85% |
| F1 Macro | ~0.33 |

### 跨模型泛化

在模拟的 Claude Opus / Sonnet / GPT-4 输出上评估，准确率保持在 ~86%。

## 特征说明

### 长度特征
- 字符数、单词数、句子数
- 平均单词长度、平均句子长度

### 结构特征
- 代码块数量、数学公式数量
- 列表数量、标题数量
- 链接/图片数量

### 词汇特征
- 唯一词数、词汇丰富度
- 停用词比例
- 词性分布（名词/动词/形容词等）

### 风格特征
- 平均单词长度、被动语态比例
- 正式度指数、复杂度指数
- 表情符号、全大写、感叹号/问号比例

## License

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
