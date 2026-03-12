# Prompt Retro Engineer

Reverse-engineer the structural features of original prompts from LLM outputs (task type, style, complexity, etc.), studying the implicit relationship between outputs and inputs.

## Introduction

Prompt Retro Engineer is a research-oriented project that aims to reverse-engineer the characteristics of original prompts by analyzing LLM outputs. The project uses machine learning methods to predict prompt task types and styles based on features such as output text structure, length, and vocabulary.

### Core Features

- **Feature Extraction**: Extract multi-dimensional features from output text, including length, structure, vocabulary, etc.
- **Task Classification**: Predict the task type of the prompt corresponding to the output (instruction/summarization/qna/codeGeneration, etc.)
- **CLI Tool**: Command-line tool supporting text or file input
- **Visual Analysis**: Feature distribution, correlation, and PCA dimensionality reduction visualization
- **Web Demo**: Web interface based on FastAPI, supporting online analysis

## Installation

```bash
cd prompt-retro-engineer

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (optional, for parts-of-speech tagging)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

## Usage

### CLI Tool

Analyze a single text segment:
```bash
python -m src.cli --text "your output content"
```

Batch analysis of files (CSV format):
```bash
python -m src.cli --file data/alpaca_cleaned.csv --output result.json
```

Display detailed results:
```bash
python -m src.cli --text "your text" --verbose
```

View help:
```bash
python -m src.cli --help
```

### Web Demo

Start the server:
```bash
python -m src.server --host 127.0.0.1 --port 8000
```

Access the web interface:
```
http://127.0.0.1:8000/ui
```

API documentation:
```
http://127.0.0.1:8000/api-docs
```

### Visual Analysis

Generate feature distribution plots:
```bash
python -m src.visualize
```

### Model Training

Retrain the model:
```bash
python -m src.train_classifier
```

Model optimization comparison (Logistic Regression vs RandomForest):
```bash
python -m src.optimize
```

## Project Structure

```
prompt-retro-engineer/
├── src/                  # Source code
│   ├── cli.py            # CLI tool
│   ├── features.py       # Feature extraction module
│   ├── classifier.py     # Classifier (supports LR and Random Forest)
│   ├── visualize.py      # Visualization module
│   ├── train_classifier.py  # Model training script
│   ├── optimize.py       # Model optimization (comparing multiple models)
│   ├── cross_model.py    # Cross-model testing
│   ├── expand_data.py    # Data expansion
│   └── server.py         # FastAPI web server
├── data/                 # Datasets
│   ├── alpaca_cleaned.csv        # Alpaca dataset (cleaned)
│   ├── alpaca_train.csv          # Training set (70%)
│   ├── alpaca_val.csv            # Validation set (15%)
│   ├── alpaca_test.csv           # Test set (15%)
│   ├── expanded.csv              # Expanded dataset (11 task types)
│   ├── model.pkl                 # Default model (Logistic Regression)
│   ├── model_lr.pkl              # Logistic Regression model
│   ├── model_rf.pkl              # Random Forest model
│   ├── evaluation_report.json    # Evaluation report
│   └── plots/                    # Visualization plots
│       ├── length_distribution.png
│       ├── correlation_heatmap.png
│       ├── pca_visualization.png
│       ├── box_plots.png
│       └── analysis_report.md
└── requirements.txt      # Dependency list
```

## Datasets

The project uses the following datasets:

| Dataset | Samples | Description |
|---------|---------|-------------|
| Alpaca 52K | 52,002 | Standard instruction-following dataset |
| Expanded | 5,500 | Expanded dataset with diverse task types |

### Task Types

- **instruction**: Open-ended instructions
- **summarization**: Summarization tasks
- **qna**: Question-answering tasks
- **codeGeneration**: Code generation
- **classification**: Classification tasks
- **translation**: Translation tasks
- **creativeWriting**: Creative writing
- **editing**: Editing tasks
- **brainstorming**: Brainstorming
- **comparision**: Comparison tasks
- **analysis**: Analysis tasks
- **reasoning**: Reasoning tasks

## Model Performance

### Logistic Regression (LR)

| Metric | Value |
|--------|-------|
| Accuracy | ~84% |
| F1 Macro | ~0.31 |

### Random Forest (RF)

| Metric | Value |
|--------|-------|
| Accuracy | ~85% |
| F1 Macro | ~0.33 |

### Cross-Model Generalization

Evaluated on simulated Claude Opus / Sonnet / GPT-4 outputs, accuracy remains at ~86%.

## Feature Description

### Length Features
- Character count, word count, sentence count
- Average word length, average sentence length

### Structural Features
- Number of code blocks, math formulas
- Number of lists, headings
- Number of links/images

### Vocabulary Features
- Unique word count, vocabulary richness
- Stopword ratio
- Parts-of-speech distribution (noun/verb/adjective, etc.)

### Style Features
- Average word length, passive voice ratio
- Formality index, complexity index
- Emoji presence, all-caps usage, exclamation/question mark ratio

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
