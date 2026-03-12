#!/usr/bin/env python3
"""
模型优化脚本
对比逻辑回归和随机森林的性能
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import List, Dict

from classifier import TaskTypeClassifier


def load_data(csv_path: str):
    """加载数据"""
    df = pd.read_csv(csv_path)
    texts = df["full_input"].astype(str).tolist()
    labels = df["task_type"].astype(str).tolist()
    return texts, labels, df


def train_and_evaluate(texts: List[str], labels: List[str], use_rf: bool = False) -> Dict:
    """训练并评估模型"""
    classifier = TaskTypeClassifier(use_rf=use_rf)
    classifier.fit(texts, labels)

    # 评估
    results = classifier.evaluate(texts, labels)

    return {
        "model_type": "RandomForest" if use_rf else "LogisticRegression",
        "results": results,
        "classifier": classifier,
    }


def compare_models(data_path: str, output_dir: str):
    """比较两个模型的性能"""
    print("=" * 60)
    print("模型优化：对比逻辑回归和随机森林")
    print("=" * 60)

    texts, labels, df = load_data(data_path)
    print(f"总样本数: {len(texts)}")
    print(f"任务类型: {sorted(set(labels))}")

    # 训练逻辑回归模型
    print("\n训练逻辑回归模型...")
    lr_result = train_and_evaluate(texts, labels, use_rf=False)
    print(f"  准确率: {lr_result['results']['accuracy']:.4f}")
    print(f"  F1 Macro: {lr_result['results']['f1_macro']:.4f}")

    # 训练随机森林模型
    print("\n训练随机森林模型...")
    rf_result = train_and_evaluate(texts, labels, use_rf=True)
    print(f"  准确率: {rf_result['results']['accuracy']:.4f}")
    print(f"  F1 Macro: {rf_result['results']['f1_macro']:.4f}")

    # 综合对比
    print("\n" + "=" * 60)
    print("模型对比摘要")
    print("=" * 60)

    comparison = {
        "logistic_regression": {
            "accuracy": lr_result['results']['accuracy'],
            "precision_macro": lr_result['results']['precision_macro'],
            "recall_macro": lr_result['results']['recall_macro'],
            "f1_macro": lr_result['results']['f1_macro'],
        },
        "random_forest": {
            "accuracy": rf_result['results']['accuracy'],
            "precision_macro": rf_result['results']['precision_macro'],
            "recall_macro": rf_result['results']['recall_macro'],
            "f1_macro": rf_result['results']['f1_macro'],
        },
    }

    # 保存模型
    print("\n保存模型...")

    lr_path = Path(output_dir) / "model_lr.pkl"
    lr_result['classifier'].save(str(lr_path))
    print(f"  逻辑回归模型: {lr_path}")

    rf_path = Path(output_dir) / "model_rf.pkl"
    rf_result['classifier'].save(str(rf_path))
    print(f"  随机森林模型: {rf_path}")

    # 保存对比报告
    report = f"""# 模型优化报告

## 数据集

- 总样本数: {len(texts)}
- 任务类型: {', '.join(sorted(set(labels)))}

## 模型对比

| 指标 | 逻辑回归 | 随机森林 |
|------|----------|----------|
| 准确率 | {comparison['logistic_regression']['accuracy']:.4f} | {comparison['random_forest']['accuracy']:.4f} |
| 精确率 (Macro) | {comparison['logistic_regression']['precision_macro']:.4f} | {comparison['random_forest']['precision_macro']:.4f} |
| 召回率 (Macro) | {comparison['logistic_regression']['recall_macro']:.4f} | {comparison['random_forest']['recall_macro']:.4f} |
| F1 Macro | {comparison['logistic_regression']['f1_macro']:.4f} | {comparison['random_forest']['f1_macro']:.4f} |

## 类别级别性能

### 逻辑回归

| 类别 | 精确率 | 召回率 | F1 |
|------|--------|--------|-----|
"""

    for label, metrics in lr_result['results']['class_metrics'].items():
        report += f"| {label} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1_score']:.4f} |\n"

    report += """
### 随机森林

| 类别 | 精确率 | 召回率 | F1 |
|------|--------|--------|-----|
"""

    for label, metrics in rf_result['results']['class_metrics'].items():
        report += f"| {label} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1_score']:.4f} |\n"

    # 最佳模型选择
    lr_f1 = comparison['logistic_regression']['f1_macro']
    rf_f1 = comparison['random_forest']['f1_macro']

    if rf_f1 > lr_f1:
        best_model = "随机森林"
        best_path = "model_rf.pkl"
    else:
        best_model = "逻辑回归"
        best_path = "model_lr.pkl"

    report += f"""
## 结论

- **最佳模型**: {best_model}
- **推荐保存路径**: {best_path}

随机森林通常在特征较多时表现更好，但训练时间较长。
逻辑回归训练更快，适合实时预测场景。

---

*生成时间: 2026-03-12*
"""

    output_path = Path(output_dir) / "model_comparison.md"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n对比报告已保存到 {output_path}")

    return comparison


def main():
    """主函数"""
    data_path = Path(__file__).parent.parent / "data" / "alpaca_cleaned.csv"
    output_dir = Path(__file__).parent.parent / "data"

    comparison = compare_models(str(data_path), str(output_dir))

    print("\n完整对比结果:")
    print(json.dumps(comparison, indent=2, ensure_ascii=False))

    return comparison


if __name__ == "__main__":
    main()
