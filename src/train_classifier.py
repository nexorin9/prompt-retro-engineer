#!/usr/bin/env python3
"""
训练任务类型分类器并保存模型
使用采样数据进行快速训练
"""

import pandas as pd
import numpy as np
import json
from classifier import TaskTypeClassifier


def main():
    print("从 CSV 文件加载数据...")
    df = pd.read_csv("data/alpaca_cleaned.csv")

    print(f"总样本数: {len(df)}")

    # 使用采样数据训练（减少到 5K 样本以快速训练）
    np.random.seed(42)
    sample_size = min(5000, len(df))
    sampled_df = df.sample(n=sample_size, random_state=42)

    print(f"采样后样本数: {len(sampled_df)}")
    print(f"任务类型分布:\n{sampled_df['task_type'].value_counts()}")

    texts = sampled_df["full_input"].astype(str).tolist()
    labels = sampled_df["task_type"].astype(str).tolist()

    # 初始化并训练分类器
    print("\n训练分类器...")
    classifier = TaskTypeClassifier()
    classifier.fit(texts, labels)

    # 评估（使用训练集评估，跳过交叉验证以节省时间）
    print("\n评估模型...")
    eval_results = classifier.evaluate(texts, labels)
    print(f"评估结果:")
    print(f"  Accuracy: {eval_results['accuracy']:.4f}")
    print(f"  Precision Macro: {eval_results['precision_macro']:.4f}")
    print(f"  Recall Macro: {eval_results['recall_macro']:.4f}")
    print(f"  F1 Macro: {eval_results['f1_macro']:.4f}")

    print("\n类别级别指标:")
    for class_name, metrics in eval_results['class_metrics'].items():
        print(f"  {class_name}: P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1_score']:.3f}")

    # 保存模型
    print("\n保存模型到 data/model.pkl...")
    classifier.save("data/model.pkl")
    print("保存完成")

    # 保存评估报告
    report = {
        "accuracy": eval_results["accuracy"],
        "precision_macro": eval_results["precision_macro"],
        "recall_macro": eval_results["recall_macro"],
        "f1_macro": eval_results["f1_macro"],
        "class_metrics": eval_results["class_metrics"],
        "total_samples": len(sampled_df),
        "task_types": list(sampled_df["task_type"].unique()),
    }

    with open("data/evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("评估报告保存到 data/evaluation_report.json")

    return classifier


if __name__ == "__main__":
    main()
