#!/usr/bin/env python3
"""
文本特征分类器模块
使用逻辑回归和随机森林实现多标签分类器，支持任务类型预测
"""

import json
import pickle
from typing import Dict, List, Any, Optional
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, precision_recall_fscore_support, accuracy_score

from features import CompositeFeatures, feature_names


class TaskTypeClassifier:
    """任务类型分类器"""

    def __init__(self, use_rf: bool = False):
        self.feature_extractor = CompositeFeatures()
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.classifier = None
        self.use_rf = use_rf
        self.trained = False
        self.feature_list = feature_names()

    def extract_features_batch(self, texts: List[str]) -> np.ndarray:
        """批量提取特征并转换为特征矩阵"""
        features = [self.feature_extractor.extract_all(text) for text in texts]
        feature_matrix = []

        for feat in features:
            row = [feat.get(f, 0.0) for f in self.feature_list]
            feature_matrix.append(row)

        return np.array(feature_matrix, dtype=np.float32)

    def fit(self, texts: List[str], labels: List[str]) -> 'TaskTypeClassifier':
        """训练分类器"""
        # 提取特征
        X = self.extract_features_batch(texts)

        # 编码标签
        y = self.label_encoder.fit_transform(labels)

        # 标准化特征
        X_scaled = self.scaler.fit_transform(X)

        # 训练分类器（可选：逻辑回归或随机森林）
        if self.use_rf:
            self.classifier = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        else:
            self.classifier = LogisticRegression(
                max_iter=1000,
                multi_class='ovr',
                C=1.0,
                random_state=42,
                n_jobs=-1
            )
        self.classifier.fit(X_scaled, y)

        self.trained = True
        return self

    def predict(self, texts: List[str]) -> List[str]:
        """预测任务类型"""
        if not self.trained:
            raise ValueError("Classifier not trained yet")

        X = self.extract_features_batch(texts)
        X_scaled = self.scaler.transform(X)
        predictions = self.classifier.predict(X_scaled)

        return self.label_encoder.inverse_transform(predictions)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """预测概率"""
        if not self.trained:
            raise ValueError("Classifier not trained yet")

        X = self.extract_features_batch(texts)
        X_scaled = self.scaler.transform(X)
        return self.classifier.predict_proba(X_scaled)

    def cross_validate(self, texts: List[str], labels: List[str], cv: int = 5) -> Dict[str, float]:
        """交叉验证评估"""
        X = self.extract_features_batch(texts)
        y = self.label_encoder.transform(labels)
        X_scaled = self.scaler.fit_transform(X)

        # 计算每个类别的样本数
        label_counts = Counter(labels)

        # 检查是否有类别样本不足
        min_class_count = min(label_counts.values())
        actual_cv = min(cv, max(2, min_class_count // 3))

        # 如果样本太少，使用留一法或减少折数
        if actual_cv < 2:
            actual_cv = 2

        try:
            scores = cross_val_score(
                LogisticRegression(max_iter=1000, multi_class='ovr', random_state=42),
                X_scaled, y, cv=actual_cv, scoring='accuracy'
            )
            return {
                "cv_accuracy_mean": float(scores.mean()),
                "cv_accuracy_std": float(scores.std()),
                "cv_folds": actual_cv,
            }
        except Exception as e:
            return {
                "cv_accuracy_mean": 0.0,
                "cv_accuracy_std": 0.0,
                "cv_folds": actual_cv,
                "error": str(e),
            }

    def evaluate(self, texts: List[str], labels: List[str]) -> Dict[str, Any]:
        """详细评估（准确率/精确率/召回率）"""
        if not self.trained:
            raise ValueError("Classifier not trained yet")

        predictions = self.predict(texts)
        y_true = self.label_encoder.transform(labels)
        y_pred = self.label_encoder.transform(predictions)

        # 计算各项指标
        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred)

        # 类别级别指标
        class_report = {}
        for i, class_name in enumerate(self.label_encoder.classes_):
            class_report[class_name] = {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1_score": float(f1[i]),
                "support": int(support[i]),
            }

        return {
            "accuracy": float(accuracy),
            "precision_macro": float(np.mean(precision)),
            "recall_macro": float(np.mean(recall)),
            "f1_macro": float(np.mean(f1)),
            "class_metrics": class_report,
            "classifier_type": "RandomForest" if self.use_rf else "LogisticRegression",
        }

    def save(self, filepath: str) -> None:
        """保存模型"""
        if not self.trained:
            raise ValueError("Classifier not trained yet")

        model_data = {
            "label_encoder_classes": list(self.label_encoder.classes_),
            "feature_list": self.feature_list,
            "scaler_mean": self.scaler.mean_.tolist() if hasattr(self.scaler, 'mean_') else None,
            "scaler_scale": self.scaler.scale_.tolist() if hasattr(self.scaler, 'scale_') else None,
            "classifier_params": self.classifier.get_params(),
            "trained": self.trained,
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
            pickle.dump(self.classifier, f)

    def load(self, filepath: str) -> 'TaskTypeClassifier':
        """加载模型"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
            self.classifier = pickle.load(f)

        self.label_encoder = LabelEncoder()
        self.label_encoder.classes_ = np.array(model_data["label_encoder_classes"])
        self.feature_list = model_data["feature_list"]
        self.trained = model_data.get("trained", True)

        # 重新初始化 scaler
        self.scaler = StandardScaler()
        if model_data.get("scaler_mean") and model_data.get("scaler_scale"):
            self.scaler.mean_ = np.array(model_data["scaler_mean"])
            self.scaler.scale_ = np.array(model_data["scaler_scale"])
            self.scaler.var_ = self.scaler.scale_ ** 2
            self.scaler.n_features_in_ = len(self.feature_list)
            self.scaler.fitted = True

        return self


def train_from_csv(csv_path: str, text_column: str = "full_input", label_column: str = "task_type") -> TaskTypeClassifier:
    """从 CSV 文件训练分类器"""
    import pandas as pd

    df = pd.read_csv(csv_path)
    texts = df[text_column].astype(str).tolist()
    labels = df[label_column].astype(str).tolist()

    classifier = TaskTypeClassifier()
    classifier.fit(texts, labels)

    return classifier


def train_and_evaluate(csv_path: str, output_model: str = "model.pkl", output_report: str = "evaluation_report.md") -> Dict[str, Any]:
    """
    从 CSV 训练分类器并生成评估报告
    """
    import pandas as pd

    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)

    texts = df["full_input"].astype(str).tolist()
    labels = df["task_type"].astype(str).tolist()

    print(f"Loaded {len(texts)} samples with {len(set(labels))} classes")

    # 训练分类器
    print("Training classifier...")
    classifier = TaskTypeClassifier()
    classifier.fit(texts, labels)

    # 交叉验证
    print("Running cross-validation...")
    cv_results = classifier.cross_validate(texts, labels, cv=5)

    # 评估
    print("Evaluating...")
    eval_results = classifier.evaluate(texts, labels)

    # 合并结果
    results = {
        **cv_results,
        **eval_results,
        "n_samples": len(texts),
        "n_classes": len(set(labels)),
    }

    # 保存模型
    print(f"Saving model to {output_model}...")
    classifier.save(output_model)

    # 生成报告
    report_lines = [
        "# 分类器评估报告",
        "",
        "## 数据集统计",
        f"- 样本数: {len(texts)}",
        f"- 类别数: {len(set(labels))}",
        f"- 类别列表: {', '.join(sorted(set(labels)))}",
        "",
        "## 交叉验证结果 (5-Fold)",
        f"- 准确率均值: {cv_results['cv_accuracy_mean']:.4f}",
        f"- 准确率标准差: {cv_results['cv_accuracy_std']:.4f}",
        f"- 折数: {cv_results['cv_folds']}",
        "",
        "## 测试集评估结果",
        f"- 准确率 (Accuracy): {eval_results['accuracy']:.4f}",
        f"- 精确率宏平均 (Precision Macro): {eval_results['precision_macro']:.4f}",
        f"- 召回率宏平均 (Recall Macro): {eval_results['recall_macro']:.4f}",
        f"- F1 宏平均: {eval_results['f1_macro']:.4f}",
        "",
        "## 各类别详细指标",
    ]

    for class_name, metrics in eval_results['class_metrics'].items():
        report_lines.extend([
            f"",
            f"### {class_name}",
            f"- 精确率: {metrics['precision']:.4f}",
            f"- 召回率: {metrics['recall']:.4f}",
            f"- F1 分数: {metrics['f1_score']:.4f}",
            f"- 支持样本数: {metrics['support']}",
        ])

    report_lines.extend([
        "",
        f"### 模型类型: {eval_results['classifier_type']}",
        "",
        "### 训练配置",
        "- 算法: Logistic Regression (One-vs-Rest)",
        "- 最大迭代次数: 1000",
        "- 正则化系数 C: 1.0",
        "- 随机种子: 42",
    ])

    report_content = "\n".join(report_lines)

    with open(output_report, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"Report saved to {output_report}")

    return results


if __name__ == "__main__":
    import os

    print("=== TaskTypeClassifier 训练与评估 ===")
    print()

    # 数据路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(os.path.dirname(script_dir), "data")

    csv_path = os.path.join(data_dir, "alpaca_cleaned.csv")
    model_path = os.path.join(data_dir, "model.pkl")
    report_path = os.path.join(data_dir, "evaluation_report.md")

    if not os.path.exists(csv_path):
        print(f"[WARN] {csv_path} not found, using test data instead")
        # 测试代码
        print("测试 TaskTypeClassifier...")

        # 简单训练数据
        train_texts = [
            "What is the capital of France? Give a brief answer.",
            "Write a Python function to calculate factorial.",
            "Translate the following text to Spanish.",
            "Summarize the main points of this article.",
            "Classify the following items into animals and plants.",
        ] * 10

        train_labels = [
            "qna",
            "codeGeneration",
            "translation",
            "summarization",
            "classification",
        ] * 10

        # 训练
        classifier = TaskTypeClassifier()
        classifier.fit(train_texts, train_labels)

        # 预测
        test_texts = [
            "What is the meaning of life?",
            "Write a React component for a button.",
        ]
        predictions = classifier.predict(test_texts)

        print(f"\n测试 predictions:")
        for text, pred in zip(test_texts, predictions):
            print(f"  Text: {text[:50]}...")
            print(f"  Predicted: {pred}")

        # 评估
        test_texts2 = train_texts[:50]
        test_labels2 = train_labels[:50]
        results = classifier.evaluate(test_texts2, test_labels2)

        print(f"\n评估结果:")
        print(f"  Accuracy: {results['accuracy']:.4f}")
        print(f"  F1 Macro: {results['f1_macro']:.4f}")
    else:
        # 从 CSV 训练并评估
        results = train_and_evaluate(csv_path, model_path, report_path)

        print(f"\n=== 最终结果 ===")
        print(f"  Cross-validation Accuracy: {results['cv_accuracy_mean']:.4f} (+/- {results['cv_accuracy_std']:.4f})")
        print(f"  Test Accuracy: {results['accuracy']:.4f}")
        print(f"  F1 Macro: {results['f1_macro']:.4f}")
        print(f"  Model saved to: {model_path}")
