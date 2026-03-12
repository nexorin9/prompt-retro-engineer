#!/usr/bin/env python3
"""
CLI 工具：从文本或文件输入，输出任务类型预测结果
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from classifier import TaskTypeClassifier
from features import CompositeFeatures


def create_classifier():
    """创建并加载分类器"""
    model_path = Path(__file__).parent.parent / "data" / "model.pkl"
    classifier = TaskTypeClassifier()
    classifier.load(str(model_path))
    return classifier


def predict_text(text: str, classifier: TaskTypeClassifier) -> dict:
    """预测单个文本的任务类型"""
    predictions = classifier.predict([text])
    probabilities = classifier.predict_proba([text])[0]

    return {
        "text": text[:100] + "..." if len(text) > 100 else text,
        "task_type": predictions[0],
        "probabilities": dict(zip(classifier.label_encoder.classes_, probabilities)),
    }


def predict_file(file_path: Path, classifier: TaskTypeClassifier) -> list:
    """批量预测文件中的文本"""
    df = pd.read_csv(file_path)

    texts = df["full_input"].astype(str).tolist()[:100]  # 限制最多 100 行
    predictions = classifier.predict(texts)
    probabilities = classifier.predict_proba(texts)

    results = []
    for i, (text, pred) in enumerate(zip(texts, predictions)):
        prob = dict(zip(classifier.label_encoder.classes_, probabilities[i]))
        results.append({
            "index": i,
            "text": text[:100] + "..." if len(text) > 100 else text,
            "task_type": pred,
            "probabilities": prob,
        })

    return results


def main():
    parser = argparse.ArgumentParser(
        prog="prompt-retro-engineer",
        description="从 LLM 输出反推原始 prompt 的结构特征（任务类型、风格、复杂度等）"
    )

    parser.add_argument(
        "--text",
        "-t",
        type=str,
        help="直接分析的文本"
    )

    parser.add_argument(
        "--file",
        "-f",
        type=str,
        help="批量分析的 CSV 文件路径"
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        help="保存结果到文件"
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="显示详细信息"
    )

    parser.add_argument(
        "--version",
        action="version",
        version="prompt-retro-engineer 0.1.0"
    )

    args = parser.parse_args()

    # 初始化分类器
    try:
        classifier = create_classifier()
    except Exception as e:
        print(f"错误：无法加载分类器 - {e}", file=sys.stderr)
        sys.exit(1)

    results = []

    if args.text:
        # 处理单个文本
        result = predict_text(args.text, classifier)
        results.append(result)

    elif args.file:
        # 处理文件
        file_path = Path(args.file)
        if not file_path.exists():
            print(f"错误：文件不存在 - {args.file}", file=sys.stderr)
            sys.exit(1)

        results = predict_file(file_path, classifier)

    else:
        parser.print_help()
        sys.exit(0)

    # 输出结果
    output_data = {
        "predictions": results,
        "count": len(results),
    }

    if args.verbose:
        print("\n详细结果：")
        for result in results:
            print(f"\n文本: {result['text'][:80]}...")
            print(f"任务类型: {result['task_type']}")
            print("概率分布:")
            for task_type, prob in result['probabilities'].items():
                print(f"  {task_type}: {prob:.4f}")
    else:
        print(json.dumps(output_data, indent=2, ensure_ascii=False))

    # 保存结果到文件
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到 {args.output}")


if __name__ == "__main__":
    main()
