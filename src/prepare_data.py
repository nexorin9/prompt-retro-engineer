#!/usr/bin/env python3
"""
下载并预处理 Alpaca 数据集，构建 prompt-output 对的初始数据集。
"""

import json
import requests
import pandas as pd
from sklearn.model_selection import train_test_split
import re


def download_alpaca_data():
    """从多个可能的源下载 Alpaca 数据集"""
    # 尝试多个源
    urls = [
        "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json",
        "https://huggingface.co/datasets/KoichiYamamoto/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json",
    ]

    output_path = "data/alpaca_data_raw.json"

    for url in urls:
        try:
            print(f"尝试下载 Alpaca 数据集 from {url}...")
            response = requests.get(url, timeout=30)
            response.raise_for_status()

            data = response.json()
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            print(f"下载完成：{len(data)} 个样本")
            return data
        except Exception as e:
            print(f"从 {url} 下载失败：{e}")
            continue

    raise Exception("所有数据源均无法访问")


def detect_task_type(instruction, output):
    """
    根据 instruction 和 output 检测任务类型

    任务类型：
    - summarization：摘要任务
    - qna：问答任务
    - codeGeneration：代码生成
    - classification：分类任务
    - translation：翻译任务
    - sentiment：情感分析
    - extractive：抽取式任务
    - rewrite：改写任务
    - reasoning：推理任务
    - creativeWriting：创意写作
    - editing：编辑任务
    - brainstorming：头脑风暴
    - comparision：比较任务
    - analysis：分析任务
    - instruction：其他指令
    """
    instruction_lower = instruction.lower()
    output_lower = output.lower()

    # 1. 摘要任务
    if any(kw in instruction_lower for kw in ["总结", "概括", "综述", "摘要", "简述", "概述"]):
        return "summarization"

    # 2. 问答任务（以问句开头或包含明确问题）
    if any(kw in instruction_lower for kw in ["什么是", "为什么", "如何", "哪个是", "哪一个是", "是不是", "有没有"]) or \
       instruction.strip().endswith("?") or instruction.strip().endswith("？"):
        return "qna"

    # 3. 代码生成（明确提到代码或编程相关）
    if any(kw in instruction_lower for kw in ["代码", "函数", "类", "程序", "算法", "实现", "python", "javascript", "java", "c++", "cpp", "write a function", "def "]) or \
       any(kw in output_lower for kw in ["def ", "class ", "import ", "return ", "print(", "def main"]):
        return "codeGeneration"

    # 4. 分类任务
    if any(kw in instruction_lower for kw in ["分类", "属于", "类别", "类型", "哪一类", "归类"]):
        return "classification"

    # 5. 翻译任务
    if any(kw in instruction_lower for kw in ["翻译", "translate", "英文", "中文", "日文", "德文", "法文", " Spanish", "German", "French", "Japanese", "Chinese"]):
        return "translation"

    # 6. 情感分析
    if any(kw in instruction_lower for kw in ["情感", "态度", "情绪", "正面", "负面", "积极", "消极", " sentiment", "feeling"]):
        return "sentiment"

    # 7. 抽取式任务
    if any(kw in instruction_lower for kw in ["抽取", "提取", "找出", "列出", "列举", "提取关键", "抽取关键"]):
        return "extractive"

    # 8. 改写任务
    if any(kw in instruction_lower for kw in ["改写", "润色", "重写", "优化", "改进", "修改", "润色这段", "改写这段"]):
        return "rewrite"

    # 9. 推理任务
    if any(kw in instruction_lower for kw in ["推理", "计算", "数学", "逻辑", "推导", "证明", "推理题", "数列", "排序"]) or \
       any(kw in output_lower for kw in ["因为", "所以", "推理", "推导", "计算结果"]):
        return "reasoning"

    # 10. 创意写作
    if any(kw in instruction_lower for kw in ["故事", "小说", "诗歌", "散文", "剧本", "日记", "信件", "信", "寓言", "童话", "寓言故事", "小说"]):
        return "creativeWriting"

    # 11. 编辑任务（语法、拼写等）
    if any(kw in instruction_lower for kw in ["语法", "拼写", "错误", "修正", "修改", "编辑", "润色", "改进", "语法错误", "拼写错误"]):
        return "editing"

    # 12. 头脑风暴
    if any(kw in instruction_lower for kw in [" brainstorm", "头脑风暴", "想出", "创意", "点子", "建议", "想法", "列出", "越多越好"]):
        return "brainstorming"

    # 13. 比较任务
    if any(kw in instruction_lower for kw in ["比较", "对比", "相同点", "不同点", "优缺点", "异同"]):
        return "comparision"

    # 14. 分析任务
    if any(kw in instruction_lower for kw in ["分析", "分析原因", "分析过程", "解析", "解释", "说明"]):
        return "analysis"

    # 默认为开放式指令
    return "instruction"


def clean_text(text):
    """清洗文本：去除多余空白"""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def preprocess_data(raw_data):
    """预处理数据：清洗和构建任务类型标签"""
    cleaned_data = []
    task_type_counts = {}

    for item in raw_data:
        instruction = clean_text(item.get("instruction", ""))
        input_text = clean_text(item.get("input", ""))
        output = clean_text(item.get("output", ""))

        # 跳过过短的样本
        if len(instruction) < 10:
            continue

        # 跳过输出过短的样本（可能是错误输出）
        if len(output) < 5:
            continue

        # 组合 instruction 和 input
        full_input = instruction + (" " + input_text if input_text else "")

        # 检测任务类型
        task_type = detect_task_type(instruction, output)

        task_type_counts[task_type] = task_type_counts.get(task_type, 0) + 1

        cleaned_data.append({
            "instruction": instruction,
            "input": input_text,
            "full_input": full_input,
            "output": output,
            "task_type": task_type,
            "input_length": len(full_input),
            "output_length": len(output),
            "total_length": len(full_input) + len(output)
        })

    return cleaned_data, task_type_counts


def main():
    # Step 1: 下载数据
    raw_data = download_alpaca_data()

    # Step 2: 数据预处理
    print("\n预处理数据...")
    cleaned_data, task_type_counts = preprocess_data(raw_data)

    print(f"清洗后样本数：{len(cleaned_data)}")
    print(f"任务类型分布：{task_type_counts}")

    # Step 3: 划分数据集（70/15/15）
    # 合并少数类别以确保 đủ 样本进行分层抽样
    def merge_rare_labels(labels):
        """合并样本数过少的类别到'other'"""
        label_counts = {}
        for label in labels:
            label_counts[label] = label_counts.get(label, 0) + 1

        rare_labels = {label for label, count in label_counts.items() if count < 10}
        if not rare_labels:
            return labels

        merged = []
        for label in labels:
            if label in rare_labels:
                merged.append("other")
            else:
                merged.append(label)
        return merged

    task_labels = [d["task_type"] for d in cleaned_data]
    merged_labels = merge_rare_labels(task_labels)

    # 检查是否有足够类别进行分层抽样
    unique_merged = set(merged_labels)
    min_class_count = min(merged_labels.count(label) for label in unique_merged)

    if min_class_count >= 2:
        # 可以使用分层抽样
        train_data, temp_data = train_test_split(
            cleaned_data, test_size=0.3, random_state=42, stratify=merged_labels
        )
        train_labels = [merged_labels[i] for i, _ in enumerate(cleaned_data) if cleaned_data[i] in train_data]
        temp_merged = []
        for i, d in enumerate(cleaned_data):
            if d not in train_data:
                temp_merged.append(merged_labels[i])

        val_data, test_data = train_test_split(
            temp_data, test_size=0.5, random_state=42, stratify=temp_merged
        )
    else:
        # 无法分层抽样，使用随机划分
        print("样本数过少，使用随机划分数据集...")
        train_data, temp_data = train_test_split(
            cleaned_data, test_size=0.3, random_state=42
        )
        val_data, test_data = train_test_split(
            temp_data, test_size=0.5, random_state=42
        )

    print(f"\n训练集：{len(train_data)}")
    print(f"验证集：{len(val_data)}")
    print(f"测试集：{len(test_data)}")

    # Step 4: 保存为 CSV
    df = pd.DataFrame(cleaned_data)
    df.to_csv("data/alpaca_cleaned.csv", index=False, encoding="utf-8-sig")
    print("\n已保存到 data/alpaca_cleaned.csv")

    # 保存划分后的数据集
    pd.DataFrame(train_data).to_csv("data/alpaca_train.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(val_data).to_csv("data/alpaca_val.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(test_data).to_csv("data/alpaca_test.csv", index=False, encoding="utf-8-sig")
    print("已保存训练集/验证集/测试集")

    return df


if __name__ == "__main__":
    df = main()
