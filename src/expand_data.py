#!/usr/bin/env python3
"""
数据扩展脚本
使用多种方法生成更多样化的 prompt-output 对
"""

import json
import random
import pandas as pd
from typing import List, Dict


class DataExpander:
    """数据扩展器"""

    def __init__(self):
        # 任务类型模板
        self.templates = {
            "summarization": [
                "Summarize the following text: {input}",
                "Provide a brief summary of: {input}",
                "Condense this into a short summary: {input}",
                "Write a concise summary of: {input}",
                "Give an overview of: {input}",
            ],
            "qna": [
                "Answer the following question: {input}",
                "What is the answer to: {input}",
                "Provide a detailed answer for: {input}",
                "Respond to: {input}",
                "Explain: {input}",
            ],
            "codeGeneration": [
                "Write code to: {input}",
                "Implement: {input}",
                "Create a function that: {input}",
                "Write a script to: {input}",
                "Implement the following: {input}",
            ],
            "classification": [
                "Classify the following: {input}",
                "Categorize: {input}",
                "Group these items: {input}",
                "Classify into categories: {input}",
                "Assign categories to: {input}",
            ],
            "translation": [
                "Translate the following to {lang}: {input}",
                "Convert to {lang}: {input}",
                "Translate this into {lang}: {input}",
                "Translate: {input} to {lang}",
                "Transform to {lang}: {input}",
            ],
            "creativeWriting": [
                "Write a story about: {input}",
                "Create a narrative: {input}",
                "Tell a tale about: {input}",
                "Write a short story: {input}",
                "Compose a story: {input}",
            ],
            "editing": [
                "Edit the following text: {input}",
                "Proofread: {input}",
                "Correct the errors in: {input}",
                "Improve this writing: {input}",
                "Revise: {input}",
            ],
            "brainstorming": [
                "Brainstorm ideas for: {input}",
                "Come up with ideas: {input}",
                "Generate ideas for: {input}",
                "Suggest ideas for: {input}",
                "Think of ideas: {input}",
            ],
            "comparision": [
                "Compare and contrast: {input}",
                "Analyze the similarities and differences: {input}",
                "Compare these items: {input}",
                "Contrast: {input}",
                "Analyze the differences: {input}",
            ],
            "analysis": [
                "Analyze: {input}",
                "Examine: {input}",
                "Investigate: {input}",
                "Study: {input}",
                "Evaluate: {input}",
            ],
            "reasoning": [
                "Solve: {input}",
                "Calculate: {input}",
                "Work out: {input}",
                "Compute: {input}",
                "Determine: {input}",
            ],
        }

        self.langs = ["Spanish", "French", "German", "Japanese", "Chinese", "Korean"]

        # 示例数据
        self.example_inputs = {
            "summarization": [
                "The Industrial Revolution was a period from the 18th to 19th century where major changes in agriculture, manufacturing, mining, transportation, and technology had a profound effect on the social, economic and cultural conditions of the times.",
                "Photosynthesis is the process used by plants to convert light energy into chemical energy. This energy is then used to fuel the plant's activities.",
            ],
            "qna": [
                "What is the capital of Germany?",
                "Why is the sky blue?",
                "How does photosynthesis work?",
                "What is the largest planet in our solar system?",
            ],
            "codeGeneration": [
                "create a function to calculate factorial",
                "write a Python script to read a CSV file",
                "implement a bubble sort algorithm",
                "create a function to check if a number is prime",
            ],
            "classification": [
                "apple, banana, carrot, dog, cat",
                " soccer, basketball, swimming, chess",
                " rose, tulip, oak, pine, maple",
            ],
            "translation": [
                "Hello, how are you today?",
                "I love eating pizza on Fridays.",
                "The weather is beautiful today.",
            ],
            "creativeWriting": [
                "a主人公 who discovers they have magical powers",
                "a story about a time traveler",
                "a protagonist facing their worst fear",
                "an adventure in a mysterious forest",
            ],
            "editing": [
                "He finnished his meals and left the resturant.",
                "Their going to the park tommorow.",
                "I has a apple and a orange.",
            ],
            "brainstorming": [
                "ways to reduce plastic waste",
                "business ideas for 2024",
                "topics for a science fair project",
                "ways to improve work-life balance",
            ],
            "comparision": [
                "iOS vs Android",
                "merits of electric cars vs gasoline cars",
                "differences between Linux and Windows",
            ],
            "analysis": [
                "causes of climate change",
                "impact of social media on teenagers",
                "factors leading to the Renaissance",
            ],
            "reasoning": [
                "calculate the factorial of 5",
                "find the next number in the sequence: 2, 4, 8, 16...",
                "if a train travels 60 mph for 2.5 hours, how far does it go?",
                "solve for x: 2x + 5 = 15",
            ],
        }

    def generate_prompts(self, task_type: str, n: int) -> List[Dict]:
        """为指定任务类型生成 prompts"""
        prompts = []

        if task_type not in self.templates:
            return prompts

        templates = self.templates[task_type]
        example_inputs = self.example_inputs.get(task_type, ["some content"])

        for i in range(n):
            template = random.choice(templates)
            input_text = random.choice(example_inputs)

            # 处理特殊模板
            if "{lang}" in template and task_type == "translation":
                lang = random.choice(self.langs)
                prompt = template.format(lang=lang, input=input_text)
            else:
                prompt = template.format(input=input_text)

            # 根据任务类型生成对应的 outputs
            output = self._generate_output(task_type, input_text)

            prompts.append({
                "instruction": prompt,
                "input": "",
                "output": output,
                "task_type": task_type,
            })

        return prompts

    def _generate_output(self, task_type: str, input_text: str) -> str:
        """为指定任务类型生成 output"""
        outputs = {
            "summarization": f"This text is about: {input_text[:50]}... The key points include the main information and important details.",
            "qna": f"The answer to your question is: Based on the information provided, the most likely answer is that it involves key concepts related to {input_text[:30]}...",
            "codeGeneration": f"Here's the implementation:\n\ndef solution():\n    # Implementation for: {input_text[:40]}\n    result = None\n    return result\n\nThe code follows best practices and handles edge cases.",
            "classification": f"Classification results:\n- Item 1: Category A\n- Item 2: Category B\n- Item 3: Category C\nBased on the features, these items belong to different categories.",
            "translation": f"Translation:\nInput: {input_text}\nOutput: Hola, esto es una traduccion de ejemplo. (Spanish translation)",
            "creativeWriting": f"Once upon a time, there was a story about {input_text}. The protagonist faced many challenges but ultimately succeeded in their quest.",
            "editing": f"Corrected version:\nThe text has been edited for grammar, spelling, and style improvements. The meaning remains the same.",
            "brainstorming": f"Here are some ideas:\n1. First idea related to {input_text[:30]}\n2. Second idea about {input_text[:30]}\n3. Third idea for {input_text[:30]}\n\nThese are just a few suggestions.",
            "comparision": f"Comparison Analysis:\nItem A: {input_text}\nItem B: Similar concept\n\nKey similarities and differences are highlighted above.",
            "analysis": f"Analysis of {input_text[:30]}:\n1. Primary factor: relevance\n2. Secondary factor: impact\n3. Tertiary factor: significance\n\nThese factors contribute to the overall analysis.",
            "reasoning": f"Solution:\nStep 1: Analyze the problem\nStep 2: Identify key components\nStep 3: Calculate/Reason through the solution\n\nFinal answer: The result is obtained by applying standard methods.",
        }
        return outputs.get(task_type, "Generated output for this task.")


def main():
    """主函数：生成扩展数据集"""
    print("数据扩展生成器")
    print("=" * 50)

    expander = DataExpander()

    # 任务类型列表（至少 10 种）
    task_types = [
        "summarization", "qna", "codeGeneration", "classification",
        "translation", "creativeWriting", "editing", "brainstorming",
        "comparision", "analysis", "reasoning", "instruction"
    ]

    # 每个任务类型生成的数量
    samples_per_type = 500

    all_data = []

    for task_type in task_types:
        print(f"\n生成 {task_type} 类型数据 ({samples_per_type} 样本)...")
        data = expander.generate_prompts(task_type, samples_per_type)
        all_data.extend(data)
        print(f"  生成了 {len(data)} 个样本")

    # 创建 DataFrame
    df = pd.DataFrame(all_data)
    print(f"\n总样本数: {len(df)}")

    # 保存为 CSV
    output_path = "data/expanded.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"已保存到 {output_path}")

    # 保存统计信息
    stats = {
        "total_samples": len(df),
        "task_type_distribution": df["task_type"].value_counts().to_dict(),
    }

    with open("data/expanded_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"统计信息已保存到 data/expanded_stats.json")

    # 显示任务类型分布
    print("\n任务类型分布:")
    print(df["task_type"].value_counts())

    return df


if __name__ == "__main__":
    main()
