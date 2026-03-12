#!/usr/bin/env python3
"""
文本特征提取模块
实现长度、结构、词汇、风格等维度的特征提取
"""

import re
import math
from collections import Counter
from typing import Dict, List, Any

try:
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    # 尝试导入，失败则使用简化模式
    try:
        word_tokenize("test")
        HAS_NLTK = True
    except:
        HAS_NLTK = False
except ImportError:
    HAS_NLTK = False

try:
    import spacy
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False


class LengthFeatures:
    """长度特征提取器"""

    @staticmethod
    def extract(text: str) -> Dict[str, float]:
        """提取长度特征"""
        if not text:
            return {
                "char_count": 0.0,
                "word_count": 0.0,
                "sentence_count": 0.0,
                "avg_word_length": 0.0,
                "avg_sentence_length": 0.0,
                "max_word_length": 0.0,
            }

        # 字符数
        char_count = len(text)

        # 单词数（基于空白字符分割）
        words = text.split()
        word_count = len(words)

        # 句子数（基于标点符号）
        sentences = re.split(r'[.!?]+|[。！？]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        sentence_count = max(len(sentences), 1)

        # 平均单词长度
        avg_word_length = sum(len(w) for w in words) / word_count if word_count > 0 else 0

        # 平均句子长度
        avg_sentence_length = char_count / sentence_count if sentence_count > 0 else 0

        # 最大单词长度
        max_word_length = max(len(w) for w in words) if words else 0

        return {
            "char_count": float(char_count),
            "word_count": float(word_count),
            "sentence_count": float(sentence_count),
            "avg_word_length": float(avg_word_length),
            "avg_sentence_length": float(avg_sentence_length),
            "max_word_length": float(max_word_length),
        }


class StructureFeatures:
    """结构特征提取器"""

    @staticmethod
    def extract(text: str) -> Dict[str, float]:
        """提取结构特征"""
        if not text:
            return {
                "code_block_count": 0.0,
                "formula_count": 0.0,
                "list_count": 0.0,
                "bullet_point_count": 0.0,
                "numbered_list_count": 0.0,
                "header_count": 0.0,
                "quote_count": 0.0,
                "link_count": 0.0,
                "image_count": 0.0,
                "bracket_count": 0.0,
                "percent_brackets": 0.0,
            }

        # 代码块检测（markdown 代码块或缩进）
        code_block_count = len(re.findall(r'```[\s\S]*?```|`[^`]+`', text))
        # 检测缩进代码块（以4个空格或tab开头的行）
        indented_lines = re.findall(r'^\s{4,}[^\s]', text, re.MULTILINE)
        code_block_count += len(indented_lines) / 2  # 大约估计

        # 数学公式检测（LaTeX 格式）
        formula_count = len(re.findall(r'\$[^$]+\$|\\\([^)]+\\\)|\\\[[^\\]+\]', text))

        # 列表检测
        list_items = re.findall(r'^[-*+]\s+.+|^\d+\.\s+.+', text, re.MULTILINE)
        list_count = len(list_items)

        # 项目符号数量
        bullet_point_count = len(re.findall(r'^[-*+]\s+.+', text, re.MULTILINE))

        # 编号列表数量
        numbered_list_count = len(re.findall(r'^\d+\.\s+.+', text, re.MULTILINE))

        # 标题检测（markdown 标题）
        header_count = len(re.findall(r'^#+\s+.+', text, re.MULTILINE))

        # 引用检测
        quote_count = len(re.findall(r'^>\s*.+', text, re.MULTILINE))

        # 链接检测
        link_count = len(re.findall(r'https?://[^\s]+|\[[^\]]+\]\([^\)]+\)', text))

        # 图片检测
        image_count = len(re.findall(r'!\[.*\]\(.*\)', text))

        # 括号计数（用于代码/数学表达式）
        brackets = text.count('(') + text.count(')') + text.count('[') + text.count(']') + \
                   text.count('{') + text.count('}')
        percent_brackets = brackets / len(text) * 100 if text else 0

        return {
            "code_block_count": float(code_block_count),
            "formula_count": float(formula_count),
            "list_count": float(list_count),
            "bullet_point_count": float(bullet_point_count),
            "numbered_list_count": float(numbered_list_count),
            "header_count": float(header_count),
            "quote_count": float(quote_count),
            "link_count": float(link_count),
            "image_count": float(image_count),
            "bracket_count": float(brackets),
            "percent_brackets": float(percent_brackets),
        }


class VocabularyFeatures:
    """词汇特征提取器"""

    def __init__(self):
        self.stop_words = set()
        if HAS_NLTK:
            try:
                self.stop_words = set(stopwords.words('english'))
            except:
                pass

    def extract(self, text: str) -> Dict[str, float]:
        """提取词汇特征"""
        if not text:
            return self._empty_features()

        # 分词
        if HAS_NLTK:
            try:
                words = word_tokenize(text.lower())
            except:
                words = text.lower().split()
        else:
            words = text.lower().split()

        # 词性标注
        if HAS_NLTK:
            try:
                pos_tags = nltk.pos_tag(words)
                pos_counts = Counter(tag for _, tag in pos_tags)
            except:
                pos_counts = Counter()
        else:
            pos_counts = Counter()

        # 词频统计
        word_freq = Counter(words)
        total_words = len(words)
        vocab_richness = len(word_freq) / total_words if total_words > 0 else 0

        # 停用词比例
        stop_word_count = sum(1 for w in words if w in self.stop_words)
        stop_word_ratio = stop_word_count / total_words if total_words > 0 else 0

        # 词性分布
        pos_features = self._extract_pos_features(pos_counts, total_words)

        # 词汇多样性指标
        features = {
            "unique_word_count": float(len(word_freq)),
            "vocab_richness": float(vocab_richness),
            "stop_word_ratio": float(stop_word_ratio),
        }

        features.update(pos_features)
        return features

    def _extract_pos_features(self, pos_counts: Counter, total_words: int) -> Dict[str, float]:
        """提取词性分布特征"""
        if total_words == 0:
            return {
                "noun_ratio": 0.0,
                "verb_ratio": 0.0,
                "adj_ratio": 0.0,
                "adv_ratio": 0.0,
                "pron_ratio": 0.0,
                "prep_ratio": 0.0,
            }

        # 定义词性类别
        noun_tags = {'NN', 'NNS', 'NNP', 'NNPS'}
        verb_tags = {'VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ'}
        adj_tags = {'JJ', 'JJR', 'JJS'}
        adv_tags = {'RB', 'RBR', 'RBS'}
        pron_tags = {'PRP', 'PRP$', 'WP', 'WP$'}
        prep_tags = {'IN'}

        noun_count = sum(pos_counts[tag] for tag in noun_tags)
        verb_count = sum(pos_counts[tag] for tag in verb_tags)
        adj_count = sum(pos_counts[tag] for tag in adj_tags)
        adv_count = sum(pos_counts[tag] for tag in adv_tags)
        pron_count = sum(pos_counts[tag] for tag in pron_tags)
        prep_count = sum(pos_counts[tag] for tag in prep_tags)

        return {
            "noun_ratio": float(noun_count / total_words),
            "verb_ratio": float(verb_count / total_words),
            "adj_ratio": float(adj_count / total_words),
            "adv_ratio": float(adv_count / total_words),
            "pron_ratio": float(pron_count / total_words),
            "prep_ratio": float(prep_count / total_words),
        }

    def _empty_features(self) -> Dict[str, float]:
        """返回空特征"""
        return {
            "unique_word_count": 0.0,
            "vocab_richness": 0.0,
            "stop_word_ratio": 0.0,
            "noun_ratio": 0.0,
            "verb_ratio": 0.0,
            "adj_ratio": 0.0,
            "adv_ratio": 0.0,
            "pron_ratio": 0.0,
            "prep_ratio": 0.0,
        }


class StyleFeatures:
    """风格特征提取器"""

    @staticmethod
    def extract(text: str) -> Dict[str, float]:
        """提取风格特征"""
        if not text:
            return {
                "avg_word_length": 0.0,
                "passive_ratio": 0.0,
                "formality_score": 0.0,
                "complexity_score": 0.0,
                "emoji_count": 0.0,
                "all_caps_ratio": 0.0,
                "exclamation_ratio": 0.0,
                "question_ratio": 0.0,
            }

        words = text.split()
        if not words:
            return {
                "avg_word_length": 0.0,
                "passive_ratio": 0.0,
                "formality_score": 0.0,
                "complexity_score": 0.0,
                "emoji_count": 0.0,
                "all_caps_ratio": 0.0,
                "exclamation_ratio": 0.0,
                "question_ratio": 0.0,
            }

        # 平均单词长度
        avg_word_length = sum(len(w) for w in words) / len(words)

        # 被动语态检测（简单规则：be + ed/vin）
        passive_patterns = [
            r'\bis\s+\w+ed\b',
            r'\bwas\s+\w+ed\b',
            r'\bwere\s+\w+ed\b',
            r'\bbeen\s+\w+\b',
            r'\bare\s+\w+ed\b',
        ]
        passive_count = sum(len(re.findall(pattern, text.lower())) for pattern in passive_patterns)
        passive_ratio = passive_count / len(words) if words else 0

        # 正式度指标（基于词汇复杂度）
        complex_words = sum(1 for w in words if len(w) > 6)
        formality_score = complex_words / len(words) if words else 0

        # 复杂度指标（结合词汇多样性和平均句子长度）
        sentences = re.split(r'[.!?]+|[。！？]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences) if sentences else 0
        complexity_score = (avg_word_length * 0.3) + (avg_sentence_length * 0.2) + (formality_score * 0.5)

        # 表情符号计数
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE
        )
        emoji_count = len(emoji_pattern.findall(text))

        # 全大写单词比例
        all_caps_words = sum(1 for w in words if w.isupper() and len(w) > 1)
        all_caps_ratio = all_caps_words / len(words) if words else 0

        # 感叹号比例
        exclamation_count = text.count('!')
        exclamation_ratio = exclamation_count / len(text) * 100 if text else 0

        # 问号比例
        question_count = text.count('?')
        question_ratio = question_count / len(text) * 100 if text else 0

        return {
            "avg_word_length": float(avg_word_length),
            "passive_ratio": float(passive_ratio),
            "formality_score": float(formality_score),
            "complexity_score": float(complexity_score),
            "emoji_count": float(emoji_count),
            "all_caps_ratio": float(all_caps_ratio),
            "exclamation_ratio": float(exclamation_ratio),
            "question_ratio": float(question_ratio),
        }


class CompositeFeatures:
    """综合特征提取器（组合以上所有特征）"""

    def __init__(self):
        self.length_extractor = LengthFeatures()
        self.structure_extractor = StructureFeatures()
        self.vocab_extractor = VocabularyFeatures()
        self.style_extractor = StyleFeatures()

    def extract_all(self, text: str) -> Dict[str, float]:
        """提取所有特征"""
        features = {}

        # 长度特征
        length_features = self.length_extractor.extract(text)
        for k, v in length_features.items():
            features[f"length_{k}"] = v

        # 结构特征
        structure_features = self.structure_extractor.extract(text)
        for k, v in structure_features.items():
            features[f"structure_{k}"] = v

        # 词汇特征
        vocab_features = self.vocab_extractor.extract(text)
        for k, v in vocab_features.items():
            features[f"vocab_{k}"] = v

        # 风格特征
        style_features = self.style_extractor.extract(text)
        for k, v in style_features.items():
            features[f"style_{k}"] = v

        return features


def feature_names() -> List[str]:
    """返回所有特征名称"""
    # 长度特征
    length = ["length_" + k for k in LengthFeatures.extract("").keys()]

    # 结构特征
    structure = ["structure_" + k for k in StructureFeatures.extract("").keys()]

    # 词汇特征
    vocab = ["vocab_" + k for k in VocabularyFeatures()._empty_features().keys()]

    # 风格特征
    style = ["style_" + k for k in StyleFeatures.extract("").keys()]

    return length + structure + vocab + style


def batch_extract(texts: List[str]) -> List[Dict[str, float]]:
    """批量提取特征"""
    extractor = CompositeFeatures()
    return [extractor.extract_all(text) for text in texts]


if __name__ == "__main__":
    # 测试代码
    test_text = """
    Write a Python function to calculate the factorial of a number.
    The function should handle edge cases and raise appropriate errors.
    Example:
    ```python
    def factorial(n):
        if n < 0:
            raise ValueError("Negative numbers not supported")
        return 1 if n <= 1 else n * factorial(n - 1)
    ```
    """

    extractor = CompositeFeatures()
    features = extractor.extract_all(test_text)

    print("特征提取结果：")
    for k, v in sorted(features.items()):
        print(f"  {k}: {v:.4f}")
