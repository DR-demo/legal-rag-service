"""
BM25 关键词检索: 基于 rank_bm25 实现
"""
import jieba
from rank_bm25 import BM25Okapi


class BM25Retriever:
    """BM25 关键词检索器"""

    def __init__(self):
        self.bm25 = None
        self.chunks = []
        # 法律领域停用词
        self.stopwords = set("的 了 在 是 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好 自己 这".split())

    def tokenize(self, text):
        """中文分词 + 去停用词"""
        tokens = jieba.lcut(text)
        return [t for t in tokens if t.strip() and t not in self.stopwords and len(t) > 1]

    def build_index(self, chunks):
        """构建 BM25 索引"""
        self.chunks = chunks
        # 对每个切片的内容 (含标题和引用信息) 分词
        corpus = []
        for chunk in chunks:
            # 组合标题+内容, 提升检索效果
            text = f"{chunk.article_title} {chunk.content}"
            corpus.append(self.tokenize(text))
        self.bm25 = BM25Okapi(corpus)
        print(f"[BM25Retriever] 索引构建完成, 共 {len(chunks)} 条")

    def search(self, query, top_k=5):
        """
        BM25 检索
        Returns:
            List of (chunk, score) 元组, 按 BM25 分数降序排列
        """
        if self.bm25 is None:
            raise RuntimeError("索引尚未构建, 请先调用 build_index()")

        query_tokens = self.tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        # 获取 top_k 索引
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # 只返回有相关性的结果
                results.append((self.chunks[idx], float(scores[idx])))
        return results
