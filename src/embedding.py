"""嵌入模型封装: 使用 BGE 中文嵌入模型"""
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self, model_name="./models/bge-base-zh-v1.5"):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_embedding_dimension()

    def encode(self, texts, normalize=True):
        """
        对文本列表生成嵌入向量
        Args:
            texts: 文本列表
            normalize: 是否归一化 (归一化后点积=余弦相似度)
        Returns:
            shape=(N, dim) 的 numpy 数组
        """
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            batch_size=32,
        )
        return np.array(embeddings, dtype=np.float32)

    def encode_query(self, query, normalize=True):
        """对单个查询生成嵌入向量"""
        # BGE 模型推荐为查询添加前缀
        query_with_prefix = f"为这个句子生成表示以用于检索相关文章：{query}"
        return self.encode([query_with_prefix], normalize=normalize)[0]
