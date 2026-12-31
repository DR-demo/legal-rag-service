"""
FAISS 向量存储: 本地轻量向量数据库
"""
import os
import json
import numpy as np
import faiss
from src.data_ingestion import LawChunk


class VectorStore:
    """FAISS 向量存储"""

    def __init__(self, dimension, index_dir):
        self.dimension = dimension
        self.index_dir = index_dir
        self.index = None
        self.chunks = []  # chunk_id 到切片的映射 (按索引顺序)
        os.makedirs(index_dir, exist_ok=True)

    def build_index(self, chunks, embeddings):
        """构建 FAISS 索引"""
        self.chunks = chunks
        # 使用 IndexFlatIP (内积), 因为嵌入已归一化, 内积=余弦相似度
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)
        print(f"[VectorStore] 索引构建完成, 共 {self.index.ntotal} 条, 维度 {self.dimension}")

    def search(self, query_embedding, top_k=5):
        """
        向量检索
        Returns:
            List of (chunk, score) 元组, 按相似度降序排列
        """
        if self.index is None:
            raise RuntimeError("索引尚未构建, 请先调用 build_index()")

        query_vector = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query_vector, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        return results

    def save(self, filename="faiss_index.bin"):
        """保存索引到磁盘"""
        if self.index is None:
            raise RuntimeError("索引尚未构建")
        index_path = os.path.join(self.index_dir, filename)
        faiss.write_index(self.index, index_path)
        # 同时保存 chunks 元数据
        chunks_path = os.path.join(self.index_dir, "chunks.json")
        chunks_data = []
        for c in self.chunks:
            chunks_data.append({
                "chunk_id": c.chunk_id, "law_name": c.law_name,
                "article_number": c.article_number, "article_title": c.article_title,
                "chapter": c.chapter, "section": c.section,
                "paragraph_number": c.paragraph_number, "content": c.content,
                "full_reference": c.full_reference, "metadata": c.metadata
            })
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(chunks_data, f, ensure_ascii=False, indent=2)
        print(f"[VectorStore] 索引已保存到 {index_path}")

    def load(self, filename="faiss_index.bin"):
        """从磁盘加载索引"""
        index_path = os.path.join(self.index_dir, filename)
        self.index = faiss.read_index(index_path)
        # 加载 chunks 元数据
        chunks_path = os.path.join(self.index_dir, "chunks.json")
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks_data = json.load(f)
        self.chunks = [LawChunk(**c) for c in chunks_data]
        print(f"[VectorStore] 索引已加载, 共 {self.index.ntotal} 条")
