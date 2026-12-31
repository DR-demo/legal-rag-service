"""
完整 RAG 流水线: 检索 + 生成 + 溯源
"""

import os
import yaml
from dotenv import load_dotenv

load_dotenv()
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "config.yaml")
with open(CONFIG_PATH, "r", encoding="utf-8") as config_file:
    CONFIG = yaml.safe_load(config_file)

rag_cfg = CONFIG["rag"]
DATA_PATH = os.path.join(PROJECT_ROOT, rag_cfg["data_path"])
INDEX_DIR = os.path.join(PROJECT_ROOT, rag_cfg["index_dir"])
EMBEDDING_MODEL = rag_cfg["embedding_model"]
RRF_K = rag_cfg["rrf_k"]


from src.data_ingestion import LawDataLoader
from src.embedding import EmbeddingModel
from src.vector_store import VectorStore
from src.bm25_retriever import BM25Retriever
from src.hybrid_retriever import HybridRetriever


class RAGPipeline:
    def __init__(self):
        self.embedding_model = None
        self.vector_store = None
        self.bm25_retriever = None
        self.hybrid_retriever = None
        self.chunks = []

    # 索引构建 / 加载
    def build_index(self):
        """构建完整索引 (数据加载 -> 切片 -> 向量化 -> BM25)"""
        print("构建法律知识库索引")

        # 1. 加载数据
        print("\n[1/4] 加载法条数据...")
        loader = LawDataLoader(DATA_PATH)
        self.chunks = loader.load()
        print(f"  加载完成, 共 {len(self.chunks)} 个切片 (条级+款级)")

        # 2. 初始化嵌入模型
        print("\n[2/4] 初始化嵌入模型...")
        self.embedding_model = EmbeddingModel(EMBEDDING_MODEL)
        print(f"  模型: {EMBEDDING_MODEL}, 维度: {self.embedding_model.dim}")

        # 3. 生成嵌入并构建向量索引
        print("\n[3/4] 生成向量嵌入并构建 FAISS 索引...")
        texts = [c.content for c in self.chunks]
        embeddings = self.embedding_model.encode(texts)
        self.vector_store = VectorStore(self.embedding_model.dim, INDEX_DIR)
        self.vector_store.build_index(self.chunks, embeddings)
        self.vector_store.save()

        # 4. 构建 BM25 索引
        print("\n[4/4] 构建 BM25 关键词索引...")
        self.bm25_retriever = BM25Retriever()
        self.bm25_retriever.build_index(self.chunks)

        # 5. 初始化混合检索器
        self.hybrid_retriever = HybridRetriever(
            self.vector_store, self.bm25_retriever, self.embedding_model, RRF_K
        )
        print("索引构建完成!")

    def load_index(self):
        """从磁盘加载已有索引"""
        print("[RAGPipeline] 加载索引...")
        self.embedding_model = EmbeddingModel(EMBEDDING_MODEL)
        self.vector_store = VectorStore(self.embedding_model.dim, INDEX_DIR)
        self.vector_store.load()
        self.chunks = self.vector_store.chunks
        self.bm25_retriever = BM25Retriever()
        self.bm25_retriever.build_index(self.chunks)
        self.hybrid_retriever = HybridRetriever(
            self.vector_store, self.bm25_retriever, self.embedding_model, RRF_K
        )
        print("[RAGPipeline] 索引加载完成")

    # 检索
    def retrieve(self, query, top_k=5):
        """
        检索相关法条
        Returns:
            检索结果列表, 每个包含 content, reference, score, detail
        """
        if self.hybrid_retriever is None:
            raise RuntimeError("请先构建或加载索引")

        results = self.hybrid_retriever.retrieve(query, top_k=top_k)
        output = []
        for chunk, score, detail in results:
            output.append({
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "reference": chunk.full_reference,
                "article_number": chunk.article_number,
                "article_title": chunk.article_title,
                "score": round(score, 4),
                "retrieval_detail": detail,
            })
        return output
