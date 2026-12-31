"""
混合检索: 向量检索 + BM25 检索
使用 RRF 融合
"""
# 混合检索器
class HybridRetriever:
    def __init__(self, vector_store, bm25_retriever, embedding_model, rrf_k=60):
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.embedding_model = embedding_model
        self.rrf_k = rrf_k

    def rrf_score(self, rank):
        """RRF 融合分数: 1 / (k + rank), rank 从 1 开始"""
        return 1.0 / (self.rrf_k + rank)

    def retrieve(self, query, top_k=5, vector_top_k=20, bm25_top_k=20):
        """
        混合检索
        Args:
            query: 用户查询
            top_k: 最终返回的结果数
            vector_top_k: 向量检索候选数
            bm25_top_k: BM25 检索候选数
        Returns:
            返回 (chunk, final_score, detail) 元组列表
            detail 包含 vector_rank, bm25_rank, vector_score, bm25_score
        """
        # 1. 向量检索
        query_embedding = self.embedding_model.encode_query(query)
        vector_results = self.vector_store.search(query_embedding, top_k=vector_top_k)

        # 2. BM25 检索
        bm25_results = self.bm25_retriever.search(query, top_k=bm25_top_k)

        # 3. RRF 融合
        fusion_scores = {}
        fusion_details = {}

        # 向量检索结果的 RRF 分数
        for rank, (chunk, score) in enumerate(vector_results, start=1):
            cid = chunk.chunk_id
            rrf = self.rrf_score(rank)
            fusion_scores[cid] = fusion_scores.get(cid, 0) + rrf
            if cid not in fusion_details:
                fusion_details[cid] = {"chunk": chunk}
            fusion_details[cid]["vector_rank"] = rank
            fusion_details[cid]["vector_score"] = score

        # BM25 检索结果的 RRF 分数
        for rank, (chunk, score) in enumerate(bm25_results, start=1):
            cid = chunk.chunk_id
            rrf = self.rrf_score(rank)
            fusion_scores[cid] = fusion_scores.get(cid, 0) + rrf
            if cid not in fusion_details:
                fusion_details[cid] = {"chunk": chunk}
            fusion_details[cid]["bm25_rank"] = rank
            fusion_details[cid]["bm25_score"] = score

        # 4. 按融合分数排序, 取 top_k
        sorted_chunks = sorted(fusion_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for cid, final_score in sorted_chunks:
            chunk = fusion_details[cid]["chunk"]
            detail = {k: v for k, v in fusion_details[cid].items() if k != "chunk"}
            results.append((chunk, final_score, detail))

        return results
