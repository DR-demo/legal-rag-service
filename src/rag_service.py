"""检索服务: 这里把项目2的离线 RAG 改造成供 HTTP 服务调用的长驻检索组件.

相比 rag_pipeline.py 的离线检索, 这里多了五项升级, 均可在 configs/config.yaml 的 rag 段开关:
  1. 双路加权融合 (fusion=weighted) 取代固定 RRF, 向量与关键词的权重可调
  2. 同条去重: 索引里条级与款级切片并存, 同一条号只保留一个切片, 不浪费上下文
  3. Reranker 精排: 候选池用交叉编码器重排后再截 top_k
  4. 查询改写: 口语问题先转成法律术语检索词
  5. 检索与改写结果缓存

索引只加载一次 (load), 之后所有请求共享, 避免每次请求重复读 6MB 索引和重建 BM25.
"""
import os
import re
import time
import threading
import yaml
from collections import OrderedDict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PROJECT_ROOT, "configs", "config.yaml"), "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

RAG_CFG = CONFIG["rag"]

CN_DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}


def cn2int(text):
    """把 '五百八十五' / '585' 这类条号统一成整数, 供引用守卫比对."""
    text = text.strip()
    if text.isdigit():
        return int(text)
    if not text:
        return None
    total, section = 0, 0
    for ch in text:
        if ch in CN_DIGITS:
            section = CN_DIGITS[ch]
        elif ch == "十":
            total += (section if section else 1) * 10
            section = 0
        elif ch == "百":
            total += (section if section else 1) * 100
            section = 0
        elif ch == "千":
            total += (section if section else 1) * 1000
            section = 0
        else:
            return None
    return total + section


def abs_path(p):
    """配置里的相对路径统一按项目根解析, 避免换工作目录后找不到模型."""
    return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)


class RAGService:
    def __init__(self):
        self.lock = threading.Lock()
        self.loaded = False
        self.embedding_model = None
        self.vector_store = None
        self.bm25 = None
        self.chunks = []
        self.article_index = {}          # (法律名, 条号) -> 条级切片, 供同条去重用
        self.reranker = None
        self.reranker_error = None
        self.cache = OrderedDict()
        self.rewrite_cache = OrderedDict()

    # 加载
    def load(self):
        """加载 FAISS 索引, BM25 索引与同条映射; reranker 留到首次使用时再加载."""
        if self.loaded:
            return
        with self.lock:
            if self.loaded:
                return
            from src.embedding import EmbeddingModel
            from src.vector_store import VectorStore
            from src.bm25_retriever import BM25Retriever

            t0 = time.time()
            self.embedding_model = EmbeddingModel(abs_path(RAG_CFG["embedding_model"]))
            self.vector_store = VectorStore(self.embedding_model.dim, abs_path(RAG_CFG["index_dir"]))
            self.vector_store.load()
            self.chunks = self.vector_store.chunks
            self.bm25 = BM25Retriever()
            self.bm25.build_index(self.chunks)

            for c in self.chunks:
                if c.metadata.get("level") == "article":
                    self.article_index[(c.law_name, c.article_number)] = c

            self.loaded = True
            print("[RAGService] 索引加载完成: {} 个切片, 其中条级 {} 条, 耗时 {:.1f}s".format(
                len(self.chunks), len(self.article_index), time.time() - t0))

    def _get_reranker(self):
        """reranker 懒加载: 首次检索时才读模型, 服务启动不被拖慢."""
        if self.reranker is not None or self.reranker_error is not None:
            return self.reranker
        with self.lock:
            if self.reranker is not None or self.reranker_error is not None:
                return self.reranker
            from sentence_transformers import CrossEncoder
            path = abs_path(RAG_CFG["rerank"]["model"])
            if not os.path.isdir(path):
                self.reranker_error = "未找到 reranker 模型: {}".format(path)
                print("[RAGService] {}".format(self.reranker_error))
                return None
            try:
                self.reranker = CrossEncoder(
                    path,
                    max_length=RAG_CFG["rerank"].get("max_length", 512),
                    device=RAG_CFG["rerank"].get("device", "cpu"),
                )
                print("[RAGService] reranker 加载完成: {}".format(path))
            except Exception as e:
                self.reranker_error = "reranker 加载失败: {}".format(e)
                print("[RAGService] {}".format(self.reranker_error))
            return self.reranker

    # 查询改写
    REWRITE_PROMPT = (
        "你是法律检索专家。请把下面的口语化法律咨询改写为用于检索法条的关键词序列。\n"
        "要求：\n"
        "1. 只输出检索关键词，用空格分隔，不要输出句子、标点或任何解释\n"
        "2. 必须使用法律专业术语，例如把「15 岁的孩子买电脑」改写为"
        "「限制民事行为能力人 民事法律行为 效力待定 追认 法定代理人」\n"
        "3. 覆盖问题涉及的核心法律要件与可能的请求权基础\n\n"
        "问题：{question}\n\n检索关键词："
    )

    def rewrite_query(self, question, backend=None):
        """口语问题 -> 法律术语检索词. 失败或关闭时原样返回, 不阻塞检索.

        没有可用的改写后端 (ollama/deepseek 都不可用) 时静默关闭改写, 直接回退原问题
        """
        cfg = RAG_CFG["query_rewrite"]
        if not cfg.get("enabled", False):
            return question, None
        from src.generator import quick_complete, pick_rewrite_backend
        rw_backend = pick_rewrite_backend(backend)
        if rw_backend is None:
            return question, None
        cached = self.rewrite_cache.get(question)
        if cached is not None:
            return cached, "cache"
        try:
            raw = quick_complete(
                self.REWRITE_PROMPT.format(question=question),
                backend=rw_backend,
                max_tokens=cfg.get("max_tokens", 64),
                temperature=0.0,
            ).strip().splitlines()
            text = raw[0].strip() if raw else ""
            if not (2 <= len(text) <= 200):
                text = question
        except Exception as e:
            # 只打印一次, 避免每轮都刷屏; 改写失败本就走回退, 不影响检索
            if not getattr(self, "_rewrite_warn_once", False):
                self._rewrite_warn_once = True
                print("[RAGService] 查询改写失败, 已回退原问题 (后续不再提示): {}".format(e))
            text = question
        self._put(self.rewrite_cache, question, text)
        return text, None if text == question else "llm"

    # 检索
    def _dual_recall(self, query):
        """向量与 BM25 各召回 candidate_k 条, 返回 {chunk_id: {...}}."""
        k = RAG_CFG.get("candidate_k", 20)
        t0 = time.time()
        q_emb = self.embedding_model.encode_query(query)
        vector_results = self.vector_store.search(q_emb, top_k=k)
        t_vector = (time.time() - t0) * 1000

        t0 = time.time()
        bm25_results = self.bm25.search(query, top_k=k)
        t_bm25 = (time.time() - t0) * 1000

        pool = {}
        for rank, (chunk, score) in enumerate(vector_results, start=1):
            pool[chunk.chunk_id] = {
                "chunk": chunk, "vector_rank": rank, "vector_score": float(score),
                "bm25_rank": None, "bm25_score": 0.0,
            }
        for rank, (chunk, score) in enumerate(bm25_results, start=1):
            item = pool.get(chunk.chunk_id)
            if item is None:
                item = {
                    "chunk": chunk, "vector_rank": None, "vector_score": 0.0,
                    "bm25_rank": None, "bm25_score": 0.0,
                }
                pool[chunk.chunk_id] = item
            item["bm25_rank"] = rank
            item["bm25_score"] = float(score)
        return pool, t_vector, t_bm25

    @staticmethod
    def _minmax(values):
        lo, hi = min(values), max(values)
        if hi - lo < 1e-9:
            return [1.0 if v > 0 else 0.0 for v in values]
        return [(v - lo) / (hi - lo) for v in values]

    def _fuse(self, pool):
        """把两路候选融合成一个分数. weighted 用归一化加权, rrf 用排名倒数."""
        if not pool:
            return []
        if RAG_CFG.get("fusion", "rrf") == "weighted":
            w_v = RAG_CFG.get("vector_weight", 0.6)
            w_b = RAG_CFG.get("bm25_weight", 0.4)
            v_norm = self._minmax([i["vector_score"] for i in pool.values()])
            b_norm = self._minmax([i["bm25_score"] for i in pool.values()])
            for item, vn, bn in zip(pool.values(), v_norm, b_norm):
                item["fuse_score"] = w_v * vn + w_b * bn
        else:
            k = RAG_CFG.get("rrf_k", 60)
            for item in pool.values():
                score = 0.0
                if item["vector_rank"]:
                    score += 1.0 / (k + item["vector_rank"])
                if item["bm25_rank"]:
                    score += 1.0 / (k + item["bm25_rank"])
                item["fuse_score"] = score
        return sorted(pool.values(), key=lambda x: x["fuse_score"], reverse=True)

    def _dedup(self, fused):
        """同一条号只保留一个切片: 命中多个款时换成完整条文, 只命中一款就保留该款."""
        if not RAG_CFG.get("dedup_same_article", False):
            return fused
        min_chars = RAG_CFG.get("min_paragraph_chars", 0)
        groups = OrderedDict()
        for item in fused:
            c = item["chunk"]
            # 只有几个字的款级切片 (如第一百七十九条第(九)项「支付违约金」) 信息不完整,
            # 直接用所属整条替换, 免得占掉一个名额却提供不了依据
            if (min_chars and c.metadata.get("level") == "paragraph"
                    and len(c.content) < min_chars):
                parent = self.article_index.get((c.law_name, c.article_number))
                if parent is not None:
                    item = dict(item)
                    item["chunk"] = parent
                    item["promoted_from"] = c.chunk_id
                    c = parent
            groups.setdefault((c.law_name, c.article_number), []).append(item)

        out = []
        for key, items in groups.items():
            if len(items) == 1:
                out.append(items[0])
                continue
            best = items[0]
            article = self.article_index.get(key)
            if article is not None:
                # 同条命中多款, 用完整条文替代碎片化的款级切片
                merged = dict(best)
                merged["chunk"] = article
                merged["dedup_from"] = [i["chunk"].chunk_id for i in items]
                out.append(merged)
            else:
                out.append(best)
            out[-1]["dedup_count"] = len(items)
        out.sort(key=lambda x: x["fuse_score"], reverse=True)
        return out

    def _rerank(self, query, candidates):
        """交叉编码器精排. 模型缺失或报错时直接沿用融合排序, 不中断检索."""
        cfg = RAG_CFG.get("rerank", {})
        if not cfg.get("enabled", False) or not candidates:
            return candidates, None
        model = self._get_reranker()
        if model is None:
            return candidates, self.reranker_error
        pairs = [(query, "{} {}".format(c["chunk"].full_reference, c["chunk"].content))
                 for c in candidates]
        try:
            scores = model.predict(pairs)
        except Exception as e:
            return candidates, "reranker 推理失败: {}".format(e)
        for item, score in zip(candidates, scores):
            item["rerank_score"] = float(score)
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates, None

    def retrieve(self, query, top_k=None, backend=None, use_rewrite=None):
        """完整检索链路, 返回 (法条列表, 耗时与诊断信息)."""
        self.load()
        top_k = top_k or RAG_CFG["top_k"]
        cfg_rewrite = RAG_CFG["query_rewrite"]
        if use_rewrite is None:
            use_rewrite = cfg_rewrite.get("enabled", False)

        cache_key = (query, top_k, use_rewrite)
        hit = self.cache.get(cache_key) if RAG_CFG["cache"].get("enabled", True) else None
        if hit is not None:
            result, timings = hit
            timings = dict(timings, cache_hit=True)
            return result, timings

        timings = {"cache_hit": False}
        t0 = time.time()

        search_query = query
        if use_rewrite:
            search_query, src = self.rewrite_query(query, backend=backend)
            timings["rewrite_source"] = src or "disabled"
        timings["rewritten_query"] = search_query

        pool, t_vector, t_bm25 = self._dual_recall(search_query)
        fused = self._dedup(self._fuse(pool))
        timings["candidates"] = len(fused)

        fused, rerank_error = self._rerank(search_query, fused)
        timings["rerank_error"] = rerank_error

        picked = fused[:top_k]
        results = []
        for item in picked:
            c = item["chunk"]
            results.append({
                "chunk_id": c.chunk_id,
                "content": c.content,
                "reference": c.full_reference,
                "law_name": c.law_name,
                "article_number": c.article_number,
                "article_title": c.article_title,
                "score": round(float(item.get("rerank_score", item["fuse_score"])), 4),
                "retrieval_detail": {
                    "vector_rank": item["vector_rank"],
                    "bm25_rank": item["bm25_rank"],
                    "vector_score": round(item["vector_score"], 4),
                    "bm25_score": round(item["bm25_score"], 4),
                    "fuse_score": round(item["fuse_score"], 4),
                    "rerank_score": round(item["rerank_score"], 4) if "rerank_score" in item else None,
                },
            })

        timings["vector_ms"] = round(t_vector, 1)
        timings["bm25_ms"] = round(t_bm25, 1)
        timings["retrieve_ms"] = round((time.time() - t0) * 1000, 1)
        if RAG_CFG["cache"].get("enabled", True):
            self._put(self.cache, cache_key, (results, dict(timings)))
        return results, timings

    def _put(self, store, key, value):
        max_size = RAG_CFG["cache"].get("max_size", 500)
        store[key] = value
        store.move_to_end(key)
        while len(store) > max_size:
            store.popitem(last=False)

    # 检索调试: 三路对比 + 改写收益对照, 用于 /api/search 与调权重
    def compare(self, query, top_k=None):
        self.load()
        top_k = top_k or RAG_CFG["top_k"]

        # 三路必须站在同一起跑线: 都用改写后的检索词. 否则比出来的是
        # "改写前 vs 改写后"的差距, 而不是"向量 vs 关键词"的差距
        search_query = query
        if RAG_CFG["query_rewrite"].get("enabled", False):
            search_query, _ = self.rewrite_query(query)

        pool, _, _ = self._dual_recall(search_query)
        fused = self._fuse(pool)

        def pack(items, score_key):
            out = []
            for item in items[:top_k]:
                c = item["chunk"]
                out.append({
                    "reference": c.full_reference,
                    "article_number": c.article_number,
                    "content": c.content[:120],
                    "score": round(float(item.get(score_key, 0.0)), 4),
                })
            return out

        vector_only = sorted(pool.values(), key=lambda x: x["vector_score"], reverse=True)
        bm25_only = sorted(pool.values(), key=lambda x: x["bm25_score"], reverse=True)
        final, timings = self.retrieve(query, top_k=top_k)

        result = {
            "query": query,
            "rewritten_query": timings.get("rewritten_query", query),
            "vector_only": pack(vector_only, "vector_score"),
            "bm25_only": pack(bm25_only, "bm25_score"),
            "hybrid_fused": pack(fused, "fuse_score"),
            "hybrid_dedup_rerank": final,
            "timings": timings,
        }
        if search_query != query:
            raw, _ = self.retrieve(query, top_k=top_k, use_rewrite=False)
            result["without_rewrite"] = [{"reference": c["reference"]} for c in raw]
        return result


_SERVICE = None
_SERVICE_LOCK = threading.Lock()


def get_service():
    """进程内单例: 6MB 索引和 400MB 嵌入模型只加载一次."""
    global _SERVICE
    if _SERVICE is None:
        with _SERVICE_LOCK:
            if _SERVICE is None:
                _SERVICE = RAGService()
    return _SERVICE


def article_numbers(contexts):
    """抽取检索结果里的条号整数集合, 供引用守卫比对.

    索引里的 article_number 是中文写法('第五百八十五条'), 回答里的引用也是
    '第X条', 两边都统一成整数后才能比对; 兼容纯阿拉伯数字写法.
    """
    nums = set()
    for ctx in contexts:
        raw = str(ctx.get("article_number", "")).strip()
        m = re.search(r"第([0-9零一二三四五六七八九十百千]{1,12})条", raw)
        if not m:
            # 兼容没有 '第...条' 包裹的写法
            raw = raw.removeprefix("第").removesuffix("条")
            m = re.fullmatch(r"[0-9零一二三四五六七八九十百千]{1,12}", raw)
            if not m:
                continue
            raw = m.group()
        else:
            raw = m.group(1)
        num = cn2int(raw)
        if num is not None:
            nums.add(num)
    return nums
