"""FastAPI 服务层: 把检索与生成串成可访问的 HTTP 接口, 并托管前端页面.

接口一览:
  GET  /                   前端页面
  GET  /api/health         服务与后端健康状态
  GET  /api/backends       三个生成后端的可用性与切换说明
  POST /api/search         只看检索结果 (三路对比, 调权重时用)
  POST /api/ask            问答 (非流式)
  POST /api/ask/stream     问答 (SSE 流式, 页面默认走这个)

启动: python main.py serve  (默认 http://127.0.0.1:8000)
"""
import os
import re
import time
import json
import uuid
import threading
import webbrowser
from collections import OrderedDict

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.rag_service import article_numbers

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PROJECT_ROOT, "configs", "config.yaml"), "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

SERVE_CFG = CONFIG["serving"]
BACKEND_CFG = CONFIG["backends"]
RAG_CFG = CONFIG["rag"]
# main.py serve --backend 通过环境变量覆盖配置里的默认值
SERVE_CFG["backend"] = os.environ.get("PROJECT3_BACKEND") or SERVE_CFG["backend"]
WEB_DIR = os.path.join(PROJECT_ROOT, SERVE_CFG["web_dir"])

CN_DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}


# 引用守卫: 从回答里抽出法条条号, 检查是否落在检索到的法条集合内
def cn2int(text):
    """把 '五百八十五' / '585' 这类条号统一成整数."""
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


def extract_cited_articles(answer):
    """抽出回答中出现的 '第X条' 条号 (去重保序)."""
    found = []
    for raw in re.findall(r"第([0-9零一二三四五六七八九十百千]{1,12})条", answer):
        num = cn2int(raw)
        if num is not None and num not in found:
            found.append(num)
    return found


def check_citations(answer, retrieved_numbers):
    """比对回答引用的条号与检索到的条号, 返回支持/未获支持两类."""
    supported, unsupported = [], []
    for num in extract_cited_articles(answer):
        (supported if num in retrieved_numbers else unsupported).append(num)
    return {"supported": supported, "unsupported": unsupported}


# 提示词构造
RAG_SYSTEM = (
    "你是一个专业的中国法律顾问。只能依据下面提供的法律条文回答问题。\n"
    "要求：\n"
    "1. 只引用提供的条文，不得编造未提供的法条；引用时注明条号\n"
    "2. 先定性，再引法条，最后给结论，分点阐述\n"
    "3. 提供的条文不足以回答时，明确说明“根据现有法条无法确定”\n"
    "4. 回答末尾提示：以上分析仅供参考，具体法律问题建议咨询专业律师"
)


def build_rag_prompt(question, contexts, history=None):
    """给 ollama / deepseek 用的提示词: 检索到的条文 + 多轮历史 + 问题."""
    blocks = []
    for i, ctx in enumerate(contexts, 1):
        blocks.append("[{0}] {1}\n{2}".format(i, ctx["reference"], ctx["content"]))
    parts = [RAG_SYSTEM, "\n参考法律条文：\n" + "\n".join(blocks)]
    if history:
        hist = "\n".join("用户：{}\n助手：{}".format(h["question"], h["answer"]) for h in history)
        parts.append("\n此前的对话：\n" + hist)
    parts.append("\n用户问题：{}\n\n请给出专业回答：".format(question))
    return "\n".join(parts)


def build_finetuned_prompt(question):
    """
    给 local_lora 用的提示词: 必须和训练时完全一致, 否则分布偏移, 输出质量反而下降.
    """
    from src.prompt_template import build_prompt, DEFAULT_INSTRUCTION
    return build_prompt(instruction=DEFAULT_INSTRUCTION, input_text=question, use_fewshot=False)


# 非法学话题拦截: 与法律无关的问题直接拒答, 不检索也不生成
_OFF_CFG = RAG_CFG.get("off_topic_guard", {})
_LEGAL_KEYWORDS = _OFF_CFG.get("legal_keywords", [])
_OFF_REPLY = _OFF_CFG.get("reply", "我是法律助手，只回答与法律相关的问题。")


def is_off_topic(question):
    """
    没有法律关键词就一律当作无关话题拒答, 不检索、不生成.
    """
    if not _OFF_CFG.get("enabled", False):
        return False
    q = question.strip()
    return not any(kw in q for kw in _LEGAL_KEYWORDS)


# 会话历史
class SessionStore:
    """内存态多轮历史, 上限按配置裁剪, 重启即清空."""

    def __init__(self):
        self.lock = threading.Lock()
        self.sessions = OrderedDict()

    def get(self, session_id):
        with self.lock:
            return list(self.sessions.get(session_id, []))

    def append(self, session_id, question, answer):
        cfg = SERVE_CFG["session"]
        with self.lock:
            history = self.sessions.setdefault(session_id, [])
            history.append({
                "question": question,
                "answer": answer[:cfg.get("answer_chars", 600)],
            })
            while len(history) > cfg.get("max_turns", 3):
                history.pop(0)
            self.sessions.move_to_end(session_id)
            while len(self.sessions) > cfg.get("max_sessions", 100):
                self.sessions.popitem(last=False)

SESSIONS = SessionStore()


# 请求/响应模型
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: str = ""
    backend: str = ""
    top_k: int = 0
    use_rewrite: bool = True
    use_history: bool = True


class SearchRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = 0


# 应用
def create_app():
    app = FastAPI(title="法律问答服务", description="RAG + LoRA 微调的法律咨询服务化", version="1.0")

    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
    )

    @app.on_event("startup")
    def startup():
        from src.rag_service import get_service
        get_service().load()
        backend = SERVE_CFG["backend"]
        print("\n服务已就绪: http://{}:{}".format(SERVE_CFG["host"], SERVE_CFG["port"]))
        print("当前生成后端: {}".format(backend))
        if SERVE_CFG.get("auto_open_browser", False) and not os.environ.get("_P3_NO_BROWSER"):
            threading.Timer(
                1.5,
                lambda: webbrowser.open(
                    "http://{}:{}".format(SERVE_CFG["host"], SERVE_CFG["port"])),
            ).start()

    @app.get("/")
    def index():
        path = os.path.join(WEB_DIR, "index.html")
        if not os.path.isfile(path):
            raise HTTPException(404, "缺少前端页面: {}".format(path))
        return FileResponse(path)

    @app.get("/api/health")
    def health():
        from src.rag_service import get_service
        from src.generator import backend_status
        svc = get_service()
        ok, detail = backend_status(SERVE_CFG["backend"])
        return {
            "status": "ok",
            "backend": SERVE_CFG["backend"],
            "backend_available": ok,
            "backend_detail": detail,
            "index_loaded": svc.loaded,
            "chunks": len(svc.chunks),
            "rag": {
                "fusion": RAG_CFG.get("fusion"),
                "candidate_k": RAG_CFG.get("candidate_k"),
                "rerank": RAG_CFG["rerank"].get("enabled"),
                "query_rewrite": RAG_CFG["query_rewrite"].get("enabled"),
                "dedup_same_article": RAG_CFG.get("dedup_same_article"),
                "cache_enabled": RAG_CFG["cache"].get("enabled"),
            },
        }

    @app.get("/api/backends")
    def backends():
        from src.generator import backend_status, BACKENDS
        out = []
        for name in BACKENDS:
            ok, detail = backend_status(name)
            out.append({
                "name": name,
                "available": ok,
                "detail": detail,
                "is_default": name == SERVE_CFG["backend"],
                "model": BACKEND_CFG[name].get("model", BACKEND_CFG[name].get("lora_path", "")),
            })
        return {"backends": out, "current": SERVE_CFG["backend"]}

    @app.post("/api/search")
    def search(req: SearchRequest):
        from src.rag_service import get_service
        question = req.question.strip()
        if len(question) > SERVE_CFG["max_question_chars"]:
            raise HTTPException(400, "问题过长, 上限 {} 字".format(SERVE_CFG["max_question_chars"]))
        return get_service().compare(question, top_k=req.top_k or None)

    def prepare(req: AskRequest):
        """检索 + 组提示词, 流式与非流式共用.
        返回里带 off_topic=True 时表示命中非法学话题, 上层直接返回拒答文案,
        不检索、不生成, 也不写多轮历史.
        """
        from src.rag_service import get_service
        question = req.question.strip()
        if len(question) > SERVE_CFG["max_question_chars"]:
            raise HTTPException(400, "问题过长, 上限 {} 字".format(SERVE_CFG["max_question_chars"]))

        backend_name = req.backend or SERVE_CFG["backend"]

        # 非法学话题: 短路, 不走 RAG
        if is_off_topic(question):
            return {
                "question": question,
                "backend": backend_name,
                "prompt": "",
                "contexts": [],
                "timings": {},
                "history": [],
                "multi_turn": False,
                "off_topic": True,
                "answer": _OFF_REPLY,
            }

        history = SESSIONS.get(req.session_id) if (req.session_id and req.use_history) else []
        # 微调模型训练时输入只有问题, 拼历史会造成分布偏移, 故不启用多轮
        multi_turn = backend_name != "local_lora"

        contexts, timings = get_service().retrieve(
            question, top_k=req.top_k or None, backend=backend_name, use_rewrite=req.use_rewrite)

        if backend_name == "local_lora":
            prompt = build_finetuned_prompt(question)
        else:
            prompt = build_rag_prompt(question, contexts, history if multi_turn else None)

        return {
            "question": question,
            "backend": backend_name,
            "prompt": prompt,
            "contexts": contexts,
            "timings": timings,
            "history": history if multi_turn else [],
            "multi_turn": multi_turn,
        }

    def finalize(prepared, answer, t0):
        """生成结束后的收尾: 引用守卫 + 写历史 + 统计耗时."""
        retrieved_numbers = article_numbers(prepared["contexts"])
        guard = (check_citations(answer, retrieved_numbers)
                 if SERVE_CFG["citation_guard"].get("enabled", True)
                 else {"supported": [], "unsupported": []})
        prepared["timings"]["generate_ms"] = round((time.time() - t0) * 1000, 1)
        prepared["timings"]["total_ms"] = round(
            prepared["timings"].get("retrieve_ms", 0) + prepared["timings"]["generate_ms"], 1)
        if prepared["multi_turn"] and prepared.get("session_id"):
            SESSIONS.append(prepared["session_id"], prepared["question"], answer)
        return {
            "question": prepared["question"],
            "rewritten_query": prepared["timings"].get("rewritten_query"),
            "answer": answer,
            "sources": [c["reference"] for c in prepared["contexts"]],
            "contexts": prepared["contexts"],
            "citations": guard,
            "backend": prepared["backend"],
            "multi_turn": prepared["multi_turn"],
            "session_id": prepared.get("session_id", ""),
            "timings": prepared["timings"],
        }

    @app.post("/api/ask")
    def ask(req: AskRequest):
        from src.generator import generate_with, BackendError
        if not req.session_id:
            req.session_id = uuid.uuid4().hex
        prepared = prepare(req)
        prepared["session_id"] = req.session_id
        # 非法学话题: 直接返回拒答, 不检索不生成
        if prepared.get("off_topic"):
            return {
                "question": prepared["question"],
                "answer": prepared["answer"],
                "sources": [], "contexts": [], "citations": {"supported": [], "unsupported": []},
                "backend": prepared["backend"], "multi_turn": False,
                "session_id": req.session_id,
                "timings": {"off_topic": True},
            }
        try:
            answer, t0 = generate_with(prepared["prompt"], backend=prepared["backend"], stream=False)
        except BackendError as e:
            return {"error": str(e), "backend": prepared["backend"],
                    "contexts": prepared["contexts"], "timings": prepared["timings"]}
        return finalize(prepared, answer, t0)

    @app.post("/api/ask/stream")
    def ask_stream(req: AskRequest):
        from src.generator import generate_with, BackendError
        if not req.session_id:
            req.session_id = uuid.uuid4().hex

        def event_iter():
            def sse(event, data):
                return "event: {}\ndata: {}\n\n".format(event, json.dumps(data, ensure_ascii=False))

            try:
                prepared = prepare(req)
            except HTTPException as e:
                yield sse("error", {"message": e.detail})
                return
            prepared["session_id"] = req.session_id
            yield sse("meta", {
                "question": prepared["question"],
                "rewritten_query": prepared["timings"].get("rewritten_query"),
                "backend": prepared["backend"],
                "multi_turn": prepared["multi_turn"],
                "session_id": req.session_id,
                "sources": [c["reference"] for c in prepared["contexts"]],
                "contexts": prepared["contexts"],
                "timings": prepared["timings"],
            })
            # 非法学话题: 直接推送拒答, 不检索不生成
            if prepared.get("off_topic"):
                yield sse("done", {
                    "question": prepared["question"],
                    "answer": prepared["answer"],
                    "sources": [], "contexts": [],
                    "citations": {"supported": [], "unsupported": []},
                    "backend": prepared["backend"], "multi_turn": False,
                    "session_id": req.session_id,
                    "timings": {"off_topic": True},
                })
                return
            try:
                stream, t0 = generate_with(prepared["prompt"], backend=prepared["backend"], stream=True)
                pieces = []
                for piece in stream:
                    pieces.append(piece)
                    yield sse("token", {"text": piece})
                answer = "".join(pieces).strip()
                yield sse("done", finalize(prepared, answer, t0))
            except BackendError as e:
                yield sse("error", {"message": str(e), "backend": prepared["backend"]})
            except Exception as e:
                yield sse("error", {"message": "生成失败: {}".format(e)})

        return StreamingResponse(event_iter(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


app = create_app()
