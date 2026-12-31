"""生成后端封装: ollama / local_lora / deepseek 三选一, 统一非流式与流式接口.

三个后端对上层暴露同样的方法 (generate / stream / available), 服务层不关心具体是谁在生成.
后端按需加载: 只有真正被请求时才占用资源, 切换到别的后端会释放上一个后端占用的显存,
避免 8GB 显存被两个模型同时占满.
"""
import os
import time
import threading
import yaml
from dotenv import load_dotenv

load_dotenv()
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PROJECT_ROOT, "configs", "config.yaml"), "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

SERVE_CFG = CONFIG["serving"]
BACKEND_CFG = CONFIG["backends"]

import requests


class BackendError(RuntimeError):
    """后端不可用, 错误信息会直接展示在页面上."""


class RepeatStop:
    """
    重复退化终止器: 贪心解码(do_sample=False)遇到分布外问法会陷入词组死循环
    """

    def __init__(self, ngram=16, max_repeat=4):
        self.ngram = ngram
        self.max_repeat = max_repeat

    def __call__(self, input_ids, scores, **kwargs):
        seq = input_ids[0].tolist()
        span = self.ngram * self.max_repeat
        if len(seq) < self.ngram * 2:
            return False
        tail = seq[-span:]
        grams = [tuple(tail[i:i + self.ngram]) for i in range(len(tail) - self.ngram + 1)]
        if not grams:
            return False
        return max(grams.count(g) for g in set(grams)) >= self.max_repeat


class BaseBackend:
    name = "base"
    label = "未命名后端"

    def available(self):
        return True, "ok"

    def generate(self, prompt, **kwargs):
        raise NotImplementedError

    def stream(self, prompt, **kwargs):
        """逐段产出文本. 不支持流式的后端直接整段返回."""
        yield self.generate(prompt, **kwargs)

    def warmup(self):
        """提前把模型装好, 让首次加载的时间不计入生成耗时."""

    def release(self):
        """释放显存等独占资源."""


class OllamaBackend(BaseBackend):
    name = "ollama"
    label = "本地 ollama"

    def __init__(self):
        self.cfg = BACKEND_CFG["ollama"]

    def _url(self, path):
        return self.cfg["base_url"].rstrip("/") + path

    def available(self):
        try:
            r = requests.get(self._url("/api/tags"), timeout=5)
        except Exception:
            return False, "连不上 ollama 服务 ({}). 请先启动 ollama, 或改用其他后端.".format(
                self.cfg["base_url"])
        if r.status_code != 200:
            return False, "ollama 服务返回 HTTP {}".format(r.status_code)
        tags = {m.get("name", "") for m in r.json().get("models", [])}
        model = self.cfg["model"]
        if model not in tags:
            hint = "".join("\n  - {}".format(t) for t in sorted(tags)) or "\n  (当前没有任何模型)"
            return False, "ollama 里没有模型 {}. 执行: ollama pull {}\n已安装的模型:{}".format(
                model, model, hint)
        return True, "ok: {} @ {}".format(model, self.cfg["base_url"])

    def _payload(self, prompt, stream, **kwargs):
        return {
            "model": kwargs.get("model") or self.cfg["model"],
            "messages": [{"role": "user", "content": prompt}],
            "stream": stream,
            "options": {
                "temperature": kwargs.get("temperature", self.cfg["temperature"]),
                "num_predict": kwargs.get("num_predict", self.cfg["num_predict"]),
                "num_ctx": self.cfg["num_ctx"],
            },
            "keep_alive": self.cfg["keep_alive"],
        }

    def generate(self, prompt, **kwargs):
        try:
            r = requests.post(self._url("/api/chat"),
                              json=self._payload(prompt, False, **kwargs),
                              timeout=self.cfg["timeout"])
        except Exception as e:
            raise BackendError("调用 ollama 失败: {}".format(e))
        if r.status_code != 200:
            raise BackendError("ollama 返回 HTTP {}: {}".format(r.status_code, r.text[:200]))
        return r.json().get("message", {}).get("content", "").strip()

    def stream(self, prompt, **kwargs):
        read_timeout = self.cfg.get("stream_read_timeout", 30)
        try:
            r = requests.post(self._url("/api/chat"),
                              json=self._payload(prompt, True, **kwargs),
                              timeout=(5, read_timeout), stream=True)
        except Exception as e:
            raise BackendError("调用 ollama 失败: {}".format(e))
        if r.status_code != 200:
            raise BackendError("ollama 返回 HTTP {}: {}".format(r.status_code, r.text[:200]))
        got_any = False
        try:
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                import json
                try:
                    data = json.loads(line)
                except ValueError:
                    continue
                if data.get("error"):
                    raise BackendError("ollama 报错: {}".format(data["error"]))
                piece = data.get("message", {}).get("content", "")
                if piece:
                    got_any = True
                    yield piece
                if data.get("done"):
                    break
        except requests.exceptions.RequestException:
            # 在流式读取路径上 requests 会把读超时包装成 ConnectionError 而非 ReadTimeout,所以这里必须捕基类 RequestException, 只捕 ReadTimeout 会漏掉.
            if not got_any:
                raise BackendError("ollama 长时间无响应 (超过 {}s 没有任何输出)".format(read_timeout))
        finally:
            # 必须显式归还连接: requests 默认连接池只有 10 个, 流式响应不 close 会泄漏
            r.close()


class LocalLoraBackend(BaseBackend):
    name = "local_lora"
    label = "本地微调模型 (Qwen3-0.6B + LoRA)"

    # 同一份模型权重不能同时被多个请求调用 model.generate (GPU 上会直接卡死/崩溃),
    # 用一把进程级锁把生成串行化: 第二轮请求会等第一轮生成完再跑, 而不是并发抢模型.
    _gen_lock = threading.Lock()

    def __init__(self):
        self.cfg = BACKEND_CFG["local_lora"]
        self.model = None
        self.tokenizer = None
        # 正在生成的请求数: 有人在用模型时不允许 release, 否则会把正在跑的模型
        # 从显存里删掉, 导致生成线程崩溃、锁永远不释放 -> 整个服务卡死.
        self._active = 0
        self._active_lock = threading.Lock()

    def _begin(self):
        with self._active_lock:
            self._active += 1

    def _end(self):
        with self._active_lock:
            self._active = max(0, self._active - 1)

    @staticmethod
    def resolve_dtype(name):
        """按显卡算力挑精度"""
        import torch
        if name == "auto":
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
                return torch.bfloat16
            return torch.float16
        return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]

    def _load(self):
        if self.model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        base = self.cfg["model_name_or_path"]
        lora = self.cfg["lora_path"]
        if not os.path.isdir(os.path.join(PROJECT_ROOT, lora.replace("./", ""))):
            raise BackendError("未找到 LoRA 权重: {}. 请先运行 python main.py train".format(lora))
        dtype = self.resolve_dtype(self.cfg.get("dtype", "auto"))
        print("[LocalLoraBackend] 加载 {} + {} ({})".format(base, lora, dtype))
        model = AutoModelForCausalLM.from_pretrained(
            base,
            dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(model, lora)
        if self.cfg.get("merge_lora", True):
            # PEFT 未合并时每层要多跑 lora_A/lora_B 两次小矩阵乘, 单条逐 token 生成时 kernel launch 开销被放大
            model = model.merge_and_unload()
        tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True, use_fast=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.eval()
        self.model = model
        self.tokenizer = tokenizer

    def available(self):
        lora = os.path.join(PROJECT_ROOT, self.cfg["lora_path"].replace("./", ""))
        if not os.path.isdir(lora):
            return False, "未找到 LoRA 权重: {}. 请先运行 python main.py train".format(lora)
        return True, "ok: {} + {}".format(self.cfg["model_name_or_path"], self.cfg["lora_path"])

    def _gen_kwargs(self, inputs, **kwargs):
        return dict(
            **inputs,
            max_new_tokens=kwargs.get("max_new_tokens", self.cfg["max_new_tokens"]),
            do_sample=False,
            num_beams=1,
            pad_token_id=self.tokenizer.pad_token_id,
            repetition_penalty=self.cfg.get("repetition_penalty", 1.0),
        )

    def generate(self, prompt, **kwargs):
        import torch
        self._load()
        self._begin()
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
            with self._gen_lock:
                with torch.no_grad():
                    out = self.model.generate(**self._gen_kwargs(inputs, **kwargs))
            return self.tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        finally:
            self._end()

    def stream(self, prompt, **kwargs):
        from transformers import TextIteratorStreamer, StoppingCriteria, StoppingCriteriaList
        self._load()
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        gen_kwargs = self._gen_kwargs(inputs, **kwargs)
        gen_kwargs["streamer"] = streamer

        # 看门狗: 超过时限强制停下, 防止贪心死循环 / 异常让连接和显存锁一直挂着.
        # max_generate_seconds 为 0 时关闭
        # _DeadlineStop 正式继承 StoppingCriteria, 规避不同 transformers 版本对
        # StoppingCriteriaList 的类型校验差异 (否则 generate 中途抛异常会让流挂死)
        # RepeatStop 同理: 它只负责判定逻辑, 这里用多继承把它和真正的 StoppingCriteria
        max_seconds = self.cfg.get("max_generate_seconds") or 0
        criteria = []
        if max_seconds > 0:
            class _DeadlineStop(StoppingCriteria):
                def __init__(self, deadline):
                    self.deadline = deadline
                def __call__(self, input_ids, scores, **kwargs):
                    return time.monotonic() > self.deadline
            criteria.append(_DeadlineStop(time.monotonic() + max_seconds))
        class _RepeatStop(RepeatStop, StoppingCriteria):
            pass
        criteria.append(_RepeatStop(
            ngram=self.cfg.get("repeat_stop_ngram", 16),
            max_repeat=self.cfg.get("repeat_stop_max", 4)))
        if criteria:
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList(criteria)

        # 生成放到独立线程, 锁必须在 worker 线程里持有, 否则两个请求会并发进 model.generate.
        # gen_error 把子线程里的异常抛回主线程, 否则异常死在子线程、SSE 静默卡死.
        gen_error = {}
        def _run():
            self._begin()
            try:
                with self._gen_lock:
                    self.model.generate(**gen_kwargs)
            except Exception as e:
                gen_error["exc"] = e
            finally:
                # 关键兜底: model.generate 无论正常结束还是中途抛异常都必须强制 end(),
                # 否则 TextIteratorStreamer 的迭代器会永远阻塞 -> 主线程 for 循环卡死 ->
                # SSE 连接永远不结束 -> 前端页面干等卡死 (generate 异常路径下不一定会调 end)
                streamer.end()
                self._end()

        thread = threading.Thread(target=_run)
        thread.start()
        for piece in streamer:
            yield piece
        # 无论正常结束还是被看门狗/客户端中断打断, 都等后台线程跑完, 确保显存锁被释放
        thread.join()
        # 后台生成抛了异常 -> 抛给上层 SSE, 由 api.py 转成 error 事件 (而非静默卡死)
        if gen_error.get("exc") is not None:
            raise gen_error["exc"]

    def warmup(self):
        self._load()

    def release(self):
        with self._active_lock:
            # 正在生成时绝不释放, 否则会删掉正在跑的模型 -> 生成线程崩溃 -> 锁死 -> 全服务卡死
            if self._active > 0 or self.model is None:
                return
            import torch
            del self.model
            self.model = None
            self.tokenizer = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[LocalLoraBackend] 已释放显存")


class DeepseekBackend(BaseBackend):
    name = "deepseek"
    label = "DeepSeek 云端 API"

    def __init__(self):
        self.cfg = BACKEND_CFG["deepseek"]

    def _client(self, **kwargs):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=kwargs.get("model") or self.cfg["model"],
            base_url=os.getenv("DEEPSEEK_BASE_URL"),
            api_key=os.getenv("DEEPSEEK_API_KEY"),
            temperature=kwargs.get("temperature", self.cfg["temperature"]),
            max_tokens=kwargs.get("max_tokens", self.cfg["max_tokens"]),
            timeout=self.cfg["timeout"],
        )

    def available(self):
        if not os.getenv("DEEPSEEK_API_KEY"):
            return False, "未配置 DEEPSEEK_API_KEY, 请检查项目根目录的 .env"
        return True, "ok: {}".format(self.cfg["model"])

    def generate(self, prompt, **kwargs):
        try:
            return self._client(**kwargs).invoke(prompt).content.strip()
        except Exception as e:
            raise BackendError("调用 DeepSeek 失败: {}".format(e))

    def stream(self, prompt, **kwargs):
        try:
            for chunk in self._client(**kwargs).stream(prompt):
                if chunk.content:
                    yield chunk.content
        except Exception as e:
            raise BackendError("调用 DeepSeek 失败: {}".format(e))


BACKENDS = {
    "ollama": OllamaBackend,
    "local_lora": LocalLoraBackend,
    "deepseek": DeepseekBackend,
}

_instances = {}
_lock = threading.Lock()


def get_backend(name=None, unload_others=False):
    """按名字取后端实例 (懒加载).

    unload_others 只在真正要用某个后端生成时才置 True: 显存有限, 两个模型不能同时常驻.
    可用性探测 (backend_status) 与查询改写都不能带这个参数, 否则探测一次 ollama
    就会把已经加载好的微调模型从显存里踢出去, 下次提问又得重新加载.
    """
    name = name or SERVE_CFG["backend"]
    if name not in BACKENDS:
        raise BackendError("未知后端: {}, 可选 {}".format(name, "/".join(BACKENDS)))
    with _lock:
        if name not in _instances:
            _instances[name] = BACKENDS[name]()
        if unload_others:
            for other, instance in _instances.items():
                if other != name:
                    instance.release()
        return _instances[name]


def backend_status(name=None):
    """健康检查用: 返回 (是否可用, 说明)."""
    try:
        backend = get_backend(name)
    except BackendError as e:
        return False, str(e)
    try:
        return backend.available()
    except Exception as e:
        return False, str(e)


_status_cache = {}


def _status_cached(name, ttl=30):
    """后端可用性探测带短缓存, 避免每次检索都去连一次 ollama."""
    now = time.time()
    hit = _status_cache.get(name)
    if hit and now - hit[0] < ttl:
        return hit[1]
    result = backend_status(name)
    _status_cache[name] = (now, result)
    return result


def pick_rewrite_backend(current=None):
    """
    查询改写交给谁做: 改写需要通用指令跟随能力, 0.6B 微调模型干不了这个活
    """
    name = CONFIG["rag"]["query_rewrite"].get("backend", "auto")
    if name not in ("auto", "local_lora"):
        return name
    for candidate in ("ollama", "deepseek"):
        if _status_cached(candidate)[0]:
            return candidate
    return None


def quick_complete(prompt, backend=None, max_tokens=64, temperature=0.0):
    """给查询改写这类短任务用的一次性调用, 不做流式.

    backend 为 None 时 (没有可用的改写后端) 直接返回空串, 由调用方回退原问题.
    """
    if backend is None:
        return ""
    b = get_backend(backend)
    if isinstance(b, OllamaBackend):
        return b.generate(prompt, num_predict=max_tokens, temperature=temperature)
    if isinstance(b, DeepseekBackend):
        return b.generate(prompt, max_tokens=max_tokens, temperature=temperature)
    return b.generate(prompt, max_new_tokens=max_tokens)


def generate_with(prompt, backend=None, stream=False):
    """统一生成入口: stream=True 返回生成器, 否则返回完整字符串."""
    b = get_backend(backend, unload_others=True)
    b.warmup()                 # 模型加载不计入生成耗时, 否则首个请求会显得极慢
    t0 = time.time()
    if stream:
        def wrapped():
            for piece in b.stream(prompt):
                yield piece
        return wrapped(), t0
    return b.generate(prompt), t0
