# 法律问答服务：RAG + LoRA 微调模型的本地服务化部署

## 项目描述

把项目里“训完即止”的法律模型做成一套真正能被访问的在线服务，本地 Ollama 大模型 / 本地微调 LoRA 模型 / 云端 API 三套生成后端可热切换，检索链路在原来「BGE 向量 + BM25 关键词 + RRF 融合」的基础上升级为「加权融合 → 同条去重 → 交叉编码器精排 → 查询改写 → 结果缓存」五段式，并在回答返回前做一次引用守卫，把“引用了检索不到的法条”直接标红。整套服务用 FastAPI 暴露接口，配一个单文件网页，浏览器提问即可看到带法条溯源的流式回答。

**核心工作**

1. **服务化架构（FastAPI + SSE 流式）**
   索引与模型在服务启动时一次性加载进内存常驻，后续请求共享，避免每问一次就重读 6MB 索引和重建 BM25。问答接口走 SSE 逐 token 推送，先返回检索到的法条，再边生成边显示；同时提供 `/api/search` 检索调试接口、`/api/health` 健康检查与 `/api/backends` 后端探测。
2. **三套生成后端统一封装与热切换**
   `ollama`（本地大模型，默认）、`local_lora`（本项目微调的 Qwen3-0.6B + LoRA）、`deepSeek`（云端 API）实现同一套 `generate / stream / available` 接口。后端按需加载，切换到另一个时自动释放上一个占用的显存，8GB 显存下不会两个模型同时占满。切换动作在网页顶部下拉框完成，不用重启服务。
3. **检索链路五项升级**
   针对原链路三个实际问题做的改造：条级与款级切片并存导致同一条被重复召回（同条去重）、RRF 固定公式无法调权重（改加权融合，权重写进配置）、小模型上下文窗口被冗余片段挤占（候选池 20 条用 bge-reranker-base 交叉编码器精排到 5 条），另加口语问题查询改写与检索/改写结果缓存。
4. **线上引用守卫**
   把上一个项目里只用于离线评估的“引用-检索一致性”搬到线上：回答生成后抽取其中的「第 X 条」，与本次检索命中的条号比对，未获支持的引用在页面上标红提示，让幻觉在用户眼前现形而不是埋在评估报告里。
5. **浏览器端体验闭环**
   单文件网页：流式打字机、引用法条折叠卡片（含向量排名/BM25 排名/精排分数）、后端状态灯、多轮上下文开关、查询改写开关、召回条数调节、检索与生成耗时统计。

**微调模型的关键指标**（沿用上一项目 458 条训练子集 / 3 epoch，单卡 RTX 2060 SUPER 8GB）

| 指标 | 基座 Qwen3-0.6B | 微调后 | 变化 |
|------|------|--------|------|
| BLEU | 10.59 | 66.60 | +56.0 |
| ROUGE-L | 0.166 | 0.628 | +0.462 |
| 条件困惑度 PPL | 5.654 | 1.060 | ↓ 81.3% |
| 输出结构合规率 | 0.142 | 1.000 | +0.858 |
| 关键法条命中率 | 0.008 | 0.395 | +0.387 |
| 指令严格遵循率 | 0.05 | 0.55 | +0.50 |

**技术栈**：FastAPI · Uvicorn · SSE · Ollama(qwen3) · PyTorch · Transformers · PEFT(LoRA) · FAISS · Sentence-Transformers(BGE-zh) · bge-reranker-base · BM25 · 加权融合/RRF · DeepSeek API

---

## 一、启动服务

### 第 1 步：准备本地模型（首次克隆必做）

模型权重合计约 1.5GB，超过 GitHub 单文件上限，不随仓库分发。克隆后按 `models/README.md` 从 ModelScope 下载到对应目录即可（国内源约十几分钟）；本机已放好模型可跳过这步。

| 用途 | 位置 | 谁在用 |
|------|------|------|
| 基座模型 | `models/Qwen3-0.6B` | local_lora 后端（可选） |
| 本项目微调权重 | `output/project3_legal_service` | local_lora 后端（已随仓库提供） |
| 检索嵌入 | `models/bge-base-zh-v1.5` | 所有后端共用的检索链路 |
| 精排模型 | `models/bge-reranker-base` | 所有后端共用的检索链路 |

### 第 2 步：装依赖并启动

```bash
pip install -r requirements.txt
python main.py serve
```

看到 `服务已就绪: http://127.0.0.1:8000` 就启动好了，浏览器会自动打开。没自动打开就手动访问 http://127.0.0.1:8000 。

首次启动要加载嵌入模型和索引，约 10~20 秒；第一次提问时才把生成模型读进显存，所以首个问题会慢十几秒，之后就快了。

其他启动方式：

```bash
python main.py serve --port 8080             # 换端口
python main.py serve --no_browser            # 不自动开浏览器
python main.py serve --reload                # 改代码自动重启
```

配置里的默认后端是 `local_lora`（本地微调模型，还需额外准备 `models/Qwen3-0.6B` 和 `peft`）。想最快跑通，把 `.env.example` 复制为 `.env` 填上 Key 后用 `python main.py serve --backend deepseek` 启动即可；页面顶部下拉框能随时在三个后端间切换，不用重启服务。

## 二、Ollama 从零到用起来

**为什么需要它**：0.6B 的微调模型结构规范但知识面窄，遇到训练分布外的问题会编造法条（页面上的引用守卫会标红提示）。换一个更大的模型来生成，回答质量会明显好一截。

Ollama 是另一套推理引擎，跑的是 GGUF 格式的模型，**不能直接用项目里 `models/Qwen3-0.6B` 那套权重**，所以要单独准备一个。整个过程不需要动 Python 环境。

### 第 1 步：确认 Ollama 已安装

```bash
ollama --version
```

如果提示「不是内部或外部命令」，这是最常见的情况——刚装完时已打开的终端 PATH 没刷新。**重开一个终端**就好；不想重开就用完整路径：

还没装的话，打开 https://ollama.com/download 下载 `OllamaSetup.exe` 双击安装


装完它会自动在后台运行，任务栏右下角出现羊驼图标。确认服务在监听：

```bash
curl http://127.0.0.1:11434/api/tags
```

返回 `{"models":[]}` 就说明服务正常，只是还没模型。

### 第 2 步：把模型存到其他盘

Ollama 默认把模型放在 `C:\Users\你的用户名\.ollama\models`。 改到别处：

```bash
setx OLLAMA_MODELS "E:\ollama_models"
```

改完**必须重启 Ollama**（退出任务栏图标再重新打开）才生效，而且之前已经拉好的模型不会自动搬过去。

### 第 3 步：拉模型

#### 方式 A：直接拉（先试这个）

```bash
ollama pull qwen3:1.7b
```

如果几分钟就拉完了，直接跳到第 4 步。卡在几十 KB/s 就看下面两种方式。

#### 方式 B：给 Ollama 服务配代理

Ollama 是 C/S 架构，真正下载文件的是**后台那个服务进程**，不是你敲命令行的窗口，所以光在当前终端设代理没用。要让服务进程本身带上代理：

1. 退出任务栏的 Ollama（右下角羊驼图标 → Quit）
2. 新开一个终端，设好代理再手动起服务：

```bash
set HTTP_PROXY=http://127.0.0.1:33210
set HTTPS_PROXY=http://127.0.0.1:33210
ollama serve
```

3. 再开一个终端执行 `ollama pull qwen3:1.7b`，这个窗口保持开着直到拉完。

#### 方式 C：手动导入 GGUF（国内最稳）

绕过 Ollama 的服务器，从 ModelScope 下 GGUF（实测 1.5MB/s，20 分钟下完 1.8GB），再交给 Ollama 导入。

1. 下载 GGUF：

```bash
mkdir E:\ollama_models
curl -L -o E:\ollama_models\qwen3-1.7b-q8_0.gguf ^
  https://www.modelscope.cn/models/Qwen/Qwen3-1.7B-GGUF/resolve/master/Qwen3-1.7B-Q8_0.gguf
```

2. 在 `E:\ollama_models\Modelfile` 里写一行，指到刚下的文件：

```
FROM E:\ollama_models\qwen3-1.7b-q8_0.gguf
```

3. 导入并起个名字（**名字必须和 `configs/config.yaml` 里 `backends.ollama.model` 一致**）：

```bash
ollama create qwen3:1.7b -f E:\ollama_models\Modelfile
```

不写 TEMPLATE 时 Ollama 会套用默认对话模板，一般能正常对话。

### 第 4 步：验证模型能用

```bash
ollama list
ollama run qwen3:1.7b "用一句话说明什么是效力待定的民事法律行为"
```

能正常回答就说明模型装好了。

### 第 5 步：接到项目里

页面顶部下拉框选「本地 ollama」即可，**服务不用重启**。想把 ollama 设成默认后端，改 `configs/config.yaml`：

```yaml
serving:
  backend: "ollama"
```

确认项目认到了这个模型：

```bash
curl http://127.0.0.1:8000/api/backends
```

`ollama` 那一项 `"available": true` 就成了；不可用时会直接告诉你原因（连不上服务 / 没这个模型 / 该执行什么命令）。

### 第 6 步：换模型

改 `configs/config.yaml` 里的 `backends.ollama.model` 即可，下一次请求生效。但已经在显存里的旧模型要等 `keep_alive`（默认 10 分钟）到期才释放，想立刻换就把 `keep_alive` 改成 `0`。

---

## 三、上线部署：常驻运行与局域网访问

### 只给自己用

保持 `python main.py serve` 那个窗口开着就行，关掉窗口服务就停了。

### 让同一局域网的其他设备访问

服务默认只监听 `127.0.0.1`（本机），要让别的机器也能访问，改成监听所有网卡：

```bash
python main.py serve --host 0.0.0.0 --port 8000
```

其他人用浏览器打开 `http://你的内网IP:8000`（你这台机器是 `http://192.168.1.2:8000`，实际 IP 用 `ipconfig` 查）。

如果对方连不上，多半是 Windows 防火墙拦了，管理员权限执行一次放行规则：

```bash
netsh advfirewall firewall add rule name="法律问答服务" dir=in action=allow protocol=TCP localport=8000
```


### 部署时要留意的几点

- **并发是排队的，不是并行的**：只有一块 GPU，同时来了多个问题会按先后顺序一个一个生成。人少（几个人的小范围试用）没问题，人多的话要给前面加任务队列。
- **显存只有一个后端能占**：页面切换后端时，服务会自动把上一个后端的模型从显存释放，不会两个模型打架。
- **多轮历史存在内存里**：服务重启后所有会话历史清空，这是设计如此，不落盘。
- **Ollama 模型常驻显存**：`backends.ollama.keep_alive` 默认 10 分钟，设成 `0` 则每次请求后立刻释放显存（省显存但下次要重新加载，慢几秒）。
- **只在内网用**：这套服务没有任何登录鉴权，生产环境下需要单独走鉴权系统登录系统。

---

## 四、服务接口

| 方法 | 路径 | 用途 |
|------|------|------|
| GET | `/` | 前端页面 |
| GET | `/api/health` | 索引状态、当前后端是否可用、检索配置摘要 |
| GET | `/api/backends` | 三个后端的可用性与具体原因（缺模型 / 缺 Key / 连不上） |
| POST | `/api/ask` | 问答，一次性返回完整结果 |
| POST | `/api/ask/stream` | 问答，SSE 流式，事件依次为 `meta` → `token`* → `done`（出错发 `error`） |
| POST | `/api/search` | 只检索不生成，返回向量 / BM25 / 融合去重精排三路对比 |
| POST | `/api/session/reset` | 清空某个会话的多轮历史 |

命令行调用示例：

```bash
curl -X POST http://127.0.0.1:8000/api/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\": \"违约金约定为合同金额的50%，可以要求减少吗？\"}"

curl -X POST http://127.0.0.1:8000/api/search ^
  -H "Content-Type: application/json" ^
  -d "{\"question\": \"租的房子被房东卖了，我还能继续住吗？\", \"top_k\": 5}"
```

`/api/ask` 返回结构：

```json
{
  "question": "…",
  "rewritten_query": "违约金 过分高于损失 适当减少 请求 人民法院 仲裁机构",
  "answer": "【法律定性】…",
  "sources": ["中华人民共和国民法典 · 第五百八十五条 · 第二款"],
  "contexts": [{"reference": "…", "content": "…", "score": 3.21, "retrieval_detail": {"vector_rank": 2, "bm25_rank": 1, "rerank_score": 3.21}}],
  "citations": {"supported": [585], "unsupported": []},
  "backend": "ollama",
  "multi_turn": true,
  "session_id": "…",
  "timings": {"vector_ms": 12.3, "bm25_ms": 8.1, "retrieve_ms": 45.2, "generate_ms": 3210.7, "total_ms": 3255.9}
}
```

---

## 五、三套生成后端怎么选

| 后端 | 依赖 | 回答质量 | 多轮 | 说明 |
|------|------|------|------|------|
| `ollama`（默认） | 本地 Ollama 服务 + 已拉取模型 | 最好（1.5B/4B 量级） | 支持 | 完全离线，数据不出本机 |
| `local_lora` | 本项目微调好的 LoRA 权重 | 结构规范但知识面窄 | 不支持 | 直接用上一项目的微调成果，不需要 Ollama |
| `deepseek` | `.env` 里的 `DEEPSEEK_API_KEY` | 最高 | 支持 | 需要联网，用于对比“本地小模型 vs 云端大模型”的差距 |

关于 `local_lora` 为什么不支持多轮：这个模型的训练输入格式是「系统提示词 + 指令 + 问题」，法条知识已经训进权重里。给它拼历史对话或检索上下文都会造成分布偏移，输出质量反而下降，所以该后端只喂问题本身，检索到的法条只用于前端展示和引用守卫。

---

## 六、相对上一项目，检索链路改了什么

| 升级项 | 解决的实际问题 | 配置项（`configs/config.yaml` 的 `rag` 段） |
|------|------|------|
| 加权融合 | RRF 是固定公式，向量和关键词的权重调不了 | `fusion: weighted`、`vector_weight: 0.6`、`bm25_weight: 0.4` |
| 同条去重 | 索引里条级与款级切片并存，同一条常被召回两三次，白占上下文 | `dedup_same_article: true` |
| 短款升整条 | 「第一百七十九条第（九）项：支付违约金」这类四个字的款级切片语义分不低，却提供不了任何依据，白占一个名额 | `min_paragraph_chars: 20` |
| 交叉编码器精排 | 融合排序只是粗排，前 5 条里常混进无关条文 | `rerank.enabled`、`rerank.model` |
| 查询改写 | “我儿子偷偷买电脑算数吗”这种口语问法检索不到法条 | `query_rewrite.enabled` |
| 结果缓存 | 同一问题重复问，嵌入和重排白算一遍 | `cache.enabled`、`cache.max_size` |

想知道每一段到底起了什么作用，用 `/api/search` 把四种结果一次拉出来横着比：

```bash
curl -X POST http://127.0.0.1:8000/api/search -H "Content-Type: application/json" -d "{\"question\":\"我儿子15岁偷偷买了个电脑，能退吗\"}"
```

| 字段 | 含义 | 用来看什么 |
|------|------|------|
| `vector_only` | 只用向量检索 | 语义相近但不精确，口语问法下容易跑偏 |
| `bm25_only` | 只用关键词检索 | 术语命中很准，说法一变就失效 |
| `hybrid_fused` | 两路加权融合后 | 融合权重调得对不对 |
| `hybrid_dedup_rerank` | 再经过去重与精排 | 精排把哪几条顶上来了（附精排分与各路排名） |
| `without_rewrite` | 不做查询改写的最终结果 | 查询改写带来的收益 |

实测这个例子：不改写时前五条全是无关条文（第六百一十四条等买卖风险负担条款）；改写成「限制民事行为能力人 民事法律行为 效力待定 法定代理人 追认」后，精排把第一百四十五条、第十九条顶到前两位——正是这个问题该引的法条。

`candidate_k` 是两路各自召回的候选池大小（默认 20），去重和精排都在这个池子上做，最后截到 `top_k`（默认 5）。调大 `candidate_k` 给精排更多选择，代价是精排多算几十对，CPU 上每对约 10ms。

---

## 七、本地推理做了哪些提速（RTX 2060 SUPER 8GB 实测）

微调模型这条链路最初单次问答要 70 多秒，定位到四个原因并逐个处理：

| 处理 | 效果 | 配置项 |
|------|------|------|
| bf16 换成 fp16 | 图灵架构（算力 7.5）没有 bf16 原生指令，用 bf16 是软件模拟，白慢几倍 | `backends.local_lora.dtype` |
| 推理前先把 LoRA 权重合并进基座 | 93ms/token → 50ms/token，512 token 从 52s 降到 26s | `merge_lora: true` |
| 重复惩罚 1.05 | 消除贪心解码的词组死循环，代价约 3% 速度 | `repetition_penalty` |
| 生成前先 warmup 再计时 | 模型加载的 20 秒不再被算进生成耗时，页面上的耗时数字才有意义 | 代码内处理 |

现在单次问答：检索约 4.5 秒（含 29 对候选的交叉编码精排）+ 生成约 26 秒（512 token，贪心解码）。这是 0.6B 微调模型的数字，ollama 后端用自己的推理引擎，1.5B 模型通常还要快一些。

## 八、命令行入口

```bash
python main.py serve                      启动服务（自动打开浏览器）
python main.py serve --backend local_lora 指定后端启动
python main.py all                        一条龙：切分 → 训练 → 评估
python main.py all --profile fast         小样本快速验证链路
python main.py split                      只切 held-out 评估集
python main.py gen --num 200              弱监督数据生成（调 DeepSeek）
python main.py train                      只训练
python main.py eval                       只评估
python main.py infer --question "…"       命令行推理
```

上一项目的训练与评估能力全部保留，`configs/config.yaml` 里 `serving` 与 `backends` 两段是本项目新增的，其余配置含义不变。

## 九、目录结构

```
project3_legal_service/
├── .env.example              环境变量模板（复制为 .env 后填 Key）
├── requirements.txt          依赖清单
├── configs/config.yaml        唯一配置文件（含新增的 serving / backends 段）
├── data/                      法条数据、训练集、测试集
├── index/                     FAISS 向量索引 + 切片元数据
├── models/                    Qwen3-0.6B / bge-base-zh-v1.5 / bge-reranker-base
├── output/
│   ├── project3_legal_service/  LoRA 权重（local_lora 后端加载它）
│   └── evaluation/              评估报告与对比图表
├── src/
│   ├── api.py                 FastAPI 服务、引用守卫、多轮会话
│   ├── generator.py           三后端生成封装与流式
│   ├── rag_service.py         检索服务：融合/去重/精排/改写/缓存
│   ├── rag_pipeline.py        离线 RAG 流水线
│   ├── embedding.py  vector_store.py  bm25_retriever.py  hybrid_retriever.py
│   ├── data_ingestion.py  data_generation.py
│   ├── train.py  evaluate.py  inference.py  prompt_template.py
│   └── __init__.py
├── web/index.html             前端页面
└── main.py                    统一入口
```

## 十、常见问题

**页面状态灯显示“ollama（不可用）”**
说明连不上 Ollama 或模型没拉。按提示执行 `ollama serve` 和 `ollama pull qwen3:1.7b`。也可以在页面顶部切到「本地微调 LoRA」先跑起来。

**`ollama pull` 只有几十 KB/s，或者报 file does not exist**
前者是国内直连官方源被限速，后者多半是模型标签写错了（比如 `qwen3:1.5b` 并不存在）。两种情况的绕行办法都是手动导入：

1. 从 ModelScope 下 GGUF（实测能到 1.5MB/s）：

```bash
mkdir E:\ollama_models
curl -L -o E:\ollama_models\qwen3-1.7b-q8_0.gguf ^
  https://www.modelscope.cn/models/Qwen/Qwen3-1.7B-GGUF/resolve/master/Qwen3-1.7B-Q8_0.gguf
```

2. 建一个 `E:\ollama_models\Modelfile`，内容只有一行指到刚下的文件：

```
FROM E:\ollama_models\qwen3-1.7b-q8_0.gguf
```

3. 导入并起个名字（名字要和 `configs/config.yaml` 里 `backends.ollama.model` 一致）：

```bash
ollama create qwen3:1.7b -f E:\ollama_models\Modelfile
ollama list
```

不写 TEMPLATE 时 ollama 会套用默认模板，回答通常也能用；想和官方完全一致，把 ollama 官方 qwen3 的 TEMPLATE 补进 Modelfile 即可。

**提示未找到 reranker 模型**
交叉编码器模型没下载。国内建议从 ModelScope 拉（实测比 HuggingFace 镜像快 3 倍以上），在 `models/` 下建目录后逐个取文件：

```bash
mkdir models\bge-reranker-base
set B=https://www.modelscope.cn/models/BAAI/bge-reranker-base/resolve/master
curl -L -o models\bge-reranker-base\config.json %B%/config.json
curl -L -o models\bge-reranker-base\configuration.json %B%/configuration.json
curl -L -o models\bge-reranker-base\tokenizer_config.json %B%/tokenizer_config.json
curl -L -o models\bge-reranker-base\special_tokens_map.json %B%/special_tokens_map.json
curl -L -o models\bge-reranker-base\tokenizer.json %B%/tokenizer.json
curl -L -o models\bge-reranker-base\sentencepiece.bpe.model %B%/sentencepiece.bpe.model
curl -L -o models\bge-reranker-base\model.safetensors %B%/model.safetensors
```

只要 `config.json` + `model.safetensors` + 三个 tokenizer 文件到位即可，仓库里的 `onnx/` 目录用不上，别下。

不想用重排的话，把 `configs/config.yaml` 里 `rag.rerank.enabled` 改成 `false`，服务会直接沿用融合排序，不影响其他功能。

**显存不够**
三个后端里同时只会有一个占用显存。Ollama 模型常驻显存的时长由 `backends.ollama.keep_alive` 控制（默认 10 分钟），想让请求结束立刻释放就改成 `0`，代价是下次请求要重新加载模型。

**端口被占用**
改端口启动：`python main.py serve --port 8080`，或改配置里的 `serving.port`。

**换 Ollama 模型后页面没变化**
模型名写在 `configs/config.yaml` 的 `backends.ollama.model`，改完下一次请求即生效；但已经常驻显存的旧模型要等 `keep_alive` 到期才会释放。
