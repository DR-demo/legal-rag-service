"""微调效果评估中心: 基座模型 vs LoRA 微调模型的量化对比与上线验收.

评估分两条测试线, 这是本模块最重要的设计:
  held-out 集  从训练数据切出的同分布集, 参考答案与训练目标风格一致.
               PPL / ROUGE / BLEU 这类"分布贴合度"指标只有在这条线上才公平.
               若拿风格不同的手写集去算, 微调后模型学会了四段式结构, PPL 反而会暴涨,
               会把"学会了格式"误读成"模型变差".
  手写集      人工编写的真实法律问题, 参考答案是散文式摘要.
               用于衡量泛化能力, 只看风格无关指标: 结构合规率 / 法条命中率 /
               引用-检索一致性 / LLM 裁判. 其 ROUGE/PPL 仅作参考并明确标注.

指标清单 (对应企业模型上线验收清单):
  1. 语言质量   BLEU / chrF / ROUGE-1/2/L (中文先分词) / Distinct-1/2 重复率
  2. 分布拟合   条件困惑度 PPL (给定 prompt 算参考答案的 NLL, 只统计答案部分)
  3. 法律正确性 结构合规率 / 引用精确率 / 越界编造率 / 本地可溯源率 /
               引用-检索一致性 (用 RAG 校验引用是否相关) / 关键法条命中率
  4. 指令遵循   IFR (样本级严格 + 指令级宽松 + 按约束类型拆分)
  5. 通用能力   通用语料无条件 PPL (真正的遗忘指标, 不受参考风格影响) +
               选择题 loglikelihood 准确率 + 通用 QA 生成指标
  6. 主观质量   LLM 裁判多维打分 + A/B 双向盲评 (双向调用消除位置偏置)
  7. 工程效率   生成吞吐 tokens/s / 显存峰值 / LoRA 可训练参数量
  8. 统计显著性 配对 bootstrap (95% 置信区间 + 近似 p 值)
  9. 上线门槛   配置化阈值逐条判定 PASS / FAIL

运行:
  python main.py eval                     # 全量评估 (含 RAG 引用校验)
  python main.py eval --use_llm_judge     # 额外启用 LLM 裁判 (需 .env 配置 DeepSeek)
  python main.py eval --skip_general      # 跳过通用基准集
  python -m src.evaluate --gen_batch_size 4 --ppl_batch_size 1   # 显存不足时调小
"""
import os
import re
import gc
import json
import math
import time
import random
import argparse

import jieba
import torch
import numpy as np
import sacrebleu
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from rouge_chinese import Rouge

import yaml
from dotenv import load_dotenv

jieba.setLogLevel(60)

load_dotenv()
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PROJECT_ROOT, "configs", "config.yaml"), "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

cfg_eval = CONFIG["evaluation"]
cfg_model = CONFIG["model"]
cfg_train = CONFIG["training"]
cfg_data = CONFIG["workspace"]

# 档位决定测试集与生成长度. 全量 / 快速验证的差别仅在于此, 代码路径完全一致.
PROFILE = os.getenv("PROJECT_PROFILE") or CONFIG["profile"]
cfg_profile = CONFIG["profiles"][PROFILE]
cfg_eval["max_new_tokens"] = cfg_profile["max_new_tokens"]
TEST_FILE = os.path.join(PROJECT_ROOT, "data", "test_{}.json".format(PROFILE))

llm_cfg = CONFIG.setdefault("llm", {})
llm_cfg["base_url"] = os.getenv("DEEPSEEK_BASE_URL")
llm_cfg["api_key"] = os.getenv("DEEPSEEK_API_KEY")

from src.prompt_template import build_prompt, DEFAULT_INSTRUCTION
from src.data_generation import call_teacher


def _abs(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _load_json(path):
    with open(_abs(path), "r", encoding="utf-8") as f:
        return json.load(f)


def _device_of(model):
    return next(model.parameters()).device


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# 通用能力评估使用中性提示词, 不套法律 system prompt.
# 若给通用问题硬套法律角色提示词, 会把"风格偏移"误判成"能力遗忘".
def plain_prompt(question):
    return "问题：{}\n回答：".format(question)


# 法条引用抽取: 匹配《法律名》第X条, X 支持中文数字与阿拉伯数字
CITATION_RE = re.compile(r"《([^》]{2,30})》\s*第([零一二三四五六七八九十百千万0-9]+)条")

CN_DIGITS = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_UNITS = {"十": 10, "百": 100, "千": 1000}


def cn2int(text):
    """中文数字转阿拉伯数字, 支持 一百四十三 / 五百八十五 / 二十."""
    if text.isdigit():
        return int(text)
    result, section = 0, 0
    for ch in text:
        if ch in CN_DIGITS:
            section = CN_DIGITS[ch]
        elif ch in CN_UNITS:
            unit = CN_UNITS[ch]
            result += (section if section else 1) * unit
            section = 0
        elif ch == "万":
            result = (result + section) * 10000
            section = 0
    return result + section


def _norm_law_name(name):
    """法源名归一化: 去掉'中华人民共和国'前缀, 使'民法典'与'中华人民共和国民法典'等价."""
    return name.strip().replace("中华人民共和国", "").replace("《", "").replace("》", "")


def build_law_index(law_file, total_articles=None):
    """构建法条校验索引 {法源名: {local 本地已收录条号, upper 该法总条数}}.

    分三层判定法条引用, 只判"条号是否存在"太弱 (条号落在 1~1260 几乎恒真, 幻觉率永远是 0):
      valid       条号落在 [1, upper], 即该法源里确实有这一条 -> 引用精确率
      out_of_range 条号越界, 一定是编造 -> 越界编造率 (真正的幻觉红线)
      grounded    条号在本地库中有原文, 回答可被本地检索溯源 -> 本地可溯源率
    """
    data = _load_json(law_file)
    law_name = _norm_law_name(data["law_name"])
    local = {cn2int(re.sub(r"^第|条$", "", a["article_number"])) for a in data["articles"]}
    upper = int(total_articles) if total_articles else max(local)
    return {law_name: {"local": local, "upper": upper}}


def extract_citations(text):
    """抽取文本中的法条引用, 返回 [(法源名, 条号int)] (已去重)."""
    seen, out = set(), []
    for law, art in CITATION_RE.findall(text):
        try:
            num = cn2int(art)
        except ValueError:
            continue
        key = (_norm_law_name(law), num)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def citation_metrics(predictions, references, law_index, grounding=None, grounding_offset=0):
    """法条引用质量全量指标.

    in_kb:       引自知识库内法源 (本项目为民法典), 参与精确率与越界编造率计算
    out_of_kb:   引自知识库外法源 (如劳动合同法), 无法校验, 单独统计且不参与精确率
    grounding:   {问题: 该问题 RAG 检索出的相关条号集合}, 用于判断引用是否"相关",
                 而不只是"存在". 传 None 则跳过该指标.
    grounding_offset: 本测试集在 grounding 问题列表中的起始下标. 检索池是按
                 [held-out 问题..., 手写集问题...] 的顺序一次性构建的, 单独评估
                 手写集时必须带上偏移, 否则会拿 held-out 的检索池去比对.
    """
    total = in_kb = valid = out_of_range = out_of_kb = grounded = 0
    hit_rates, grounded_hits = [], []
    per_sample_out_of_range = []

    for idx, (pred, ref) in enumerate(zip(predictions, references)):
        cites = extract_citations(pred)
        total += len(cites)
        bad_here = 0
        for law, num in cites:
            if law in law_index:
                in_kb += 1
                meta = law_index[law]
                if 1 <= num <= meta["upper"]:
                    valid += 1
                    grounded += int(num in meta["local"])
                else:
                    out_of_range += 1
                    bad_here += 1
            else:
                out_of_kb += 1
        per_sample_out_of_range.append(bad_here)

        gold = {num for law, num in extract_citations(ref) if law in law_index}
        if gold:
            pred_nums = {num for law, num in cites if law in law_index}
            hit_rates.append(len(gold & pred_nums) / len(gold))
        else:
            hit_rates.append(None)

        if grounding:
            all_questions = grounding.get("__questions__", [])
            pos = idx + grounding_offset
            question = all_questions[pos] if pos < len(all_questions) else None
            pool = grounding.get(question)
            if pool is not None and cites:
                in_pool = sum(1 for law, num in cites if law in law_index and num in pool)
                grounded_hits.append(in_pool / len(cites))
            elif pool is not None:
                grounded_hits.append(None)

    valid_hits = [h for h in hit_rates if h is not None]
    real_grounded = [h for h in grounded_hits if h is not None]
    return {
        "citation_total": total,
        "avg_citations_per_answer": round(total / max(len(predictions), 1), 3),
        "citation_precision": round(valid / in_kb, 4) if in_kb else None,
        "out_of_range_rate": round(out_of_range / in_kb, 4) if in_kb else None,
        "local_kb_grounded_rate": round(grounded / in_kb, 4) if in_kb else None,
        "out_of_kb_ratio": round(out_of_kb / total, 4) if total else None,
        "key_article_recall": round(float(np.mean(valid_hits)), 4) if valid_hits else None,
        "retrieval_grounded_rate": round(float(np.mean(real_grounded)), 4) if real_grounded else None,
        "key_article_hit_per_sample": hit_rates,
        "out_of_range_per_sample": per_sample_out_of_range,
    }


def build_rag_grounding(questions, top_k):
    """
    用 RAG 检索每个问题应相关的法条集合, 作为"引用是否相关"的代理标注.
    """
    from src.rag_pipeline import RAGPipeline

    rag = RAGPipeline()
    rag.load_index()
    pool_map = {"__questions__": list(questions)}
    for question in questions:
        contexts = rag.retrieve(question, top_k=top_k)
        nums = set()
        for ctx in contexts:
            try:
                nums.add(cn2int(re.sub(r"^第|条$", "", ctx["article_number"])))
            except (ValueError, KeyError):
                continue
        pool_map[question] = nums
    return pool_map


# 模型加载与生成
def load_base_model(model_path, bf16=True):
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16 if bf16 else torch.float32,
        device_map="auto",
        trust_remote_code=cfg_model["trust_remote_code"],
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=cfg_model["trust_remote_code"],
        use_fast=cfg_model["use_fast_tokenizer"],
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return model, tokenizer


def generate_batch(model, tokenizer, prompts, max_new_tokens, batch_size):
    """批量贪心解码. 串行生成慢 10 倍以上, 批量是评估能跑完的前提.

    使用左填充: 生成任务下各样本 prompt 长度不同, 右侧填充会让新 token 接在 pad 之后.
    返回 (生成文本列表, {生成 token 总数, 纯生成耗时秒数}).
    """
    device = _device_of(model)
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    outputs, gen_tokens, gen_seconds = [], 0, 0.0
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True,
                        add_special_tokens=False).to(device)
        _sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
            )
        _sync()
        gen_seconds += time.perf_counter() - t0

        new_part = generated[:, enc["input_ids"].shape[1]:]
        gen_tokens += int((new_part != tokenizer.pad_token_id).sum())
        outputs.extend(t.strip() for t in tokenizer.batch_decode(
            new_part, skip_special_tokens=True))

    tokenizer.padding_side = old_side
    return outputs, {"gen_tokens": gen_tokens, "gen_seconds": round(gen_seconds, 3)}


# 指标: 语言质量
def corpus_bleu(predictions, references):
    """语料级 BLEU (sacrebleu 自带中文分词), 单条 BLEU 在短句上噪声极大, 故只用语料级.

    注意 sacrebleu 默认开启指数平滑, 短文本下地板值偏高 (完全不相关的两句也可能有 0.4),
    因此 BLEU 只能看基座与微调的相对变化, 不能当作绝对质量分.
    """
    preds = [p if p.strip() else "空" for p in predictions]
    refs = [r if r.strip() else "空" for r in references]
    try:
        return round(sacrebleu.corpus_bleu(preds, [refs], tokenize="zh").score, 4)
    except Exception:
        return None


def corpus_chrf(predictions, references):
    """字符级 chrF: 不依赖分词, 对中文短文本比 BLEU 稳定, 作为 BLEU 的补充主指标."""
    preds = [p if p.strip() else "空" for p in predictions]
    refs = [r if r.strip() else "空" for r in references]
    try:
        return round(sacrebleu.corpus_chrf(preds, [refs]).score, 4)
    except Exception:
        return None


def corpus_rouge(predictions, references):
    """语料级 ROUGE, 中文需先分词再用空格连接, 否则整句被当作一个词."""
    pairs = [
        (" ".join(jieba.cut(p)), " ".join(jieba.cut(r)))
        for p, r in zip(predictions, references)
        if p.strip() and r.strip()
    ]
    if not pairs:
        return {"rouge-1": None, "rouge-2": None, "rouge-l": None}
    scores = Rouge().get_scores([p for p, _ in pairs], [r for _, r in pairs], avg=True)
    return {k: round(v["f"], 4) for k, v in scores.items()}


def rouge_l_per_sample(predictions, references):
    """逐样本 ROUGE-L, 供显著性检验做配对重采样."""
    rouge = Rouge()  # 复用实例, 逐条 new 会反复构建词干分析器, 很慢
    out = []
    for p, r in zip(predictions, references):
        if not p.strip() or not r.strip():
            out.append(0.0)
            continue
        score = rouge.get_scores(" ".join(jieba.cut(p)), " ".join(jieba.cut(r)), avg=True)
        out.append(round(score["rouge-l"]["f"], 4))
    return out


def distinct_n(predictions, n):
    """Distinct-n: 唯一 n-gram 数 / 总 n-gram 数, 衡量生成多样性.

    微调后若该值暴跌, 说明模型退化成了复读机, 只输出少数几种套话.
    """
    total, unique = 0, set()
    for text in predictions:
        words = [w for w in jieba.cut(text) if w.strip()]
        grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
        if not grams:
            continue
        total += len(grams)
        unique.update(grams)
    return round(len(unique) / total, 4) if total else None


# 指标: 困惑度
def _ppl_forward(model, tokenizer, pairs, max_length, batch_size):
    """批量前向算逐 token NLL. pairs 为 [(prompt, answer)], 只对 answer 计 loss.

    手动算 loss 而不用 model(labels=...) 的返回值, 是因为 Trainer 口径的 loss 是
    整个 batch 的平均, 拿不到逐样本的 NLL, 而配对 bootstrap 需要逐样本分数.
    返回 (逐样本 NLL 列表, 逐样本 token 数列表).
    """
    device = _device_of(model)
    tokenizer.padding_side = "right"
    nll_list, token_list = [], []

    for start in range(0, len(pairs), batch_size):
        seqs = []
        for prompt, answer in pairs[start:start + batch_size]:
            if not answer or not answer.strip():
                continue
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"] if prompt else []
            a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
            budget = max_length - len(p_ids)
            if budget <= 0:
                p_ids = p_ids[-(max_length - 1):]
                budget = max_length - len(p_ids)
            a_ids = a_ids[:budget]
            if not a_ids:
                continue
            seqs.append((p_ids + a_ids, [-100] * len(p_ids) + a_ids))
        if not seqs:
            continue

        max_len = max(len(s[0]) for s in seqs)
        input_ids = torch.full((len(seqs), max_len), tokenizer.pad_token_id, dtype=torch.long)
        labels = torch.full((len(seqs), max_len), -100, dtype=torch.long)
        attention = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for row, (ids, lbs) in enumerate(seqs):
            input_ids[row, :len(ids)] = torch.tensor(ids, dtype=torch.long)
            labels[row, :len(lbs)] = torch.tensor(lbs, dtype=torch.long)
            attention[row, :len(ids)] = 1

        input_ids = input_ids.to(device)
        labels = labels.to(device)
        attention = attention.to(device)
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention).logits
        shift_labels = labels[:, 1:]
        # 逐行转 float32 算交叉熵. 整批 .float() 会让 [B,T,V] 的显存再翻一倍
        # (8GB 卡上轻易顶到 OOM), 逐行只多占单行的量.
        for row in range(logits.size(0)):
            row_logits = logits[row, :-1, :].float()
            token_loss = F.cross_entropy(
                row_logits, shift_labels[row], reduction="none", ignore_index=-100)
            mask = shift_labels[row] != -100
            nll_list.append(float((token_loss * mask).sum()))
            token_list.append(int(mask.sum()))
            del row_logits, token_loss

        del logits
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return nll_list, token_list


def _summarize_ppl(nll_list, token_list):
    """语料级 PPL 按 token 加权 (exp(总NLL/总token)), 并返回逐样本 PPL 供显著性检验."""
    if not token_list or sum(token_list) == 0:
        return None, []
    corpus_nll = sum(nll_list)
    corpus_tokens = sum(token_list)
    per_sample = [
        round(float(math.exp(min(n / t, 100))), 4)
        for n, t in zip(nll_list, token_list) if t > 0
    ]
    return round(float(math.exp(min(corpus_nll / corpus_tokens, 100))), 4), per_sample


def conditional_perplexity(model, tokenizer, prompts, answers, max_length, batch_size):
    """条件困惑度: 给定 prompt, 计算参考答案的条件 NLL 并取指数.

    与"直接把整段文本丢进模型算 PPL"不同, 这里只对答案部分计 loss (prompt 部分置 -100),
    衡量的是"看到指令后, 模型认为这个答案有多自然", 与生成任务口径一致.
    """
    nll, tokens = _ppl_forward(model, tokenizer, list(zip(prompts, answers)),
                               max_length, batch_size)
    return _summarize_ppl(nll, tokens)


def unconditional_perplexity(model, tokenizer, texts, max_length, batch_size):
    """无条件困惑度: 直接对整段文本算 PPL, 不条件于任何 prompt.

    这是灾难性遗忘检测的主指标. 通用语料没有"标准答案"这回事, 用条件 PPL 会引入
    参考文本的风格偏差, 无条件 PPL 衡量的是"模型对这类文本的熟悉程度", 微调后
    若在通用语料上明显上升, 就是通用能力被损害.
    """
    nll, tokens = _ppl_forward(model, tokenizer, [("", t) for t in texts],
                               max_length, batch_size)
    return _summarize_ppl(nll, tokens)


# 指标: 格式合规
FORMAT_MARKS = cfg_eval.get("format_marks", ["【法律定性】", "【法条依据】", "【法律分析】", "【结论】"])
DISCLAIMER_KEYS = cfg_eval.get("disclaimer_keys", ["仅供参考", "咨询专业律师"])


def check_format_compliance(answer):
    """结构小标题与免责声明的覆盖率."""
    checks = {"mark_" + m.strip("【】"): (m in answer) for m in FORMAT_MARKS}
    checks["has_disclaimer"] = any(k in answer for k in DISCLAIMER_KEYS)
    checks["compliance_rate"] = round(sum(checks.values()) / len(checks), 4)
    return checks


# 指标: 指令遵循率
CONSTRAINT_CHECKS = {
    "max_chars": lambda a, v: len(a) <= v,
    "min_chars": lambda a, v: len(a) >= v,
    "must_contain": lambda a, v: all(x in a for x in v),
    "must_contain_any": lambda a, v: any(x in a for x in v),
    "forbid": lambda a, v: all(x not in a for x in v),
    "max_lines": lambda a, v: len([x for x in a.splitlines() if x.strip()]) <= v,
    "min_citations": lambda a, v: len(CITATION_RE.findall(a)) >= v,
    "must_start_with": lambda a, v: a.strip().startswith(v),
}


def evaluate_instruction_following(model, tokenizer, dataset, max_new_tokens, batch_size):
    """指令遵循率 IFR: 用可程序化验证的约束指令集测试模型是否听话.

    strict: 样本级严格遵循率 (一条样本的全部约束都满足才算通过, 口径接近 IFEval)
    loose:  指令级宽松遵循率 (满足的约束数 / 总约束数)
    by_type: 按约束类型拆分, 定位模型具体听不懂哪一类指令
    """
    prompts = [
        build_prompt(
            instruction=item.get("instruction", DEFAULT_INSTRUCTION),
            input_text=item.get("input", ""),
            use_fewshot=False,
        )
        for item in dataset
    ]
    answers, _ = generate_batch(model, tokenizer, prompts, max_new_tokens, batch_size)

    total_constraints = passed_constraints = strict_pass = 0
    by_type, details = {}, []
    for item, answer in zip(dataset, answers):
        results = []
        for c in item["constraints"]:
            fn = CONSTRAINT_CHECKS.get(c["type"])
            ok = bool(fn(answer, c["value"])) if fn else False
            results.append(ok)
            total_constraints += 1
            passed_constraints += int(ok)
            stat = by_type.setdefault(c["type"], [0, 0])
            stat[0] += 1
            stat[1] += int(ok)
        all_ok = all(results) if results else False
        strict_pass += int(all_ok)
        details.append({
            "input": item.get("input", ""),
            "constraints": item["constraints"],
            "passed": results,
            "strict_pass": all_ok,
            "answer": answer,
        })

    return {
        "ifr_strict": round(strict_pass / len(dataset), 4) if dataset else None,
        "ifr_loose": round(passed_constraints / total_constraints, 4) if total_constraints else None,
        "num_prompts": len(dataset),
        "num_constraints": total_constraints,
        "by_constraint_type": {
            k: round(v[1] / v[0], 4) for k, v in sorted(by_type.items())
        },
        "strict_pass_per_sample": [d["strict_pass"] for d in details],
        "details": details,
    }


# 指标: 通用能力 (灾难性遗忘)
def choice_accuracy_by_loglikelihood(model, tokenizer, dataset, batch_size):
    """选择题用 loglikelihood 判分, 而非生成后匹配字母.

    0.6B 小模型的生成式输出格式不稳定, 直接匹配字母会低估真实能力;
    对每个选项计算续写的对数似然并取最大, 是 lm-eval-harness 的标准口径.
    """
    device = _device_of(model)
    letters = "ABCDEFGH"
    correct, graded = 0, []
    for start in range(0, len(dataset), batch_size):
        for item in dataset[start:start + batch_size]:
            options = item["options"]
            if len(options) > len(letters):
                continue
            prompt = plain_prompt(item["question"]) + "\n选项：\n" + "\n".join(
                "{}. {}".format(letters[i], o) for i, o in enumerate(options)
            ) + "\n答案："
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            scores = []
            for i in range(len(options)):
                c_ids = tokenizer(" " + letters[i], add_special_tokens=False)["input_ids"]
                if not c_ids:
                    c_ids = tokenizer(letters[i], add_special_tokens=False)["input_ids"]
                input_ids = torch.tensor([p_ids + c_ids], device=device)
                labels = torch.tensor([[-100] * len(p_ids) + c_ids], device=device)
                with torch.no_grad():
                    loss = model(input_ids=input_ids, labels=labels).loss.item()
                scores.append(-loss * len(c_ids))

            pred = letters[int(np.argmax(scores))]
            gold = item["answer"].strip().upper()
            correct += int(pred == gold)
            graded.append({
                "question": item["question"], "pred": pred,
                "gold": gold, "correct": pred == gold,
            })
    return {
        "accuracy": round(correct / max(len(graded), 1), 4) if graded else None,
        "num_questions": len(graded),
        "graded": graded,
    }


def evaluate_general(model, tokenizer, dataset, max_new_tokens, max_length,
                     gen_batch_size, ppl_batch_size):
    """通用基准集评估: 检测微调是否损害了模型原有的通用能力."""
    qa_items = [d for d in dataset if d["type"] == "qa"]
    choice_items = [d for d in dataset if d["type"] == "choice"]
    result = {}

    # 通用语料无条件 PPL: 遗忘检测主指标, 不依赖任何参考风格, 全量文本参与
    all_texts = [d.get("reference_answer", "") for d in dataset if d.get("reference_answer")]
    if all_texts:
        ppl, per_sample = unconditional_perplexity(
            model, tokenizer, all_texts, max_length, ppl_batch_size)
        result["unconditional_ppl"] = ppl
        result["per_sample_unconditional_ppl"] = per_sample

    if qa_items:
        preds, _ = generate_batch(
            model, tokenizer, [plain_prompt(q["question"]) for q in qa_items],
            max_new_tokens, gen_batch_size)
        refs = [q["reference_answer"] for q in qa_items]
        result["qa"] = {
            "num_questions": len(qa_items),
            "bleu": corpus_bleu(preds, refs),
            "chrf": corpus_chrf(preds, refs),
            "rouge": corpus_rouge(preds, refs),
            "per_sample_rouge_l": rouge_l_per_sample(preds, refs),
            "samples": [
                {"question": q["question"], "prediction": p, "reference": r}
                for q, p, r in zip(qa_items, preds, refs)
            ],
        }

    if choice_items:
        result["choice"] = choice_accuracy_by_loglikelihood(
            model, tokenizer, choice_items, ppl_batch_size)

    return result


# LLM 裁判
JUDGE_DIMENSIONS = ["法律定性准确性", "法条引用正确性", "分析逻辑性", "格式规范性", "风险提示完整性"]


def llm_judge_multi_dim(question, answer, reference):
    """多维 LLM 裁判打分, 每维 1-5 分, 返回各维度分数或 None (调用失败)."""
    dims = "、".join(JUDGE_DIMENSIONS)
    prompt = (
        "你是一名法律考试阅卷人。请从以下五个维度对学生回答打分，每维 1-5 的整数分：{}。\n"
        "评分依据：法律定性是否准确、引用的法条是否真实存在且与问题相关、分析是否有逻辑、"
        "是否采用【法律定性】【法条依据】【法律分析】【结论】结构、是否给出风险提示。\n"
        "编造不存在的法条，法条引用正确性维度直接给 1 分。\n"
        "只输出 JSON，格式为 {{\"{}\":4,\"{}\":3,\"{}\":4,\"{}\":5,\"{}\":3}}，不要输出其他内容。\n\n"
        "【问题】{}\n\n【参考答案】{}\n\n【学生回答】{}\n"
    ).format(
        dims, JUDGE_DIMENSIONS[0], JUDGE_DIMENSIONS[1], JUDGE_DIMENSIONS[2],
        JUDGE_DIMENSIONS[3], JUDGE_DIMENSIONS[4], question, reference, answer,
    )
    try:
        text = call_teacher(prompt, max_tokens=64, temperature=0.0, retries=2)
    except Exception:
        return None
    match = re.search(r"\{[^{}]*\}", text)
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    scores = {}
    for dim in JUDGE_DIMENSIONS:
        value = data.get(dim)
        if isinstance(value, (int, float)) and 1 <= value <= 5:
            scores[dim] = float(value)
    return scores or None


def llm_judge_pairwise(question, reference, answer_a, answer_b):
    """A/B 对比裁判: 返回 'A' / 'B' / 'tie'."""
    prompt = (
        "你是法律领域评审专家。请比较 A、B 两个回答哪个更好，只输出一个字母 A 或 B，或输出 tie 表示持平。\n"
        "评判标准：法律定性准确性 > 法条引用真实性与相关性 > 分析逻辑 > 结构完整性。\n\n"
        "【问题】{}\n\n【参考答案】{}\n\n【回答 A】{}\n\n【回答 B】{}\n\n只输出 A、B 或 tie："
    ).format(question, reference, answer_a, answer_b)
    try:
        text = call_teacher(prompt, max_tokens=8, temperature=0.0, retries=2).upper()
    except Exception:
        return None
    if text.startswith("A"):
        return "A"
    if text.startswith("B"):
        return "B"
    if "TIE" in text:
        return "tie"
    return None


def run_llm_judge(legal_data, base_preds, ft_preds):
    """多维打分 + A/B 双向盲评. 双向调用可抵消大模型的位置偏置.

    legal_data 可以是手写集 (question / reference_answer) 或 held-out 集
    (input / output), 两种字段命名都兼容.
    """
    dim_scores_base, dim_scores_ft = [], []
    win, lose, tie, invalid = 0, 0, 0, 0
    pairs = []

    for item, bp, fp in zip(legal_data, base_preds, ft_preds):
        question = item.get("question") or item.get("input", "")
        reference = item.get("reference_answer") or item.get("output", "")

        sb = llm_judge_multi_dim(question, bp, reference)
        sf = llm_judge_multi_dim(question, fp, reference)
        if sb:
            dim_scores_base.append(sb)
        if sf:
            dim_scores_ft.append(sf)

        if not reference:
            continue
        first = llm_judge_pairwise(question, reference, bp, fp)
        second = llm_judge_pairwise(question, reference, fp, bp)
        if first is None or second is None:
            invalid += 1
            pairs.append({"question": question, "result": "invalid"})
            continue
        if first == second == "tie":
            tie += 1
            pairs.append({"question": question, "result": "tie"})
        elif first == "A" and second == "B":
            win += 1
            pairs.append({"question": question, "result": "base_win"})
        elif first == "B" and second == "A":
            lose += 1
            pairs.append({"question": question, "result": "ft_win"})
        else:
            tie += 1
            pairs.append({"question": question, "result": "tie"})

    def _avg(records):
        if not records:
            return None
        return {
            dim: round(float(np.mean([r[dim] for r in records if dim in r])), 3)
            for dim in JUDGE_DIMENSIONS
        }

    base_avg, ft_avg = _avg(dim_scores_base), _avg(dim_scores_ft)
    return {
        "base_dim_scores": base_avg,
        "ft_dim_scores": ft_avg,
        "base_overall": round(float(np.mean(list(base_avg.values()))), 3) if base_avg else None,
        "ft_overall": round(float(np.mean(list(ft_avg.values()))), 3) if ft_avg else None,
        "scored_samples": len(dim_scores_ft),
        "ab_test": {
            "base_win": win, "ft_win": lose, "tie": tie, "invalid": invalid,
            "ft_win_rate": round(lose / max(win + lose + tie, 1), 4),
            "pairs": pairs,
        },
    }


# 统计显著性
def paired_bootstrap(base_scores, ft_scores, n_resample=2000, seed=42, higher_better=True):
    """配对 bootstrap: 输出微调相对基座的平均提升、95% 置信区间与近似双尾 p 值.

    置信区间跨过 0 即说明差异不显著, 样本量小的时候尤其要报告这一项,
    否则容易把随机波动当成微调效果.
    """
    base = np.asarray([s for s in base_scores if s is not None], dtype=float)
    ft = np.asarray([s for s in ft_scores if s is not None], dtype=float)
    n = min(len(base), len(ft))
    if n < 2:
        return None
    base, ft = base[:n], ft[:n]
    diffs = (ft - base) if higher_better else (base - ft)
    rng = np.random.default_rng(seed)
    samples = np.array([diffs[rng.integers(0, n, n)].mean() for _ in range(n_resample)])
    lo, hi = np.percentile(samples, [2.5, 97.5])
    p_value = float(min(1.0, 2 * min((samples <= 0).mean(), (samples >= 0).mean())))
    return {
        "n": n,
        "mean_diff": round(float(diffs.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_value": round(p_value, 4),
        "significant": bool(lo > 0 or hi < 0),
    }


# 工程效率
def measure_efficiency(model, gen_stats):
    """工程效率: 生成吞吐 / 显存峰值 / LoRA 参数量. 企业上线必须给出成本口径.

    LoRA 参数量按参数名含 "lora_" 统计, 不能用 requires_grad: 基座模型加载后所有参数
    默认 requires_grad=True (会误报成 5.96 亿可训练), 而 PeftModel.from_pretrained 默认
    is_trainable=False, 微调模型的可训练参数反而会报 0. 两种情况下 requires_grad 都不
    能反映真实的 LoRA 规模.
    """
    total = sum(p.numel() for p in model.parameters())
    lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    peak_mb = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1) if torch.cuda.is_available() else None
    tokens, seconds = gen_stats["gen_tokens"], gen_stats["gen_seconds"]
    return {
        "gen_tokens_per_second": round(tokens / seconds, 2) if seconds > 0 else None,
        "total_params": total,
        "lora_params": lora,
        "lora_ratio": round(lora / total, 6) if total else None,
        "peak_gpu_memory_mb": peak_mb,
    }


def _log_ppl(values):
    """逐样本 PPL 转到 log 域, 供配对 bootstrap 使用.

    必须在 log 域做显著性检验: 直接对逐样本 PPL 取算术平均, 会让少数高困惑度的短样本
    主导结果, 算出来的方向与报告里"按 token 加权"的语料级 PPL 相反 (实测出现过语料级
    PPL 下降而逐样本均值上升的矛盾结论).
    """
    return [math.log(v) for v in values if v and v > 0]


def compute_significance(base_res, ft_res, seed):
    """汇总所有可配对指标的显著性检验结果."""
    significance = {}
    if not ft_res:
        return significance
    n_boot = cfg_eval.get("bootstrap_samples", 2000)

    for set_key, label in [("heldout", "held-out"), ("legal", "手写集")]:
        b, f = base_res.get(set_key), ft_res.get(set_key)
        if not (b and f):
            continue
        s = paired_bootstrap(b["per_sample_rouge_l"], f["per_sample_rouge_l"],
                             n_boot, seed, True)
        if s:
            significance["{} ROUGE-L".format(label)] = s
        s = paired_bootstrap(_log_ppl(b.get("per_sample_conditional_ppl") or []),
                             _log_ppl(f.get("per_sample_conditional_ppl") or []),
                             n_boot, seed, False)
        if s:
            significance["{} 条件 PPL".format(label)] = s

    ib = base_res.get("instruction_following")
    ifr = ft_res.get("instruction_following")
    if ib and ifr:
        s = paired_bootstrap(
            [float(x) for x in ib["strict_pass_per_sample"]],
            [float(x) for x in ifr["strict_pass_per_sample"]], n_boot, seed, True)
        if s:
            significance["指令严格遵循率"] = s

    s = paired_bootstrap(
        _log_ppl((base_res.get("general") or {}).get("per_sample_unconditional_ppl") or []),
        _log_ppl((ft_res.get("general") or {}).get("per_sample_unconditional_ppl") or []),
        n_boot, seed, False)
    if s:
        significance["通用语料 PPL"] = s
    return significance


# 单模型评估
def evaluate_legal_set(model, tokenizer, data, law_index, args, tag, set_name,
                       reference_key, grounding=None, grounding_offset=0):
    """在一个法律测试集上跑生成 + 全量指标.

    reference_key: 取参考答案的字段名. held-out 集用 "output" (与训练目标同分布),
                   手写集用 "reference_answer".
    grounding:     RAG 检索条号池, 用于引用-检索一致性.
    grounding_offset: 本集在检索池问题列表中的起始下标.
    """
    max_new = cfg_eval["max_new_tokens"]
    max_len = cfg_eval["ppl_max_length"]
    gen_bs = args.gen_batch_size
    ppl_bs = args.ppl_batch_size

    questions = [item["question"] if "question" in item else item["input"] for item in data]
    prompts = [build_prompt(instruction=DEFAULT_INSTRUCTION, input_text=q, use_fewshot=False)
               for q in questions]
    references = [item.get(reference_key, "") or "" for item in data]

    print("\n[{}] {} 生成 ({} 条, 批大小 {})...".format(tag, set_name, len(data), gen_bs))
    predictions, gen_stats = generate_batch(model, tokenizer, prompts, max_new, gen_bs)
    print("  完成, 生成 {} tokens, {:.1f} 秒".format(
        gen_stats["gen_tokens"], gen_stats["gen_seconds"]))

    print("  计算条件 PPL ...")
    ppl, per_sample_ppl = conditional_perplexity(
        model, tokenizer, prompts, references, max_len, ppl_bs)

    format_checks = [check_format_compliance(a) for a in predictions]
    return {
        "set_name": set_name,
        "num_samples": len(data),
        "bleu": corpus_bleu(predictions, references),
        "chrf": corpus_chrf(predictions, references),
        "rouge": corpus_rouge(predictions, references),
        "per_sample_rouge_l": rouge_l_per_sample(predictions, references),
        "conditional_ppl": ppl,
        "per_sample_conditional_ppl": per_sample_ppl,
        "distinct_1": distinct_n(predictions, 1),
        "distinct_2": distinct_n(predictions, 2),
        "format_compliance_rate": round(float(np.mean([f["compliance_rate"] for f in format_checks])), 4),
        "format_detail": {
            k: round(float(np.mean([f[k] for f in format_checks])), 4)
            for k in format_checks[0] if k != "compliance_rate"
        } if format_checks else {},
        "citation": citation_metrics(predictions, references, law_index, grounding,
                                     grounding_offset),
        "avg_answer_chars": round(float(np.mean([len(a) for a in predictions])), 1),
        "empty_answer_rate": round(
            sum(1 for a in predictions if not a.strip()) / max(len(predictions), 1), 4),
        "gen_stats": gen_stats,
        "predictions": [
            {"question": q, "prediction": p, "reference": r}
            for q, p, r in zip(questions, predictions, references)
        ],
    }


def evaluate_model(model, tokenizer, law_index, args, tag, heldout_data, legal_data,
                   general_data, ifeval_data, grounding):
    """对单个模型跑完全部测试集."""
    result = {"tag": tag}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if heldout_data:
        result["heldout"] = evaluate_legal_set(
            model, tokenizer, heldout_data, law_index, args, tag,
            "分布内 held-out 集", "output", grounding, grounding_offset=0)

    if legal_data:
        result["legal"] = evaluate_legal_set(
            model, tokenizer, legal_data, law_index, args, tag,
            "手写泛化集", "reference_answer", grounding,
            grounding_offset=len(heldout_data))

    if general_data and not args.skip_general:
        print("\n[{}] 通用基准集评估 ({} 条)...".format(tag, len(general_data)))
        result["general"] = evaluate_general(
            model, tokenizer, general_data, cfg_eval["max_new_tokens"],
            cfg_eval["ppl_max_length"], args.gen_batch_size, args.ppl_batch_size)

    if ifeval_data and not args.skip_ifeval:
        print("\n[{}] 指令遵循评估 ({} 条)...".format(tag, len(ifeval_data)))
        result["instruction_following"] = evaluate_instruction_following(
            model, tokenizer, ifeval_data, cfg_eval["max_new_tokens"], args.gen_batch_size)

    gen_stats = (result.get("heldout") or result.get("legal") or {}).get("gen_stats")
    if gen_stats:
        result["efficiency"] = measure_efficiency(model, gen_stats)
    return result


# 上线门槛
def evaluate_gates(ft_res, base_res, gates):
    """逐条判定上线门槛. 返回 [(检查项, 实测值, 阈值, 方向, 是否通过)]."""
    if not ft_res or not gates:
        return []

    legal = ft_res.get("legal") or ft_res.get("heldout") or {}
    cite = legal.get("citation", {})
    ifr = ft_res.get("instruction_following") or {}
    base_gen_ppl = ((base_res or {}).get("general") or {}).get("unconditional_ppl")
    ft_gen_ppl = (ft_res.get("general") or {}).get("unconditional_ppl")

    rows = []

    def add(name, value, threshold, higher_better):
        if value is None:
            rows.append((name, None, threshold, higher_better, None))
            return
        ok = value >= threshold if higher_better else value <= threshold
        rows.append((name, value, threshold, higher_better, bool(ok)))

    add("越界编造率", cite.get("out_of_range_rate"), gates.get("max_hallucination_rate"), False)
    # 本地库收录完整法条后, 引用精确率恒为 1, 无鉴别力, 不进门槛;
    # 引用质量改看"引用的法条是否落在该问题检索出的相关法条集合内".
    add("引用-检索一致性", cite.get("retrieval_grounded_rate"),
        gates.get("min_retrieval_grounded"), True)
    add("关键法条命中率", cite.get("key_article_recall"), gates.get("min_key_article_recall"), True)
    add("结构合规率", legal.get("format_compliance_rate"), gates.get("min_format_compliance"), True)
    add("指令严格遵循率", ifr.get("ifr_strict"), gates.get("min_ifr_strict"), True)

    if base_gen_ppl and ft_gen_ppl:
        degradation = (ft_gen_ppl - base_gen_ppl) / base_gen_ppl
        rows.append(("通用 PPL 恶化幅度", round(degradation, 4),
                     gates.get("max_general_ppl_degradation"), False,
                     bool(degradation <= gates.get("max_general_ppl_degradation", 1.0))))
    else:
        rows.append(("通用 PPL 恶化幅度", None, gates.get("max_general_ppl_degradation"),
                     False, None))
    return rows


# 报告
def _fmt(value, digits=4):
    if value is None:
        return "-"
    if isinstance(value, float):
        # 必须用 f 格式: "{:.1}".format(2000.0) 会得到 "2e+03", 报告里没法看
        return "{:.{d}f}".format(value, d=digits).rstrip("0").rstrip(".") or "0"
    return str(value)


def _delta(base, ft, higher_better=True):
    """生成带方向箭头的对比串, 用于快速看出微调是变好还是变坏."""
    if base is None or ft is None or not isinstance(base, (int, float)) or not isinstance(ft, (int, float)):
        return ""
    diff = ft - base
    if abs(diff) < 1e-9:
        return " (=)"
    better = diff > 0 if higher_better else diff < 0
    return " ({}{:.4f})".format("+" if diff > 0 else "", diff) + (" 改善" if better else " 退化")


def _legal_rows(base, ft):
    """法律测试集的指标对比行定义: (指标名, 取值路径, 越高越好 or None 表示无方向)."""
    rows = [
        ("BLEU (语料级)", lambda r: r["bleu"], True),
        ("chrF (字符级)", lambda r: r["chrf"], True),
        ("ROUGE-1", lambda r: r["rouge"]["rouge-1"], True),
        ("ROUGE-2", lambda r: r["rouge"]["rouge-2"], True),
        ("ROUGE-L", lambda r: r["rouge"]["rouge-l"], True),
        ("条件困惑度 PPL", lambda r: r["conditional_ppl"], False),
        ("Distinct-1", lambda r: r["distinct_1"], True),
        ("Distinct-2", lambda r: r["distinct_2"], True),
        ("结构合规率", lambda r: r["format_compliance_rate"], True),
        ("引用精确率", lambda r: r["citation"]["citation_precision"], True),
        ("越界编造率", lambda r: r["citation"]["out_of_range_rate"], False),
        ("本地库可溯源率", lambda r: r["citation"]["local_kb_grounded_rate"], True),
        ("引用-检索一致性", lambda r: r["citation"]["retrieval_grounded_rate"], True),
        ("关键法条命中率", lambda r: r["citation"]["key_article_recall"], True),
        ("库外法源引用占比", lambda r: r["citation"]["out_of_kb_ratio"], None),
        ("平均引用法条数", lambda r: r["citation"]["avg_citations_per_answer"], True),
        ("平均回答字数", lambda r: r["avg_answer_chars"], None),
        ("空回答率", lambda r: r["empty_answer_rate"], False),
    ]
    out = []
    for name, getter, higher in rows:
        try:
            b, f = getter(base), getter(ft)
        except (KeyError, TypeError):
            continue
        out.append((name, b, f, higher))
    return out


def build_report(base_res, ft_res, judge, significance, meta, gates_rows, gate_pass):
    """生成 Markdown 对比报告."""
    counter = [0]

    def heading(title):
        counter[0] += 1
        return ["", "## {}. {}".format(counter[0], title), ""]

    lines = [
        "# 微调效果评估报告",
        "",
        "- 基座模型: `{}`".format(meta["model_path"]),
        "- LoRA 权重: `{}`".format(meta["lora_path"]),
        "- 测试样本: held-out {} 条 / 手写集 {} 条 / 通用 {} 条 / 指令遵循 {} 条".format(
            meta["num_heldout"], meta["num_legal"], meta["num_general"], meta["num_ifeval"]),
        "- 生成方式: 贪心解码, max_new_tokens={}, 批量 {}".format(
            meta["max_new_tokens"], meta["gen_batch_size"]),
        "- 总耗时: {:.1f} 秒".format(meta["elapsed_seconds"]),
        "",
        "> 指标口径说明: held-out 集与训练目标同分布, PPL/ROUGE 这类分布敏感指标以该集为准; "
        "手写集参考为散文式摘要, 与训练目标风格不同, 其 ROUGE/PPL 仅供参照, 不作为结论依据.",
    ]

    # 1. held-out
    if base_res.get("heldout") and ft_res and ft_res.get("heldout"):
        lines += heading("分布内测试集 (held-out, 分布敏感指标以此为准)") + [
            "| 指标 | 基座 | 微调 | 变化 |", "|------|------|------|------|"]
        for name, b, f, higher in _legal_rows(base_res["heldout"], ft_res["heldout"]):
            delta = _delta(b, f, higher) if higher is not None else ""
            lines.append("| {} | {} | {} |{} |".format(name, _fmt(b), _fmt(f), delta))

    # 2. 手写集
    if base_res.get("legal") and ft_res and ft_res.get("legal"):
        lines += heading("手写泛化测试集 (风格无关指标)") + [
            "| 指标 | 基座 | 微调 | 变化 |", "|------|------|------|------|"]
        for name, b, f, higher in _legal_rows(base_res["legal"], ft_res["legal"]):
            delta = _delta(b, f, higher) if higher is not None else ""
            lines.append("| {} | {} | {} |{} |".format(name, _fmt(b), _fmt(f), delta))

    # 3. 指令遵循
    ib = base_res.get("instruction_following")
    ifr = (ft_res or {}).get("instruction_following")
    if ib and ifr:
        lines += heading("指令遵循率 (IFR)") + ["| 指标 | 基座 | 微调 |", "|------|------|------|"]
        lines.append("| 样本级严格遵循率 | {} | {} |".format(_fmt(ib["ifr_strict"]), _fmt(ifr["ifr_strict"])))
        lines.append("| 指令级宽松遵循率 | {} | {} |".format(_fmt(ib["ifr_loose"]), _fmt(ifr["ifr_loose"])))
        lines.append("")
        lines.append("按约束类型拆分 (微调模型):")
        lines.append("")
        lines.append("| 约束类型 | 遵循率 | 样本数 |")
        lines.append("|------|------|------|")
        type_count = {}
        for d in ifr["details"]:
            for c in d["constraints"]:
                type_count[c["type"]] = type_count.get(c["type"], 0) + 1
        for t, v in ifr["by_constraint_type"].items():
            lines.append("| {} | {} | {} |".format(t, _fmt(v), type_count.get(t, "-")))

    # 4. 通用能力
    gb = base_res.get("general") or {}
    gf = (ft_res or {}).get("general") or {}
    if gb or gf:
        lines += heading("通用能力 (灾难性遗忘检测)") + [
            "| 指标 | 基座 | 微调 | 变化 |", "|------|------|------|------|"]
        if gb.get("unconditional_ppl") is not None and gf.get("unconditional_ppl") is not None:
            lines.append("| 通用语料无条件 PPL (主指标) | {} | {} |{} |".format(
                _fmt(gb["unconditional_ppl"]), _fmt(gf["unconditional_ppl"]),
                _delta(gb["unconditional_ppl"], gf["unconditional_ppl"], False)))
        if gb.get("qa") and gf.get("qa"):
            lines.append("| 通用 QA BLEU | {} | {} |{} |".format(
                _fmt(gb["qa"]["bleu"]), _fmt(gf["qa"]["bleu"]),
                _delta(gb["qa"]["bleu"], gf["qa"]["bleu"], True)))
            lines.append("| 通用 QA chrF | {} | {} |{} |".format(
                _fmt(gb["qa"]["chrf"]), _fmt(gf["qa"]["chrf"]),
                _delta(gb["qa"]["chrf"], gf["qa"]["chrf"], True)))
            lines.append("| 通用 QA ROUGE-L | {} | {} |{} |".format(
                _fmt(gb["qa"]["rouge"]["rouge-l"]), _fmt(gf["qa"]["rouge"]["rouge-l"]),
                _delta(gb["qa"]["rouge"]["rouge-l"], gf["qa"]["rouge"]["rouge-l"], True)))
        if gb.get("choice") and gf.get("choice"):
            lines.append("| 选择题准确率 (loglikelihood) | {} | {} |{} |".format(
                _fmt(gb["choice"]["accuracy"]), _fmt(gf["choice"]["accuracy"]),
                _delta(gb["choice"]["accuracy"], gf["choice"]["accuracy"], True)))

    # 5. 工程效率
    eff = (ft_res or {}).get("efficiency")
    eff_b = base_res.get("efficiency")
    if eff:
        lines += heading("工程效率与成本") + ["| 指标 | 基座 | 微调 |", "|------|------|------|"]
        lines.append("| 生成吞吐 (tokens/s) | {} | {} |".format(
            _fmt((eff_b or {}).get("gen_tokens_per_second"), 2),
            _fmt(eff.get("gen_tokens_per_second"), 2)))
        lines.append("| 峰值显存 (MB) | {} | {} |".format(
            _fmt((eff_b or {}).get("peak_gpu_memory_mb"), 1),
            _fmt(eff.get("peak_gpu_memory_mb"), 1)))
        lines.append("| LoRA 参数量 | {} | {} |".format(
            (eff_b or {}).get("lora_params", "-"), eff.get("lora_params", "-")))
        lines.append("| LoRA 参数占比 | {} | {} |".format(
            _fmt((eff_b or {}).get("lora_ratio"), 6), _fmt(eff.get("lora_ratio"), 6)))

    # 6. LLM 裁判
    if judge:
        lines += heading("LLM 裁判 ({})".format(llm_cfg["model"])) + [
            "| 维度 | 基座 | 微调 |", "|------|------|------|"]
        for dim in JUDGE_DIMENSIONS:
            b = (judge.get("base_dim_scores") or {}).get(dim)
            f = (judge.get("ft_dim_scores") or {}).get(dim)
            lines.append("| {} | {} | {} |".format(dim, _fmt(b, 3), _fmt(f, 3)))
        ab = judge["ab_test"]
        lines += [
            "",
            "A/B 双向盲评: 微调胜 {} 条, 基座胜 {} 条, 持平 {} 条, 调用失败 {} 条".format(
                ab["ft_win"], ab["base_win"], ab["tie"], ab["invalid"]),
        ]

    # 7. 显著性
    lines += heading("统计显著性 (配对 bootstrap, {} 次重采样)".format(
        cfg_eval.get("bootstrap_samples", 2000))) + [
        "| 指标 | 平均提升 | 95% 置信区间 | p 值 | 是否显著 |", "|------|------|------|------|------|"]
    if significance:
        for name, s in significance.items():
            lines.append("| {} | {:+.4f} | [{:.4f}, {:.4f}] | {:.4f} | {} |".format(
                name, s["mean_diff"], s["ci95"][0], s["ci95"][1], s["p_value"],
                "是" if s["significant"] else "否"))
    else:
        lines.append("| - | 无可配对指标 | - | - | - |")
    lines += [
        "",
        "注: PPL 类指标在 log 域 (逐 token NLL) 上做检验, 已按「越低越好」翻转方向, "
        "因此表中 PPL 行**正值代表改善**; 在 log 域做是为了避免少数高困惑度的短样本主导均值.",
    ]

    # 8. 上线门槛
    if gates_rows:
        verdict = "**PASS** 满足全部上线门槛" if gate_pass else "**FAIL** 存在未达标项, 不具备上线条件"
        lines += heading("上线门槛判定") + [
            "结论: {}".format(verdict), "",
            "| 检查项 | 实测值 | 阈值 | 判定 |", "|------|------|------|------|"]
        for name, value, threshold, higher, ok in gates_rows:
            if value is None:
                lines.append("| {} | - | {} | 未评估 |".format(
                    name, "{}{}".format(">=" if higher else "<=", threshold)))
            else:
                lines.append("| {} | {} | {} | {} |".format(
                    name, _fmt(value), "{}{}".format(">=" if higher else "<=", threshold),
                    "PASS" if ok else "FAIL"))

    lines += heading("结论解读要点") + [
        "1. held-out 集的 PPL / ROUGE 是判断微调是否生效的主依据; 手写集的对应值因参考风格不同, 只看趋势.",
        "2. 越界编造率是法律场景的红线: 只要模型引用了不存在的条号, 该版本就不具备上线条件.",
        "3. 引用-检索一致性衡量「引用的法条与问题是否相关」, 比只看条号是否存在更贴近法律正确性.",
        "4. 通用语料无条件 PPL 是灾难性遗忘的主指标, 明显上升说明需要在训练数据中掺入通用指令数据.",
        "5. Distinct-n 暴跌说明模型退化成套话复读机, 需要提高训练数据多样性或降低训练轮数.",
        "6. 置信区间跨过 0 表示差异可能来自随机波动, 样本量不足时应扩充测试集再下结论.",
        "",
    ]
    return "\n".join(lines)


def build_chart(base_res, ft_res, output_dir):
    """生成指标对比 SVG 图, 便于汇报时一眼看出微调收益.

    刻意不依赖 matplotlib: 实测部分 Windows 环境下 matplotlib 的 bezier 编译扩展会
    触发致命异常 (code 0xc06d007f), 任何绘图调用都直接杀掉进程, 且 Python 层的
    try/except 捕获不到 (进程级崩溃, 不是异常). SVG 是纯文本, 零依赖, 永远能出图.
    """
    def _panel(name, source_b, source_f, keys):
        rows = []
        for label, getter in keys:
            try:
                rows.append((label, getter(source_b), getter(source_f)))
            except (KeyError, TypeError):
                continue
        return (name, rows)

    def _cite(key):
        return lambda r: r["citation"][key]

    panels = []
    held_b, held_f = base_res.get("heldout"), (ft_res or {}).get("heldout")
    if held_b and held_f:
        panels.append(_panel("分布内 held-out 集（分布敏感指标）", held_b, held_f, [
            ("ROUGE-L", lambda r: r["rouge"]["rouge-l"]),
            ("BLEU / 100", lambda r: r["bleu"] / 100 if r["bleu"] else None),
            ("结构合规率", lambda r: r["format_compliance_rate"]),
            ("关键法条命中率", _cite("key_article_recall")),
            ("引用-检索一致性", _cite("retrieval_grounded_rate")),
        ]))

    legal_b, legal_f = base_res.get("legal"), (ft_res or {}).get("legal")
    if legal_b and legal_f:
        panels.append(_panel("手写泛化集（风格无关指标）", legal_b, legal_f, [
            ("结构合规率", lambda r: r["format_compliance_rate"]),
            ("引用精确率", _cite("citation_precision")),
            ("引用-检索一致性", _cite("retrieval_grounded_rate")),
            ("关键法条命中率", _cite("key_article_recall")),
            ("越界编造率（越低越好）", _cite("out_of_range_rate")),
        ]))

    gb, gf = base_res.get("general") or {}, (ft_res or {}).get("general") or {}
    if gb or gf:
        panels.append(("通用能力（灾难性遗忘）", [
            ("选择题准确率", (gb.get("choice") or {}).get("accuracy"),
             (gf.get("choice") or {}).get("accuracy")),
            ("无条件 PPL / 50（越低越好）",
             gb["unconditional_ppl"] / 50 if gb.get("unconditional_ppl") else None,
             gf["unconditional_ppl"] / 50 if gf.get("unconditional_ppl") else None),
        ]))

    ib, ifr = base_res.get("instruction_following"), (ft_res or {}).get("instruction_following")
    if ib and ifr:
        panels.append(("指令遵循率", [
            ("样本级严格遵循率", ib["ifr_strict"], ifr["ifr_strict"]),
            ("指令级宽松遵循率", ib["ifr_loose"], ifr["ifr_loose"]),
        ]))

    panels = [(t, rows) for t, rows in panels if rows]
    if not panels:
        return None

    # 布局参数
    width, label_w, bar_max = 470, 150, 250
    row_h, bar_h, panel_gap = 36, 12, 26
    bar_x = label_w + 12

    total_h = 46  # 顶部图例
    for _, rows in panels:
        total_h += 26 + row_h * len(rows) + panel_gap

    def esc(text):
        return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" '
        'viewBox="0 0 {} {}" font-family="Microsoft YaHei, PingFang SC, SimHei, sans-serif">'.format(
            width, total_h, width, total_h),
        '<rect width="{}" height="{}" fill="#ffffff"/>'.format(width, total_h),
        '<rect x="20" y="18" width="12" height="12" fill="#9aa5b1"/>',
        '<text x="38" y="28" font-size="12" fill="#1f2328">基座</text>',
        '<rect x="80" y="18" width="12" height="12" fill="#c0392b"/>',
        '<text x="98" y="28" font-size="12" fill="#1f2328">微调后</text>',
    ]

    y = 46
    for title, rows in panels:
        parts.append('<text x="20" y="{}" font-size="13" font-weight="bold" fill="#1f2328">{}</text>'.format(
            y + 14, esc(title)))
        y += 26
        for label, bv, fv in rows:
            scale = max([abs(v) for v in (bv, fv) if v is not None] or [1.0]) or 1.0
            parts.append('<text x="20" y="{}" font-size="11" fill="#57606a">{}</text>'.format(
                y + 13, esc(label)))
            for idx, (val, color) in enumerate([(bv, "#9aa5b1"), (fv, "#c0392b")]):
                off = y + idx * (bar_h + 2)
                if val is None:
                    parts.append('<text x="{}" y="{}" font-size="10" fill="#9aa5b1">未评估</text>'.format(
                        bar_x, off + 10))
                    continue
                w = max(2.0, min(abs(val) / scale * bar_max, bar_max))
                parts.append('<rect x="{}" y="{}" width="{:.1f}" height="{}" fill="{}" rx="2"/>'.format(
                    bar_x, off, w, bar_h, color))
                parts.append('<text x="{:.1f}" y="{}" font-size="10" fill="#57606a">{:.3f}</text>'.format(
                    bar_x + w + 6, off + 10, val))
            y += row_h
        y += panel_gap

    parts.append("</svg>")

    path = os.path.join(output_dir, "metrics_compare.svg")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return path


def write_artifacts(base_res, ft_res, judge, significance, meta, gates_rows, gate_pass,
                    output_dir, result=None):
    """统一落盘: 结构化结果 / Markdown 报告 / SVG 对比图 / 逐条明细."""
    if result is None:
        result = {
            "meta": meta,
            "base_model": base_res,
            "finetuned_model": ft_res,
            "llm_judge": judge,
            "significance": significance,
            "gates": [
                {"name": n, "value": v, "threshold": t, "higher_better": h, "pass": ok}
                for n, v, t, h, ok in gates_rows
            ],
            "gate_pass": gate_pass,
        }

    result_path = os.path.join(output_dir, "evaluation_result.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    report_path = os.path.join(output_dir, "evaluation_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(build_report(base_res, ft_res, judge, significance, meta, gates_rows, gate_pass))

    chart_path = build_chart(base_res, ft_res, output_dir)

    detail_path = os.path.join(output_dir, "predictions_detail.json")
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump({
            "base_model": {
                k: v.get("predictions", []) for k, v in base_res.items()
                if isinstance(v, dict) and "predictions" in v
            },
            "finetuned_model": {
                k: v.get("predictions", []) for k, v in (ft_res or {}).items()
                if isinstance(v, dict) and "predictions" in v
            },
            "ifeval_base": (base_res.get("instruction_following") or {}).get("details", []),
            "ifeval_ft": ((ft_res or {}).get("instruction_following") or {}).get("details", []),
        }, f, ensure_ascii=False, indent=2)

    return result_path, report_path, detail_path, chart_path


def main():
    parser = argparse.ArgumentParser(description="微调效果评估 (基座 vs 微调)")
    parser.add_argument("--report_only", type=str, default=None,
                        help="仅依据已有的 evaluation_result.json 重出报告/图表/明细, 不跑模型")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--lora_path", type=str, default=None, help="省略则使用配置中的训练输出目录")
    parser.add_argument("--heldout_test", type=str, default=None)
    parser.add_argument("--legal_test", type=str, default=None, help="覆盖当前档位的泛化测试集")
    parser.add_argument("--general_test", type=str, default=None)
    parser.add_argument("--ifeval_test", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--gen_batch_size", type=int, default=None)
    parser.add_argument("--ppl_batch_size", type=int, default=None)
    parser.add_argument("--use_llm_judge", action="store_true", help="启用 LLM 裁判 (需 .env 配置 DeepSeek)")
    parser.add_argument("--skip_general", action="store_true", help="跳过通用基准集")
    parser.add_argument("--skip_ifeval", action="store_true", help="跳过指令遵循评估")
    parser.add_argument("--no_rag_grounding", action="store_true", help="关闭引用-检索一致性校验")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.gen_batch_size = args.gen_batch_size or cfg_eval.get("gen_batch_size", 8)
    args.ppl_batch_size = args.ppl_batch_size or cfg_eval.get("ppl_batch_size", 2)
    if args.max_new_tokens:
        cfg_eval["max_new_tokens"] = args.max_new_tokens

    model_path = args.model_path or cfg_model["model_name_or_path"]
    lora_path = args.lora_path or cfg_train["output_dir"]
    output_dir = _abs(args.output_dir or cfg_eval["output_dir"])
    os.makedirs(output_dir, exist_ok=True)

    # 只重出报告: 改了阈值或报告文案后, 不必再花二十分钟重跑推理
    if args.report_only:
        saved = _load_json(args.report_only)
        base_res = saved["base_model"]
        ft_res = saved.get("finetuned_model")
        significance = compute_significance(base_res, ft_res, args.seed)
        gates_rows = [(g["name"], g["value"], g["threshold"], g["higher_better"], g["pass"])
                      for g in saved.get("gates", [])]
        gate_pass = all(r[4] for r in gates_rows) if gates_rows else False
        result_path, report_path, detail_path, chart_path = write_artifacts(
            base_res, ft_res, saved.get("llm_judge"), significance, saved["meta"],
            gates_rows, gate_pass, output_dir, result=saved)
        print("已依据 {} 重新生成:".format(args.report_only))
        for p in (result_path, report_path, detail_path, chart_path):
            print("  {}".format(p))
        return 0

    heldout_file = args.heldout_test or cfg_data["heldout_file"]
    heldout_data = _load_json(heldout_file) if heldout_file and os.path.exists(_abs(heldout_file)) else []
    legal_data = _load_json(args.legal_test or TEST_FILE)
    general_data = [] if args.skip_general else _load_json(
        args.general_test or cfg_eval["general_test_file"])
    ifeval_data = [] if args.skip_ifeval else _load_json(args.ifeval_test or cfg_eval["ifeval_file"])
    law_index = build_law_index(
        cfg_eval["law_knowledge_file"], cfg_eval.get("law_total_articles"))

    if not heldout_data:
        print("[警告] 未找到 held-out 集 ({}), 分布敏感指标将缺失. 请先运行: python main.py split".format(
            heldout_file))

    grounding = None
    if cfg_eval.get("use_rag_grounding", True) and not args.no_rag_grounding:
        questions = []
        for item in list(heldout_data) + list(legal_data):
            questions.append(item["question"] if "question" in item else item["input"])
        if questions:
            try:
                print("\n构建 RAG 引用校验池 ({} 个问题)...".format(len(questions)))
                grounding = build_rag_grounding(
                    questions, cfg_eval.get("rag_grounding_top_k", 5))
            except Exception as exc:
                print("[警告] RAG 索引加载失败, 跳过引用-检索一致性: {}".format(exc))
                grounding = None

    print("=" * 60)
    print("微调效果评估中心")
    print("=" * 60)
    print("基座模型: {}".format(model_path))
    print("LoRA 权重: {}".format(lora_path))
    print("held-out {} 条 | 手写集 {} 条 | 通用 {} 条 | 指令遵循 {} 条".format(
        len(heldout_data), len(legal_data), len(general_data), len(ifeval_data)))
    print("法条知识库: {} 个法源 | 批量: 生成 {} / PPL {}".format(
        len(law_index), args.gen_batch_size, args.ppl_batch_size))

    started = time.time()
    print("\n>>> 阶段 1/2: 评估基座模型")
    base_model, tokenizer = load_base_model(model_path, bf16=cfg_train.get("bf16", True))
    base_res = evaluate_model(base_model, tokenizer, law_index, args, "基座",
                              heldout_data, legal_data, general_data, ifeval_data, grounding)

    ft_res = None
    if lora_path and os.path.isdir(_abs(lora_path)):
        print("\n>>> 阶段 2/2: 评估微调模型 (挂载 LoRA)")
        ft_model = PeftModel.from_pretrained(base_model, _abs(lora_path))
        ft_model.eval()
        ft_res = evaluate_model(ft_model, tokenizer, law_index, args, "微调",
                                heldout_data, legal_data, general_data, ifeval_data, grounding)
    else:
        print("\n[警告] 未找到 LoRA 目录: {}, 仅输出基座结果".format(lora_path))

    judge = None
    if args.use_llm_judge and ft_res:
        if not llm_cfg.get("api_key"):
            print("\n[警告] 未读取到 DEEPSEEK_API_KEY, 跳过 LLM 裁判")
        else:
            print("\n>>> LLM 裁判打分 (多维 + A/B 双向盲评)...")
            key = "legal" if "legal" in ft_res else "heldout"
            judge = run_llm_judge(
                legal_data if key == "legal" else heldout_data,
                [p["prediction"] for p in base_res[key]["predictions"]],
                [p["prediction"] for p in ft_res[key]["predictions"]],
            )
            print("  裁判完成, 有效样本 {}".format(judge["scored_samples"]))

    print("\n>>> 配对 bootstrap 显著性检验 ...")
    significance = compute_significance(base_res, ft_res, args.seed)

    gates_rows = evaluate_gates(ft_res, base_res, cfg_eval.get("gates", {}))
    gate_pass = all(r[4] for r in gates_rows) if gates_rows else False

    meta = {
        "model_path": model_path,
        "lora_path": lora_path,
        "num_heldout": len(heldout_data),
        "num_legal": len(legal_data),
        "num_general": len(general_data),
        "num_ifeval": len(ifeval_data),
        "max_new_tokens": cfg_eval["max_new_tokens"],
        "gen_batch_size": args.gen_batch_size,
        "elapsed_seconds": round(time.time() - started, 1),
    }

    result_path, report_path, detail_path, chart_path = write_artifacts(
        base_res, ft_res, judge, significance, meta, gates_rows, gate_pass, output_dir)

    print("\n" + "=" * 60)
    print("评估完成 (用时 {:.1f} 秒)".format(time.time() - started))
    print("=" * 60)
    if ft_res:
        key = "heldout" if "heldout" in ft_res else "legal"
        print("[{0}] ROUGE-L  基座 {1} -> 微调 {2}".format(
            key, base_res[key]["rouge"]["rouge-l"], ft_res[key]["rouge"]["rouge-l"]))
        print("[{0}] 条件 PPL 基座 {1} -> 微调 {2}".format(
            key, base_res[key]["conditional_ppl"], ft_res[key]["conditional_ppl"]))
        lk = "legal" if "legal" in ft_res else "heldout"
        print("[{0}] 越界编造率 基座 {1} -> 微调 {2}".format(
            lk, base_res[lk]["citation"]["out_of_range_rate"],
            ft_res[lk]["citation"]["out_of_range_rate"]))
        print("[{0}] 法条命中率 基座 {1} -> 微调 {2}".format(
            lk, base_res[lk]["citation"]["key_article_recall"],
            ft_res[lk]["citation"]["key_article_recall"]))
    if gates_rows:
        print("\n上线门槛: {}".format("PASS" if gate_pass else "FAIL"))
        for name, value, threshold, higher, ok in gates_rows:
            print("  {} {}: {} (阈值 {}{})".format(
                "PASS" if ok else "FAIL", name, _fmt(value),
                ">=" if higher else "<=", threshold))
    print("\n评估报告: {}".format(report_path))
    print("结构化结果: {}".format(result_path))
    print("逐条明细: {}".format(detail_path))
    if chart_path:
        print("对比图表: {}".format(chart_path))


if __name__ == "__main__":
    main()
