"""微调推理测试: 加载 LoRA 权重并进行法律问答对话.

说明:
- 精度与重复惩罚读取 configs/config.yaml 的 backends.local_lora, 与网页服务保持一致,
- 推理使用与训练相同的 build_prompt (含系统提示词), 保持分布一致.
- 贪心解码 (do_sample=False), 结果稳定可复现.
"""
import os
import argparse

import torch
import yaml
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

load_dotenv()
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PROJECT_ROOT, "configs", "config.yaml"), "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

from src.prompt_template import build_prompt, DEFAULT_INSTRUCTION


def load_finetuned_model(model_path, lora_path, dtype="auto"):
    """加载微调模型 (基座 + LoRA)."""
    from src.generator import LocalLoraBackend

    base_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=LocalLoraBackend.resolve_dtype(dtype),
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, lora_path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, use_fast=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()                       # 关闭 dropout, 保证推理稳定
    return model, tokenizer


def chat(model, tokenizer, question, max_new_tokens=1024, repetition_penalty=1.0):
    """单轮问答 (与训练/评估使用同一提示词模板)."""
    prompt = build_prompt(instruction=DEFAULT_INSTRUCTION, input_text=question, use_fewshot=False)
    # 与训练 preprocess_dataset 保持一致: add_special_tokens=False
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,            # 贪心解码, 可复现
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            repetition_penalty=repetition_penalty,
        )
    return tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()


def main():
    parser = argparse.ArgumentParser(description="微调模型推理测试")
    parser.add_argument("--model_path", type=str, default=None, help="基座模型路径 (默认读取配置)")
    parser.add_argument("--lora_path", type=str, default=None, help="LoRA 权重路径 (省略则使用配置中的训练输出目录)")
    parser.add_argument("--question", type=str, default=None, help="单个问题 (省略则进入交互模式)")
    args = parser.parse_args()

    lora_cfg = CONFIG["backends"]["local_lora"]
    model_path = args.model_path or lora_cfg["model_name_or_path"]
    dtype = lora_cfg.get("dtype", "auto")
    repeat_penalty = lora_cfg.get("repetition_penalty", 1.0)
    lora_path = args.lora_path or lora_cfg["lora_path"]
    if not os.path.isdir(lora_path):
        print(f"[错误] 未找到 LoRA 权重目录: {lora_path}")
        print("请先运行: python main.py train")
        raise SystemExit(1)

    print("正在加载微调模型...")
    model, tokenizer = load_finetuned_model(model_path, lora_path, dtype=dtype)
    print("模型加载完成!\n")

    if args.question:
        print(f"问题: {args.question}\n")
        print(f"回答:\n{chat(model, tokenizer, args.question, repetition_penalty=repeat_penalty)}")
    else:
        print("法律助手交互模式 (输入 'quit' 退出)")
        while True:
            try:
                question = input("\n请输入法律问题: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in ("quit", "exit", "q"):
                break
            if not question:
                continue
            print("\n思考中...")
            print(f"\n{chat(model, tokenizer, question, repetition_penalty=repeat_penalty)}")


if __name__ == "__main__":
    main()
