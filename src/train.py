"""
LoRA 训练入口: 使用 HuggingFace PEFT + Transformers 微调 0.6B 模型 (无量化).

训练样本通过 prompt_template.build_prompt 构造, 使提示词分布与评估/推理一致.
"""
import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType

import yaml
from dotenv import load_dotenv

load_dotenv()
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(PROJECT_ROOT, "configs", "config.yaml"), "r", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

# 训练轮数由档位决定; 数据集路径由 workspace 决定.
PROFILE = os.getenv("PROJECT_PROFILE") or CONFIG["profile"]
CONFIG["training"]["num_train_epochs"] = CONFIG["profiles"][PROFILE]["num_train_epochs"]

from src.prompt_template import build_prompt


def load_model_and_tokenizer(config):
    """加载模型与分词器 (全 bf16 精度, 不量化)."""
    model_cfg = config["model"]
    train_cfg = config["training"]

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["model_name_or_path"],
        torch_dtype=torch.bfloat16 if train_cfg.get("bf16") else torch.float32,
        device_map="auto",
        trust_remote_code=model_cfg["trust_remote_code"],
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_name_or_path"],
        trust_remote_code=model_cfg["trust_remote_code"],
        use_fast=model_cfg["use_fast_tokenizer"],
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def setup_lora(model, config):
    """配置并挂载 LoRA."""
    lora_cfg = config["lora"]
    lora_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias=lora_cfg["bias"],
        task_type=TaskType[lora_cfg["task_type"]],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def preprocess_dataset(examples, tokenizer, max_length):
    """数据预处理: Alpaca 格式转为模型输入 (使用 build_prompt)."""
    instructions = examples["instruction"]
    inputs = examples.get("input", [""] * len(instructions))
    outputs = examples["output"]

    model_inputs = {"input_ids": [], "attention_mask": [], "labels": []}

    for instr, inp, out in zip(instructions, inputs, outputs):
        # 构造提示词 (与评估/推理一致: 含系统提示词, 不加 few-shot)
        prompt_text = build_prompt(instruction=instr, input_text=inp, use_fewshot=False)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        output_ids = tokenizer(out, add_special_tokens=False)["input_ids"]

        # 截断策略: 保留提示词 (指令) 完整, 输出过长则截断尾部
        budget = max_length - len(prompt_ids) - 1  # 1 为 eos
        if budget < 0:
            # 若提示词本身过长, 截断其头部以保留指令主体
            prompt_ids = prompt_ids[-(max_length - 1):]
            budget = 0
        if len(output_ids) > budget:
            output_ids = output_ids[:budget]

        input_ids = prompt_ids + output_ids + [tokenizer.eos_token_id]
        labels = [-100] * len(prompt_ids) + output_ids + [tokenizer.eos_token_id]

        model_inputs["input_ids"].append(input_ids)
        model_inputs["attention_mask"].append([1] * len(input_ids))
        model_inputs["labels"].append(labels)

    return model_inputs


def main():
    train_cfg = CONFIG["training"]
    data_cfg = CONFIG["workspace"]

    print("法律领域 LoRA 指令微调 (0.6B / 无量化)")
    # 1. 加载模型与分词器
    print("\n[1/4] 加载模型与分词器...")
    model, tokenizer = load_model_and_tokenizer(CONFIG)

    # 2. 配置 LoRA
    print("\n[2/4] 配置 LoRA...")
    model = setup_lora(model, CONFIG)

    # 3. 加载并预处理数据
    print("\n[3/4] 加载并预处理数据...")
    dataset = load_dataset("json", data_files=data_cfg["train_file"], split="train")
    print(f"  训练数据: {len(dataset)} 条 -> {data_cfg['train_file']}")

    tokenized_dataset = dataset.map(
        lambda x: preprocess_dataset(x, tokenizer, train_cfg["max_length"]),
        batched=True,
        remove_columns=dataset.column_names,
        # Windows 下多进程 map 常因 pickle 失败, 保持 num_proc=1 (Linux/macOS 可用 4)
        num_proc=1,
    )

    # held-out 集只用来算 eval_loss, 不参与梯度更新
    eval_dataset = None
    heldout_file = data_cfg["heldout_file"]
    if train_cfg.get("eval_strategy", "no") != "no" and heldout_file and os.path.exists(
            os.path.join(PROJECT_ROOT, heldout_file.lstrip("./"))):
        raw_eval = load_dataset("json", data_files=heldout_file, split="train")
        eval_dataset = raw_eval.map(
            lambda x: preprocess_dataset(x, tokenizer, train_cfg["max_length"]),
            batched=True,
            remove_columns=raw_eval.column_names,
            num_proc=1,
        )
        print(f"  验证数据: {len(eval_dataset)} 条 -> {heldout_file}")
    else:
        print("  验证数据: 无 (eval_strategy=no 或 held-out 集不存在, 将无法判断过拟合)")

    # 4. 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
    )

    # 5. 训练参数
    print("\n[4/4] 配置训练参数并启动...")
    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        warmup_ratio=train_cfg["warmup_ratio"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        weight_decay=train_cfg["weight_decay"],
        max_grad_norm=train_cfg["max_grad_norm"],
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        bf16=train_cfg["bf16"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        optim=train_cfg["optim"],
        report_to=train_cfg["report_to"],
        seed=train_cfg.get("seed", 42),
        eval_strategy=train_cfg.get("eval_strategy", "no"),
        per_device_eval_batch_size=train_cfg.get("per_device_eval_batch_size", 4),
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    trainer.train()

    # 过拟合判定: train_loss 持续下降而 eval_loss 掉头向上, 即为过拟合
    if eval_dataset is not None:
        print("\n验证集 loss 轨迹:")
        for record in trainer.state.log_history:
            if "eval_loss" in record:
                print("  step {}: eval_loss {:.4f}".format(
                    record.get("step", "-"), record["eval_loss"]))
        train_losses = [r["loss"] for r in trainer.state.log_history if "loss" in r]
        eval_losses = [r["eval_loss"] for r in trainer.state.log_history if "eval_loss" in r]
        if train_losses and eval_losses:
            print("\n最终 train_loss {:.4f} / eval_loss {:.4f}, 差值 {:.4f}".format(
                train_losses[-1], eval_losses[-1], eval_losses[-1] - train_losses[-1]))
            if eval_losses[-1] > min(eval_losses) + 1e-6:
                print("[提示] eval_loss 未随训练同步下降, 存在过拟合, 建议减少 num_train_epochs")

    # 保存 LoRA 权重 (仅数十 MB)
    trainer.model.save_pretrained(train_cfg["output_dir"])
    tokenizer.save_pretrained(train_cfg["output_dir"])
    print(f"\n 训练完成! LoRA 权重已保存至: {train_cfg['output_dir']}")


if __name__ == "__main__":
    main()
