# 本地模型放置说明

这个目录里的模型权重体积较大（合计约 1.5GB，单文件超过 GitHub 100MB 限制），**不纳入仓库**。
克隆项目后按下面的命令下载，放到对应子目录即可，代码里的路径无需改动。

需要三个模型，都从 ModelScope 取（国内速度比 HuggingFace 快）：

## 1. 检索嵌入模型 bge-base-zh-v1.5（391MB）

```bash
mkdir -p models/bge-base-zh-v1.5/1_Pooling
B=https://www.modelscope.cn/models/BAAI/bge-base-zh-v1.5/resolve/master
for f in config.json config_sentence_transformers.json modules.json sentence_bert_config.json \
         special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt pytorch_model.bin; do
  curl -L -o models/bge-base-zh-v1.5/$f $B/$f
done
curl -L -o models/bge-base-zh-v1.5/1_Pooling/config.json $B/1_Pooling/config.json
```

## 2. 交叉编码器精排模型 bge-reranker-base（1.1GB）

```bash
mkdir -p models/bge-reranker-base
B=https://www.modelscope.cn/models/BAAI/bge-reranker-base/resolve/master
for f in config.json model.safetensors sentencepiece.bpe.model \
         special_tokens_map.json tokenizer.json tokenizer_config.json; do
  curl -L -o models/bge-reranker-base/$f $B/$f
done
```

## 3. 本地微调后端基座 Qwen3-0.6B（可选）

只有使用 `local_lora` 后端时才需要，放在 `models/Qwen3-0.6B`，并额外安装 `peft`：
`configs/config.yaml` 里 `backends.local_lora.model_name_or_path` 指向它。
不用这个后端的话，用 `deepseek` 或 `ollama` 即可，前两个模型是检索链路必需的。

> 不想用精排时，把 `configs/config.yaml` 的 `rag.rerank.enabled` 改成 `false`，
> 服务会自动降级为加权融合排序，不影响其余功能。
