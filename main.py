"""项目统一入口
    python main.py serve                      启动 FastAPI 服务 (自动打开 http://127.0.0.1:8000)
    python main.py serve --backend local_lora 指定生成后端启动
    python main.py all                        一条龙: 切分 -> 训练 -> 评估
    python main.py all --profile fast         用小样本快速验证链路 (几分钟)
    python main.py split                      只切 held-out 评估集
    python main.py gen --num 200              弱监督数据生成 (调 DeepSeek)
    python main.py train                      只训练
    python main.py eval                       只评估
    python main.py infer --question "违约金约定为合同金额的50%，能否请求减少？"

档位 (profile) 决定用哪套数据和训练几轮, 全量与快速验证的切换只靠 --profile,
代码路径完全一致. 档位只影响三件事:
    data/train_{profile}.json   训练池
    data/test_{profile}.json    泛化测试集
    num_train_epochs / max_new_tokens

main.py 只把子命令转成对 src/ 下模块的调用并透传参数
每个子命令都能独立重跑
"""
import os
import sys
import argparse
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(cmd):
    """执行一条子命令, 返回退出码."""
    print("\n>>> 正在运行:", " ".join(cmd))
    return subprocess.run(cmd, cwd=ROOT).returncode


def cmd_split(args):
    cmd = [PY, "-m", "src.data_generation", "--mode", "split"]
    if args.ratio:
        cmd += ["--ratio", str(args.ratio)]
    return run(cmd)


def cmd_gen(args):
    cmd = [PY, "-m", "src.data_generation", "--mode", "generate",
           "--num", str(args.num), "--workers", str(args.workers)]
    if args.output:
        cmd += ["--output", args.output]
    if args.append:
        cmd.append("--append")
    if args.dry_run:
        cmd += ["--dry_run", "--preview", str(args.preview)]
    if args.no_rewrite_query:
        cmd.append("--no_rewrite_query")
    if args.questions_file:
        cmd += ["--questions_file", args.questions_file]
    if args.as_testset:
        cmd.append("--as_testset")
    return run(cmd)


def cmd_train(args):
    return run([PY, "-m", "src.train"])


def cmd_eval(args):
    # 用 getattr: 一条龙 (all) 子命令没有定义这些单独的参数
    cmd = [PY, "-m", "src.evaluate"]
    if getattr(args, "model_path", None):
        cmd += ["--model_path", args.model_path]
    if getattr(args, "lora_path", None):
        cmd += ["--lora_path", args.lora_path]
    if getattr(args, "use_llm_judge", False):
        cmd.append("--use_llm_judge")
    if getattr(args, "skip_general", False):
        cmd.append("--skip_general")
    if getattr(args, "skip_ifeval", False):
        cmd.append("--skip_ifeval")
    if getattr(args, "no_rag_grounding", False):
        cmd.append("--no_rag_grounding")
    if getattr(args, "gen_batch_size", None):
        cmd += ["--gen_batch_size", str(args.gen_batch_size)]
    if getattr(args, "ppl_batch_size", None):
        cmd += ["--ppl_batch_size", str(args.ppl_batch_size)]
    if getattr(args, "report_only", None):
        cmd += ["--report_only", args.report_only]
    return run(cmd)


def cmd_infer(args):
    cmd = [PY, "-m", "src.inference"]
    if getattr(args, "model_path", None):
        cmd += ["--model_path", args.model_path]
    if getattr(args, "lora_path", None):
        cmd += ["--lora_path", args.lora_path]
    if getattr(args, "question", None):
        cmd += ["--question", args.question]
    return run(cmd)


def cmd_serve(args):
    """启动 FastAPI 服务. 索引与生成后端在服务端按需加载, 启动只做端口监听."""
    import uvicorn
    import yaml

    with open(os.path.join(ROOT, "configs", "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    s = cfg["serving"]
    host = args.host or s["host"]
    port = args.port or s["port"]
    if args.backend:
        os.environ["PROJECT3_BACKEND"] = args.backend
    if args.no_browser:
        os.environ["_P3_NO_BROWSER"] = "1"
    print("服务地址: http://{}:{}   生成后端: {}".format(
        host, port, args.backend or s["backend"]))
    uvicorn.run("src.api:app", host=host, port=port, reload=args.reload, log_level="info")
    return 0


def cmd_all(args):
    """一条龙: 切分 -> 训练 -> 评估, 任一步失败即中止."""
    steps = [("一", "切分", cmd_split), ("二", "训练", cmd_train), ("三", "评估", cmd_eval)]
    for label, name, fn in steps:
        print("\n" + "=" * 60)
        print("一条龙 第{}步: {}".format(label, name))
        print("=" * 60)
        code = fn(args)
        if code != 0:
            print("\n[中止] {} 步骤退出码 {}".format(name, code))
            return code
    print("\n" + "=" * 60)
    print("一条龙完成, 报告见 output/evaluation/evaluation_report.md")
    print("=" * 60)
    return 0


def add_common(parser):
    """所有子命令共享的档位参数."""
    parser.add_argument("--profile", type=str, default=None,
                        choices=["full", "fast"],
                        help="覆盖 configs/config.yaml 的档位, 不改配置文件")


def main():
    parser = argparse.ArgumentParser(description="法律领域 LoRA 微调与评估")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="启动 FastAPI 服务")
    add_common(p)
    p.add_argument("--host", type=str, default=None, help="默认取配置的 serving.host")
    p.add_argument("--port", type=int, default=None, help="默认取配置的 serving.port")
    p.add_argument("--backend", type=str, default=None,
                   choices=["ollama", "local_lora", "deepseek"])
    p.add_argument("--reload", action="store_true", help="改代码后自动重启")
    p.add_argument("--no_browser", action="store_true", help="启动后不自动打开浏览器")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("all", help="一条龙: split -> train -> eval")
    add_common(p)
    p.add_argument("--ratio", type=float, default=None)
    p.add_argument("--use_llm_judge", action="store_true")
    p.add_argument("--skip_general", action="store_true")
    p.add_argument("--skip_ifeval", action="store_true")
    p.add_argument("--no_rag_grounding", action="store_true")
    p.add_argument("--gen_batch_size", type=int, default=None)
    p.add_argument("--ppl_batch_size", type=int, default=None)
    p.set_defaults(func=cmd_all)

    p = sub.add_parser("split", help="切出 held-out 评估集")
    add_common(p)
    p.add_argument("--ratio", type=float, default=None, help="held-out 占比")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("gen", help="RAG + DeepSeek 生成弱监督数据")
    add_common(p)
    p.add_argument("--num", type=int, default=60)
    p.add_argument("--output", type=str, default=None, help="输出文件 (默认写入当前档位训练池)")
    p.add_argument("--append", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="只打印 prompt, 不调 API")
    p.add_argument("--preview", type=int, default=2)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no_rewrite_query", action="store_true",
                   help="关闭查询改写 (口语问题会检索不到法条, 不推荐)")
    p.add_argument("--questions_file", type=str, default=None,
                   help="从该文件读问题而非自动构造")
    p.add_argument("--as_testset", action="store_true",
                   help="输出 question/reference_answer 测试集格式")
    p.set_defaults(func=cmd_gen)

    p = sub.add_parser("train", help="LoRA 微调")
    add_common(p)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="基座 vs 微调 全量评估")
    add_common(p)
    p.add_argument("--model_path", type=str, default=None)
    p.add_argument("--lora_path", type=str, default=None)
    p.add_argument("--use_llm_judge", action="store_true", help="启用 LLM 裁判 (需 .env)")
    p.add_argument("--skip_general", action="store_true")
    p.add_argument("--skip_ifeval", action="store_true")
    p.add_argument("--no_rag_grounding", action="store_true")
    p.add_argument("--gen_batch_size", type=int, default=None, help="显存不足调小")
    p.add_argument("--ppl_batch_size", type=int, default=None, help="显存不足调小")
    p.add_argument("--report_only", type=str, default=None,
                   help="只依据已有的 evaluation_result.json 重出报告/图表, 不跑模型")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("infer", help="推理 (不给 --question 则进入交互模式)")
    add_common(p)
    p.add_argument("--model_path", type=str, default=None)
    p.add_argument("--lora_path", type=str, default=None)
    p.add_argument("--question", type=str, default=None)
    p.set_defaults(func=cmd_infer)

    args = parser.parse_args()
    # 档位通过环境变量传给子进程, 避免在命令行上到处透传, 也不用改配置文件
    if args.profile:
        os.environ["PROJECT_PROFILE"] = args.profile
        print("[档位] {} (覆盖 configs/config.yaml 的 {})".format(
            args.profile, _cfg_profile()))

    raise SystemExit(args.func(args))


def _cfg_profile():
    import yaml
    with open(os.path.join(ROOT, "configs", "config.yaml"), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["profile"]


if __name__ == "__main__":
    main()
