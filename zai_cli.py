#!/usr/bin/env python3
"""ZAI CLI - 终端命令行版本，与桌面版共用核心模块。

用法:
  python zai_cli.py load <文件> [--fmt 格式]
  python zai_cli.py train --mode statistical --chunks 4 [参数...]
  python zai_cli.py generate [--n 30] [--seed 1]
  python zai_cli.py export [--kind params|model] [--out 路径]
  python zai_cli.py analyze                       # 查看训练分析指标
  python zai_cli.py preset [save|load|list|del]   # 管理参数预设
  python zai_cli.py selftest                      # 自检安装完整性
  python zai_cli.py llm-train --data data.jsonl --epochs 4   # LLM LoRA 微调
  python zai_cli.py llm-export                    # 合并权重并导出 GGUF
  python zai_cli.py llm-chat "你好"               # 用微调后的模型回答
  python zai_cli.py gguf-inspect 模型.gguf        # 反编译检查 GGUF
  python zai_cli.py forge --data 数据.txt --name myai  # 从零自造模型（不用任何底座）
  python zai_cli.py forge-gen \"你好\" --model myai    # 用自造模型生成
  python zai_cli.py forge-info --model myai          # 查看自造模型结构
  python zai_cli.py destroy
  python zai_cli.py demo
  python zai_cli.py --help
"""
import sys
import json
import argparse
import tempfile
import shutil
from pathlib import Path

# Windows 控制台默认 cp1252/gbk 不支持 ✓ 与中文，强制 UTF-8 输出
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import config
from app.data_loader import load_data, split_chunks, detect_format
from app.trainers import TRAINERS
from app.merger import merge_fragments
from app.generator import generate
from app.analytics import analyze, distribution_data
from app import presets as preset_mod

STATE_FILE = Path(tempfile.gettempdir()) / "zai_cli_state.json"


def load_state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_state(s):
    STATE_FILE.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")


def clear_state():
    if STATE_FILE.exists():
        STATE_FILE.unlink()


def cmd_load(args):
    path = Path(args.file)
    if not path.exists():
        print(f"✗ 文件不存在: {path}"); return 1
    text = path.read_text(encoding="utf-8", errors="replace")
    fmt = args.fmt or detect_format(path.name, text)
    try:
        r = load_data(text, fmt)
    except Exception as e:
        print(f"✗ 解析失败: {e}"); return 1
    state = load_state()
    state["tokens"] = r["tokens"]
    state["meta"] = r["meta"]
    state.pop("merged", None); state.pop("params", None)
    save_state(state)
    print(f"✓ 已载入: {r['meta']['token_count']} 个 token, {r['meta']['unique_count']} 个唯一值 (格式:{fmt})")
    return 0


def cmd_train(args):
    state = load_state()
    tokens = state.get("tokens", [])
    if not tokens:
        print("✗ 尚未载入数据，请先运行 load 命令"); return 1
    if args.mode not in TRAINERS:
        print(f"✗ 未知模式: {args.mode}"); return 1
    params = {
        "chunk_count": args.chunks,
        "repetition_penalty": args.repetition_penalty,
        "no_repeat_ngram": args.no_repeat_ngram,
        "temperature": args.temperature,
        "train_epochs": args.epochs,
        "merge_strategy": args.merge,
    }
    chunks = split_chunks(tokens, params["chunk_count"])
    fragments = []
    for i, ch in enumerate(chunks):
        frag = TRAINERS[args.mode](ch, params)
        fragments.append(frag)
        print(f"  分块 {i+1}/{len(chunks)} 完成 ({len(ch)} 样本)")
    merged = merge_fragments(fragments, params["merge_strategy"])
    state["merged"] = merged
    state["params"] = params
    save_state(state)
    print(f"✓ 训练完成 · 模式:{merged.get('kind')} · 词汇量:{len(merged.get('vocab', []))} · 分块:{merged.get('fragment_count')}")
    a = analyze(merged, tokens)
    extras = []
    if "entropy" in a: extras.append(f"熵:{a['entropy']}")
    if "token_diversity" in a: extras.append(f"多样性:{a['token_diversity']}")
    if "final_loss" in a: extras.append(f"损失:{a['final_loss']}")
    if extras:
        print("  指标: " + "  ".join(extras))
    top = distribution_data(merged, 5)
    print("  高频: " + "  ".join(f"{d['label']}({d['value']})" for d in top))
    return 0


def cmd_generate(args):
    state = load_state()
    merged = state.get("merged")
    if not merged:
        print("✗ 尚未训练，请先运行 train 命令"); return 1
    params = state.get("params", config.DEFAULT_PARAMS)
    result = generate(merged, args.n, params, seed=args.seed)
    print("✓ 生成结果:")
    print("  " + "  ".join(result))
    return 0


def cmd_export(args):
    state = load_state()
    merged = state.get("merged")
    if not merged:
        print("✗ 无参数可导出"); return 1
    if args.kind == "model":
        data = {
            "model": "zai-merged", "kind": merged.get("kind"),
            "vocab": merged.get("vocab", []),
            "embedding": merged.get("embedding"),
            "score": merged.get("score"),
            "probs": merged.get("probs"),
        }
    else:
        data = merged
    out = Path(args.out) if args.out else (config.EXPORT_DIR / f"zai_{args.kind}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✓ 已导出: {out}")
    return 0


def cmd_destroy(args):
    clear_state()
    shutil.rmtree(config.SESSION_DIR, ignore_errors=True)
    config.SESSION_DIR.mkdir(parents=True, exist_ok=True)
    print("✓ 会话已销毁，内存与磁盘已释放")
    return 0


def cmd_analyze(args):
    state = load_state()
    merged = state.get("merged")
    if not merged:
        print("✗ 尚未训练，请先运行 train 命令"); return 1
    a = analyze(merged, state.get("tokens"))
    print("✓ 训练分析:")
    for k, v in a.items():
        print(f"  {k}: {v}")
    return 0


def cmd_preset(args):
    action = args.action or "list"
    if action == "list":
        names = preset_mod.list_presets()
        print("✓ 预设列表: " + (", ".join(names) if names else "（空）"))
    elif action == "save":
        state = load_state()
        data = dict(state.get("params", config.DEFAULT_PARAMS))
        data["mode"] = args.mode
        preset_mod.save_preset(args.name, data)
        print(f"✓ 已保存预设: {args.name}")
    elif action == "load":
        data = preset_mod.load_preset(args.name)
        if not data:
            print(f"✗ 预设不存在: {args.name}"); return 1
        print(f"✓ 预设 {args.name}: {json.dumps(data, ensure_ascii=False)}")
    elif action == "del":
        ok = preset_mod.delete_preset(args.name)
        print(f"✓ 已删除: {args.name}" if ok else f"✗ 预设不存在: {args.name}")
    return 0


def cmd_selftest(args):
    from app.selfcheck import run_checks
    results = run_checks()
    for name, ok, note in results:
        print(f"  {'✓' if ok else '✗'} {name:16} {note}")
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"  结果: {passed}/{len(results)} 通过")
    return 0 if passed == len(results) else 1


def cmd_llm_train(args):
    from app.llm_trainer import train_lora
    data = args.data or str(Path(__file__).resolve().parent / "datasets" / "zai_finetune.jsonl")
    if not Path(data).exists():
        print(f"✗ 训练数据不存在: {data}"); return 1
    stats = train_lora(data_path=data, epochs=args.epochs, lr=args.lr,
                       out_dir=args.out, progress_cb=lambda m: print(" ", m))
    print("✓ LLM 微调完成")
    print(f"  可训练参数: {stats['trainable_params']:,}")
    print(f"  总步数: {stats['steps']}  耗时: {stats['seconds']}s")
    print(f"  首轮平均 loss: {stats['first_avg']}  →  末轮平均 loss: {stats['last_avg']}")
    return 0


def cmd_llm_export(args):
    from app.llm_trainer import merge_lora
    from app.gguf_exporter import export_gguf
    from app.llm_trainer import DEFAULT_BASE
    root = Path(__file__).resolve().parent
    adapter = args.adapter or str(root / "models" / "adapter")
    merged = args.merged or str(root / "models" / "merged")
    if not Path(adapter).exists():
        print(f"✗ adapter 不存在: {adapter}（先运行 llm-train）"); return 1
    print("[1/2] 合并 LoRA 权重...")
    mdir = merge_lora(str(DEFAULT_BASE), adapter, merged)
    print(f"  合并完成: {mdir}")
    print("[2/2] 导出 GGUF...")
    out = args.out or str(root / "models" / "zai-finetuned.gguf")
    gg = export_gguf(mdir, out, name=args.name or "ZAI-Qwen2.5-0.5B")
    # 生成 Ollama Modelfile（Qwen2 对话模板 + SYSTEM 内置完整离线知识卡）
    from app.llm_trainer import SYSTEM_KNOWLEDGE
    mf = Path(gg).with_suffix(".Modelfile")
    tpl = (
        'TEMPLATE """{{- if .System }}<|im_start|>system\n'
        '{{ .System }}<|im_end|>\n'
        '{{ end }}{{- range .Messages }}{{- if ne .Role "system" }}<|im_start|>{{ .Role }}\n'
        '{{ .Content }}<|im_end|>\n'
        '{{ end }}{{- end }}<|im_start|>assistant\n"""\n'
    )
    mf.write_text(
        f'FROM {gg}\n'
        + tpl +
        f'PARAMETER temperature 0.7\n'
        f'PARAMETER stop "<|im_start|>"\n'
        f'PARAMETER stop "<|im_end|>"\n'
        f'PARAMETER num_ctx 2048\n'
        f'SYSTEM """{SYSTEM_KNOWLEDGE}"""\n',
        encoding="utf-8")
    print(f"✓ Modelfile 已生成: {mf}")
    print("  Ollama 导入: ollama create zai -f", mf)
    return 0


def cmd_llm_chat(args):
    from app.llm_trainer import generate
    root = Path(__file__).resolve().parent
    adapter = args.adapter or str(root / "models" / "adapter")
    prompt = args.prompt
    while not prompt:
        prompt = input("你: ").strip()
    r = generate(adapter_dir=adapter if Path(adapter).exists() else None,
                 prompt=prompt, max_new_tokens=args.max_new)
    print("ZAI:", r[:500])
    return 0


def cmd_gguf_inspect(args):
    from app.gguf_exporter import inspect_gguf
    if not Path(args.gguf).exists():
        print(f"✗ 文件不存在: {args.gguf}"); return 1
    info = inspect_gguf(args.gguf)
    print(f"✓ 反编译: {args.gguf}")
    print("== 元数据 ==")
    for k, v in sorted(info["metadata"].items()):
        if not k.startswith("tokenizer.ggml.tokens"):
            print(f"  {k}: {str(v)[:90]}")
    print(f"== 张量 ({len(info['tensors'])}) ==")
    for t in info["tensors"][:args.limit]:
        print(f"  {t['name']:40} {t['shape']} {t['quant']}")
    if len(info["tensors"]) > args.limit:
        print(f"  ... 其余 {len(info['tensors']) - args.limit} 个省略")
    return 0


def _import_zforge():
    try:
        from app import zforge
        return zforge
    except ImportError as e:
        raise ImportError(
            "forge 需要完整 Python 环境（含 PyTorch）。"
            "打包版不含训练引擎，请用源码运行: pip install torch && python zai_cli.py forge"
        ) from e


def _resolve_forged(name, device="auto"):
    """按名字或路径定位自造模型。"""
    zf = _import_zforge()
    if not name:
        return zf.ZForgeModel.latest(device=device)
    p = Path(name)
    if p.exists() and p.suffix == ".zai":
        return zf.ZForgeModel(p, device=device)
    root = Path(__file__).resolve().parent / "models" / "forged"
    cand = p if p.suffix == ".zai" else root / f"{name}.zai"
    if not cand.exists():
        raise FileNotFoundError(f"找不到自造模型: {cand}")
    return zf.ZForgeModel(cand, device=device)


def cmd_forge(args):
    zf = _import_zforge()
    continue_from = args.continue_from
    if continue_from and not Path(continue_from).exists():
        cand = Path(__file__).resolve().parent / "models" / "forged" / f"{continue_from}.zai"
        continue_from = str(cand if cand.exists() else args.continue_from)
    try:
        stats = zf.forge(
            data=args.data, category=args.category, name=args.name,
            epochs=args.epochs, lr=args.lr, d_model=args.d_model,
            n_heads=args.heads, n_layers=args.layers, max_seq_len=args.seq_len,
            ema_decay=args.ema, chunks=args.chunks, merge_strategy=args.merge,
            continue_from=continue_from, device=args.device,
            progress_cb=lambda m: print(" ", m),
        )
    except (ImportError, ValueError) as e:
        print(f"✗ {e}"); return 1
    print("✓ 自造模型完成" + ("（增量继续训练）" if continue_from else "（从随机权重开始，无预训练底座）"))
    print(f"  架构: ZGPT {args.layers}层/{args.d_model}维/{args.heads}头 · 参数:{stats['params']:,} · 词表:{stats['vocab_size']}")
    print(f"  算力: {stats.get('device', 'CPU')}")
    if stats.get("chunks", 1) > 1:
        print(f"  分块: {stats['chunks']} 块独立训练 · {stats['merge_strategy']} 合并")
    if continue_from:
        print(f"  增量: 基于 {stats['continued_from']} · 词表 +{stats['vocab_added']} · 经验回放防遗忘")
    print(f"  loss: {stats['first_avg']} → {stats['best_avg']} ({stats['steps']}步/{stats['seconds']}s)")
    return 0


def cmd_forge_chat(args):
    try:
        m = _resolve_forged(args.model, device=getattr(args, "device", "auto"))
    except (ImportError, FileNotFoundError, ValueError) as e:
        print(f"✗ {e}"); return 1
    info = m.info()
    print(f"与自造模型 {info['name']} 对话（输入 quit 退出，架构:{info['config']['n_layers']}层/{info['params']:,}参数）")
    while True:
        try:
            q = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q", "退出"):
            break
        a = m.generate(q, max_new=args.max_new, temperature=args.temp, top_k=args.top_k,
                       repetition_penalty=args.rep, top_p=args.top_p)
        print(f"AI: {a}")
    print("✓ 对话结束（自造模型，无预训练底座）")
    return 0


def cmd_forge_gen(args):
    try:
        m = _resolve_forged(args.model, device=getattr(args, "device", "auto"))
    except (ImportError, FileNotFoundError, ValueError) as e:
        print(f"✗ {e}"); return 1
    prompt = args.prompt
    while not prompt:
        prompt = input("提示: ").strip()
    out = m.generate(prompt, max_new=args.max_new, temperature=args.temp,
                     top_k=args.top_k, seed=args.seed,
                     repetition_penalty=args.rep, top_p=args.top_p)
    print(out)
    return 0


def cmd_forge_info(args):
    try:
        m = _resolve_forged(args.model, device=getattr(args, "device", "auto"))
    except (ImportError, FileNotFoundError, ValueError) as e:
        print(f"✗ {e}"); return 1
    info = m.info()
    print(f"✓ 反编译自造模型: {m.path}")
    print(f"  名称:{info['name']}  架构:{info['architecture']}  算法:{info['algorithm']}")
    print(f"  参数:{info['params']:,}  词表:{info['vocab_size']}")
    print("  结构:")
    for k, v in info["config"].items():
        print(f"    {k}: {v}")
    print("  训练:")
    for k, v in info["training"].items():
        print(f"    {k}: {v}")
    return 0


def cmd_demo(args):
    sample = "apple banana cherry apple date banana cherry apple banana fig date cherry apple"
    state = load_state()
    r = load_data(sample, "list")
    state["tokens"] = r["tokens"]
    state["meta"] = r["meta"]
    params = dict(config.DEFAULT_PARAMS)
    params["chunk_count"] = 3
    chunks = split_chunks(r["tokens"], 3)
    fragments = [TRAINERS["statistical"](ch, params) for ch in chunks]
    merged = merge_fragments(fragments, params["merge_strategy"])
    state["merged"] = merged; state["params"] = params
    save_state(state)
    result = generate(merged, 20, params, seed=42)
    print("✓ Demo 完成")
    print(f"  token数:{r['meta']['token_count']} 词汇量:{len(merged.get('vocab', []))} 分块:{merged.get('fragment_count')}")
    print("  生成: " + "  ".join(result))
    print("  提示: 运行 'python zai_cli.py destroy' 销毁会话")
    return 0


def build_parser():
    p = argparse.ArgumentParser(
        prog="zai", description="ZAI - 分块参数训练与临时 AI 组装工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n  python zai_cli.py demo\n  python zai_cli.py load data.txt --fmt text\n  python zai_cli.py train --mode model --chunks 4\n  python zai_cli.py generate --n 50\n  python zai_cli.py export --kind params",
    )
    sub = p.add_subparsers(dest="cmd")

    pl = sub.add_parser("load", help="载入数据文件")
    pl.add_argument("file"); pl.add_argument("--fmt", default=None)
    pl.set_defaults(func=cmd_load)

    pt = sub.add_parser("train", help="分块训练并合并参数")
    pt.add_argument("--mode", default="statistical", choices=["statistical", "model", "rule"])
    pt.add_argument("--chunks", type=int, default=4)
    pt.add_argument("--repetition-penalty", type=float, default=1.2)
    pt.add_argument("--no-repeat-ngram", type=int, default=2)
    pt.add_argument("--temperature", type=float, default=1.0)
    pt.add_argument("--epochs", type=int, default=5)
    pt.add_argument("--merge", default="weighted", choices=["weighted", "average", "vote"])
    pt.set_defaults(func=cmd_train)

    pg = sub.add_parser("generate", help="生成结果")
    pg.add_argument("--n", type=int, default=30); pg.add_argument("--seed", type=int, default=None)
    pg.set_defaults(func=cmd_generate)

    pe = sub.add_parser("export", help="导出参数或模型")
    pe.add_argument("--kind", default="params", choices=["params", "model"])
    pe.add_argument("--out", default=None)
    pe.set_defaults(func=cmd_export)

    pa = sub.add_parser("analyze", help="查看训练分析指标"); pa.set_defaults(func=cmd_analyze)

    pp = sub.add_parser("preset", help="管理参数预设")
    pp.add_argument("action", nargs="?", default="list", choices=["list", "save", "load", "del"])
    pp.add_argument("--name", default="my_preset")
    pp.add_argument("--mode", default="statistical")
    pp.set_defaults(func=cmd_preset)

    ps = sub.add_parser("selftest", help="自检安装完整性"); ps.set_defaults(func=cmd_selftest)

    plt_ = sub.add_parser("llm-train", help="LLM LoRA 微调")
    plt_.add_argument("--data", default=None)
    plt_.add_argument("--epochs", type=int, default=4)
    plt_.add_argument("--lr", type=float, default=1e-4)
    plt_.add_argument("--out", default=None)
    plt_.set_defaults(func=cmd_llm_train)

    ple = sub.add_parser("llm-export", help="合并权重并导出 GGUF")
    ple.add_argument("--adapter", default=None)
    ple.add_argument("--merged", default=None)
    ple.add_argument("--out", default=None)
    ple.add_argument("--name", default=None)
    ple.set_defaults(func=cmd_llm_export)

    plc = sub.add_parser("llm-chat", help="微调模型回答")
    plc.add_argument("prompt", nargs="?", default="")
    plc.add_argument("--adapter", default=None)
    plc.add_argument("--max-new", type=int, default=64)
    plc.set_defaults(func=cmd_llm_chat)

    pgi = sub.add_parser("gguf-inspect", help="反编译检查 GGUF 文件")
    pgi.add_argument("gguf")
    pgi.add_argument("--limit", type=int, default=30)
    pgi.set_defaults(func=cmd_gguf_inspect)
    pf = sub.add_parser("forge", help="从零自造模型（不用任何预训练底座）")
    pf.add_argument("--data", default=None, help="数据文件或文本；不传用内置数据位")
    pf.add_argument("--category", default="zai", choices=["zai", "poem", "code"], help="内置数据位类别")
    pf.add_argument("--name", default="my_ai", help="模型名")
    pf.add_argument("--epochs", type=int, default=30)
    pf.add_argument("--lr", type=float, default=8e-4)
    pf.add_argument("--d-model", type=int, default=128, dest="d_model")
    pf.add_argument("--heads", type=int, default=4)
    pf.add_argument("--layers", type=int, default=3)
    pf.add_argument("--seq-len", type=int, default=64, dest="seq_len")
    pf.add_argument("--ema", type=float, default=0.0, help="EMA 衰减，如 0.999（0 关闭）")
    pf.add_argument("--chunks", type=int, default=1, help="分块数：数据分块独立训练后合并（如 4）")
    pf.add_argument("--merge", default="weighted", choices=["weighted", "average", "vote"],
                    help="分块合并策略（vote=参数中位数投票）")
    pf.add_argument("--continue-from", default=None, dest="continue_from",
                    help="基于已有模型增量继续训练（名字或 .zai 路径），自动经验回放防遗忘")
    pf.add_argument("--out", default=None, help="输出 .zai 路径")
    pf.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"],
                    help="算力设备：auto=自动检测(GPU优先)，无GPU自动用CPU")
    pf.set_defaults(func=cmd_forge)

    pfg = sub.add_parser("forge-gen", help="用自造模型生成")
    pfg.add_argument("prompt", nargs="?", default="")
    pfg.add_argument("--model", default=None, help="模型名或 .zai 路径；缺省用最新")
    pfg.add_argument("--max-new", type=int, default=60, dest="max_new")
    pfg.add_argument("--temp", type=float, default=0.5)
    pfg.add_argument("--top-k", type=int, default=15, dest="top_k")
    pfg.add_argument("--rep", type=float, default=1.3, help="重复惩罚（1.0=关，1.1~1.5 抑制循环）")
    pfg.add_argument("--top-p", type=float, default=0.9, dest="top_p", help="核采样（0.9 推荐）")
    pfg.add_argument("--seed", type=int, default=None)
    pfg.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    pfg.set_defaults(func=cmd_forge_gen)

    pfi = sub.add_parser("forge-info", help="查看自造模型结构（反编译）")
    pfi.add_argument("--model", default=None)
    pfi.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    pfi.set_defaults(func=cmd_forge_info)

    pfc = sub.add_parser("forge-chat", help="与自造模型连续对话")
    pfc.add_argument("--model", default=None)
    pfc.add_argument("--max-new", type=int, default=60, dest="max_new")
    pfc.add_argument("--temp", type=float, default=0.5)
    pfc.add_argument("--top-k", type=int, default=15, dest="top_k")
    pfc.add_argument("--rep", type=float, default=1.3, help="重复惩罚")
    pfc.add_argument("--top-p", type=float, default=0.9, dest="top_p", help="核采样")
    pfc.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    pfc.set_defaults(func=cmd_forge_chat)

    pd = sub.add_parser("destroy", help="销毁会话"); pd.set_defaults(func=cmd_destroy)
    pdemo = sub.add_parser("demo", help="一键演示完整流程"); pdemo.set_defaults(func=cmd_demo)
    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not args.cmd:
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
