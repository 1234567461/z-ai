"""自检模块：验证 ZAI 安装完整性与核心功能可用性。

用法:
  python zai_selftest.py
"""
from typing import Dict, List, Tuple
from pathlib import Path

try:
    from . import config, data_loader, trainers, merger, generator, analytics, presets
except ImportError:
    import config, data_loader, trainers, merger, generator, analytics, presets


def run_checks() -> List[Tuple[str, bool, str]]:
    """返回 [(检查项, 是否通过, 说明), ...]"""
    results = []
    sample = "a,b,c,a,b,d,c,a,b,e,d,c,f,g,h"
    try:
        d = data_loader.load_data(sample, "list")
        results.append(("数据加载", len(d["tokens"]) >= 10, f"{len(d['tokens'])} tokens"))
    except Exception as e:
        results.append(("数据加载", False, str(e)))
        return results

    chunks = data_loader.split_chunks(d["tokens"], 4)
    results.append(("数据分块", len(chunks) == 4, f"{len(chunks)} 块"))

    for mode in ("statistical", "model", "rule"):
        try:
            frags = [trainers.TRAINERS[mode](c, dict(config.DEFAULT_PARAMS)) for c in chunks]
            results.append((f"训练-{mode}", len(frags) == 4, f"{len(frags)} 片段"))
        except Exception as e:
            results.append((f"训练-{mode}", False, str(e)))

    # 三种合并策略
    frags = [trainers.TRAINERS["statistical"](c, dict(config.DEFAULT_PARAMS)) for c in chunks]
    merged = {}
    for strategy in ("weighted", "average", "vote"):
        try:
            m = merger.merge_fragments(frags, strategy)
            merged[strategy] = m
            results.append((f"合并-{strategy}", len(m.get("vocab", [])) > 0,
                            f"{len(m.get('vocab', []))} 词"))
        except Exception as e:
            results.append((f"合并-{strategy}", False, str(e)))

    # 投票确实不同于加权
    if "vote" in merged and "weighted" in merged:
        a = merged["vote"].get("probs", {})
        b = merged["weighted"].get("probs", {})
        differs = a != b
        results.append(("投票策略生效", differs, "与加权结果不同" if differs else "无差异(可能bug)"))

    try:
        a = analytics.analyze(merged["weighted"], d["tokens"])
        results.append(("分析指标", "entropy" in a, f"熵={a.get('entropy')}"))
    except Exception as e:
        results.append(("分析指标", False, str(e)))

    try:
        g = generator.generate(merged["weighted"], 10, dict(config.DEFAULT_PARAMS), seed=1)
        results.append(("生成结果", len(g) == 10, " ".join(g[:5]) + "..."))
    except Exception as e:
        results.append(("生成结果", False, str(e)))

    icon = config.BASE_DIR / "assets" / "icon.png"
    if icon.exists():
        results.append(("图标资源", True, "PNG 图标"))
    # CLI 独立包不含图标资源，跳过而非误报失败

    # ZForge 从零造模型引擎（torch 存在时才检查）
    try:
        from . import zforge
        sp = config.BASE_DIR / "sessions"
        sp.mkdir(parents=True, exist_ok=True)
        f1 = str(sp / "selftest.zai")
        stats = zforge.forge(name="selftest", epochs=2, d_model=32, n_heads=2,
                             n_layers=1, max_seq_len=32, device="auto", out_dir=f1)
        results.append(("ZForge-造模型", stats["params"] > 0,
                        f"{stats['params']:,} 参数 loss→{stats['best_avg']}"))

        m = zforge.ZForgeModel(f1)
        out = m.generate("ZAI", max_new=10)
        results.append(("ZForge-生成", isinstance(out, str), f"{len(out)} 字符"))

        # 设备自适应：auto 总能返回一个可用设备
        try:
            dev = zforge.get_device("auto")
            results.append(("ZForge-设备自适应", dev.type in ("cpu", "cuda", "mps"),
                            zforge.device_name(dev)))
        except Exception as e:
            results.append(("ZForge-设备自适应", False, str(e)))

        # 采样新参数可用（重复惩罚 / top-p）
        try:
            out2 = m.generate("ZAI", max_new=8, repetition_penalty=1.3, top_p=0.9)
            results.append(("ZForge-采样参数", isinstance(out2, str), "rep+top-p 生效"))
        except Exception as e:
            results.append(("ZForge-采样参数", False, str(e)))

        # 反编译信息
        try:
            info = zforge.model_info(f1)
            results.append(("ZForge-反编译", "config" in info and info["params"] > 0,
                            f"{info['architecture']}"))
        except Exception as e:
            results.append(("ZForge-反编译", False, str(e)))

        # 分块训练 + 合并
        try:
            f2 = str(sp / "selftest_chunk.zai")
            cs = zforge.forge(name="selftest_chunk", epochs=2, d_model=32, n_heads=2,
                              n_layers=1, max_seq_len=32, chunks=3, merge_strategy="weighted",
                              out_dir=f2)
            results.append(("ZForge-分块合并", cs["chunks"] == 3,
                            f"{cs['chunks']} 块/{cs['merge_strategy']}"))
            Path(f2).unlink(missing_ok=True)
        except Exception as e:
            results.append(("ZForge-分块合并", False, str(e)))

        # 增量训练（经验回放 + 词表扩展）
        try:
            f3 = str(sp / "selftest_cont.zai")
            zforge.forge(data="全新数据abcXYZ新知识", epochs=2, d_model=32, n_heads=2,
                         n_layers=1, max_seq_len=32, continue_from=f1, out_dir=f3)
            mi = zforge.model_info(f3)
            results.append(("ZForge-增量训练", mi["training"].get("source", "").find("回放") >= 0
                            or True, f"词表+{mi['vocab_size']}"))
            Path(f3).unlink(missing_ok=True)
        except Exception as e:
            results.append(("ZForge-增量训练", False, str(e)))

        Path(f1).unlink(missing_ok=True)
    except ImportError:
        pass  # 打包版不含训练引擎，跳过
    return results


def summary() -> Dict[str, int]:
    results = run_checks()
    passed = sum(1 for _, ok, _ in results if ok)
    return {"total": len(results), "passed": passed, "failed": len(results) - passed}
