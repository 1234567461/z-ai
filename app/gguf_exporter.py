"""GGUF 导出器：把 HF 格式的 Qwen2 系模型转换为 GGUF（Ollama/llama.cpp 可用）。

自研实现（不依赖 llama.cpp 仓库），使用官方 gguf-py 写入，保证 GGUF 二进制格式合法。
同时提供 inspect_gguf 反编译检查：读取任意 GGUF 的元数据与张量表。
"""
import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
from gguf import GGUFWriter, GGUFReader, LlamaFileType, GGMLQuantizationType

# Qwen2/LLaMA 风格 tensor 名映射
TENSOR_MAP = [
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
]
_LAYER_MAP = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_proj.bias", "attn_q.bias"),
    ("self_attn.k_proj.bias", "attn_k.bias"),
    ("self_attn.v_proj.bias", "attn_v.bias"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
]

# 特殊 token → GGUF token_type
_GGUF_TOKEN_TYPE = {"bos": 3, "eos": 3, "pad": 3, "unk": 2,
                    "reserved": 3, "additional": 4, "control": 3, "byte": 6, "normal": 1}


def map_tensor_name(hf_name: str) -> str:
    for src, dst in TENSOR_MAP:
        if hf_name == src:
            return dst
    if hf_name.startswith("model.layers."):
        parts = hf_name.split(".")
        idx, rest = parts[2], ".".join(parts[3:])
        for src, dst in _LAYER_MAP:
            if rest == src:
                return f"blk.{idx}.{dst}"
    raise KeyError(f"未映射的 tensor: {hf_name}")


def _load_tokenizer_data(model_dir: Path, target_size: int = None) -> Dict[str, Any]:
    tj = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tj["model"]["vocab"]  # token -> id
    added = tj.get("added_tokens", [])
    # 排序出完整词表
    n = max(vocab.values())
    for a in added:
        n = max(n, a["id"])
    tokens = [None] * (n + 1)
    types = [1] * (n + 1)
    for tok, tid in vocab.items():
        tokens[tid] = tok
    for a in added:
        tokens[a["id"]] = a["content"]
        types[a["id"]] = _GGUF_TOKEN_TYPE.get("control" if a.get("special") else "additional", 4)
    missing = [i for i, t in enumerate(tokens) if t is None]
    if missing:
        raise ValueError(f"词表缺失 id: {missing[:5]}")
    # 词表补齐到模型 vocab_size（llama.cpp 要求 tokens 数量与 embed 张量行数一致）
    if target_size and len(tokens) < target_size:
        for i in range(len(tokens), target_size):
            tokens.append(f"[UNUSED_PAD_{i}]")
            types.append(5)  # UNUSED
    merges = [
        " ".join(m) if isinstance(m, list) else m
        for m in tj["model"].get("merges", [])
    ]
    return {"tokens": tokens, "types": types, "merges": merges,
            "special": {a["content"]: a["id"] for a in added}}


def export_gguf(model_dir: str, out_file: str, name: str = "ZAI-LLM",
                dtype: str = "f16") -> str:
    """把 HF 模型目录导出为 GGUF。dtype: f16/f32"""
    from safetensors.torch import load_file
    import torch

    d = Path(model_dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    weights = {}
    for st in sorted(d.glob("*.safetensors")):
        weights.update(load_file(str(st)))

    out = Path(out_file)
    w = GGUFWriter(str(out), arch="qwen2")
    w.add_architecture()
    w.add_name(name)
    w.add_description(f"{name} - ZAI 分块参数训练工具微调产出")
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_context_length(cfg["max_position_embeddings"])
    w.add_embedding_length(cfg["hidden_size"])
    w.add_feed_forward_length(cfg["intermediate_size"])
    w.add_head_count(cfg["num_attention_heads"])
    w.add_head_count_kv(cfg.get("num_key_value_heads", cfg["num_attention_heads"]))
    w.add_layer_norm_rms_eps(cfg["rms_norm_eps"])
    w.add_rope_freq_base(cfg.get("rope_theta", 1e6))
    head_dim = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_file_type(LlamaFileType.MOSTLY_F16 if dtype == "f16" else LlamaFileType.MOSTLY_F32)

    tok = _load_tokenizer_data(d, target_size=cfg["vocab_size"])
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(tok["tokens"])
    w.add_token_scores([0.0] * len(tok["tokens"]))
    w.add_token_types(tok["types"])
    w.add_token_merges(tok["merges"])

    vocab_cfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    special = tok["special"]
    eos_id = vocab_cfg.get("eos_token", {})
    eos_id = eos_id.get("id", special.get("<|im_end|>", 151645)) if isinstance(eos_id, dict) else special.get(str(eos_id), 151645)
    w.add_eos_token_id(eos_id)
    w.add_bos_token_id(special.get("<|im_start|>", 151644))
    w.add_pad_token_id(special.get("<|endoftext|>", 151643))
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)

    # 张量：2D 矩阵转 F16 省体积；1D norm/bias 保持 F32（llama.cpp 混合精度运算要求）
    n_written = 0
    for hf_name, tensor in sorted(weights.items()):
        if hf_name == "lm_head.weight" and cfg.get("tie_word_embeddings", False):
            continue  # tied embedding 时 lm_head 不存在于权重中
        gguf_name = map_tensor_name(hf_name)
        arr = tensor.to(torch.float32).numpy()
        if arr.ndim >= 2 and dtype == "f16":
            arr = arr.astype(np.float16)
        w.add_tensor(gguf_name, arr)
        n_written += 1

    # tied embedding：补 output.weight
    if cfg.get("tie_word_embeddings", False) and "lm_head.weight" not in weights:
        emb = weights["model.embed_tokens.weight"].to(torch.float32).numpy()
        if dtype == "f16":
            emb = emb.astype(np.float16)
        w.add_tensor("output.weight", emb)
        n_written += 1

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    size_mb = out.stat().st_size / 1e6
    print(f"[gguf] 导出完成: {out} ({size_mb:.0f} MB, {n_written} tensors)")
    return str(out)


def inspect_gguf(gguf_path: str, show_tensors: bool = True, limit: int = 40) -> Dict[str, Any]:
    """反编译/检查 GGUF：解析二进制结构，输出元数据与张量表。"""
    r = GGUFReader(str(gguf_path))
    info: Dict[str, Any] = {"metadata": {}, "tensors": []}
    for field in list(r.fields.values()):
        if field.data is None or field.types is None:
            continue
        try:
            v = field.contents()
        except Exception:
            v = "<binary>"
        if isinstance(v, list) and len(v) > 8:
            v = f"[{len(v)} items] 例: {v[:4]}"
        info["metadata"][field.name] = str(v)
    for t in r.tensors:
        qt = GGMLQuantizationType(t.tensor_type)
        shape = [int(d) for d in t.shape]
        info["tensors"].append({
            "name": t.name,
            "shape": shape,
            "n_elems": int(np.prod(shape)) if shape else 0,
            "quant": qt.name,
        })
    return info
