"""LLM 微调模块：以开源小模型（Qwen2.5-0.5B 等）为底座做 LoRA 训练。

流程: JSONL 指令数据 → LoRA 多轮训练(记录 loss) → 合并权重 → 导出 GGUF
(GGUF 可直接被 Ollama / llama.cpp 使用)
"""
import json
import math
import time
from pathlib import Path
from typing import Dict, Any, List, Callable, Optional

import torch
from torch.utils.data import DataLoader, Dataset

DEFAULT_BASE = Path(__file__).resolve().parent.parent / "models" / "base"

# 内置离线知识卡：训练 system 与导出 SYSTEM 共用，让模型天生知道自己是谁
SYSTEM_KNOWLEDGE = (
    "你是 ZAI，一个由分块参数训练工具微调而来的 AI 助手。"
    "ZAI 的核心流程：导入数据→分块训练→参数合并→生成验证→导出或销毁。"
    "三种训练模式：统计提取、模型训练（numpy 共现嵌入）、规则推理。"
    "合并策略：加权、平均、Borda 投票。可调参数：重复惩罚、不可重复 n-gram、温度。"
    "LLM 微调：以 Qwen2.5-0.5B 为底座，LoRA 注入 q/k/v/o，训练数据是关于 ZAI 功能的中文指令对（JSONL）。"
    "训练完成合并权重导出 GGUF，由 Ollama 加载运行；gguf-inspect 可反编译查看模型内部。"
)

# 知识关键词：回答中包含这些词的 token 损失加权，强化核心知识记忆
KNOWLEDGE_KEYWORDS = ["ZAI", "分块", "合并", "GGUF", "Ollama", "LoRA", "Borda",
                      "统计提取", "规则推理", "销毁", "Qwen", "微调", "导出"]


def _log(msg: str, cb: Optional[Callable] = None):
    print(f"[llm] {msg}")
    if cb:
        try:
            cb(msg)
        except Exception:
            pass


class InstructDataset(Dataset):
    """指令微调数据集：只对 response 部分计算 loss。"""

    def __init__(self, samples: List[Dict[str, str]], tokenizer, max_len: int = 256):
        self.data = []
        for s in samples:
            msgs = [
                {"role": "system", "content": s.get("system", SYSTEM_KNOWLEDGE)},
                {"role": "user", "content": s["instruction"]},
                {"role": "assistant", "content": s["response"]},
            ]
            prompt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            full = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            f_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
            # 截断（保留结尾 response）
            if len(f_ids) > max_len:
                f_ids = f_ids[-max_len:]
            labels = list(f_ids)
            # mask 掉 prompt 部分（前 len(p_ids) 个 token）
            mask_len = min(len(p_ids), len(labels))
            for i in range(mask_len):
                labels[i] = -100
            if len(labels) > 1 and labels[-1] != -100:
                labels[-1] = -100  # 不学习 eos? 保留原逻辑: 学习 eos 也合理，这里保留
            self.data.append({"input_ids": f_ids, "labels": labels})

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn = [], [], []
    for b in batch:
        n = maxlen - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad_id] * n)
        labels.append(b["labels"] + [-100] * n)
        attn.append([1] * len(b["input_ids"]) + [0] * n)
    out = {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attn),
    }
    if "kw_weight" in batch[0]:
        out["kw_weight"] = torch.tensor([float(b.get("kw_weight", 1.0)) for b in batch])
    return out


def load_samples(data_path: str) -> List[Dict[str, str]]:
    path = Path(data_path)
    samples = []
    if path.suffix == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        samples = data if isinstance(data, list) else [data]
    if not samples:
        raise ValueError("训练数据为空")
    return samples


def train_lora(
    base_dir: str = None,
    data_path: str = None,
    out_dir: str = None,
    epochs: int = 4,
    lr: float = 3e-4,
    batch_size: int = 1,
    lora_r: int = 8,
    max_len: int = 224,
    seed: int = 42,
    progress_cb: Optional[Callable[[str], None]] = None,
    log_every: int = 5,
    use_zopt: bool = True,
) -> Dict[str, Any]:
    """执行 LoRA 微调（默认启用自研 ZOpt 优化算法），返回训练统计。

    ZOpt 组成:
      1. warmup(前10%步) + 余弦退火学习率
      2. 知识加权损失：含核心关键词的样本 response token 损失 x2，强化知识记忆
      3. label smoothing 0.05：防止小数据过拟合
      4. EMA 参数平均：训练全程指数滑动平均，收尾时采用 EMA 权重（比最后一步更稳）
      5. 最优轮次检查点：按 epoch 平均 loss 保留最佳 adapter
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    torch.set_num_threads(max(1, __import__("os").cpu_count() or 4))
    base = Path(base_dir or DEFAULT_BASE)
    out = Path(out_dir or (base.parent / "adapter"))
    out.mkdir(parents=True, exist_ok=True)

    _log(f"加载底座模型: {base}", progress_cb)
    tokenizer = AutoTokenizer.from_pretrained(str(base))
    model = AutoModelForCausalLM.from_pretrained(
        str(base), dtype=torch.float32, low_cpu_mem_usage=True)
    model.config.use_cache = False

    _log("注入 LoRA 适配器", progress_cb)
    lcfg = LoraConfig(
        r=lora_r, lora_alpha=lora_r * 2, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    samples = load_samples(data_path)
    _log(f"训练样本: {len(samples)} 条", progress_cb)
    ds = InstructDataset(samples, tokenizer, max_len=max_len)

    # ZOpt-2: 知识加权 —— 含核心关键词的样本 response token 损失加倍
    if use_zopt:
        for i, s in enumerate(samples):
            resp = s.get("response", "")
            if any(k in resp for k in KNOWLEDGE_KEYWORDS):
                ds.data[i]["kw_weight"] = 2.0
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        collate_fn=lambda b: collate(b, pad_id))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    # ZOpt-1: warmup + 余弦退火
    total_steps = len(loader) * epochs
    warmup = max(1, int(total_steps * 0.1))
    def lr_fn(cur):
        if cur < warmup:
            return cur / warmup
        t = (cur - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    # ZOpt-4: EMA
    ema_decay = 0.999
    ema = {id(p): p.detach().clone() for p in params}

    loss_curve = []
    best_avg, best_epoch = float("inf"), 0
    step = 0
    t0 = time.time()
    model.train()
    avg = None

    for ep in range(1, epochs + 1):
        ep_loss, ep_n = 0.0, 0
        for batch in loader:
            opt.zero_grad()
            logits = model(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"]).logits
            # shift
            logits = logits[:, :-1, :]
            labels = batch["labels"][:, 1:]
            # ZOpt-3: label smoothing + ZOpt-2: 知识加权
            weights = batch.get("kw_weight")
            if weights is not None:
                weights = weights.unsqueeze(1).expand_as(labels)
            else:
                weights = torch.ones_like(labels, dtype=torch.float32)
            lsm = 0.05
            n_cls = logits.size(-1)
            logp = torch.log_softmax(logits.float(), dim=-1)
            nll = -logp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            smooth = -logp.mean(dim=-1)
            tok_loss = (1 - lsm) * nll + lsm * smooth
            mask = (labels != -100).float()
            tok_loss = tok_loss * weights * mask
            loss = tok_loss.sum() / mask.mul(weights).sum().clamp(min=1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            # EMA 更新
            with torch.no_grad():
                for p in params:
                    e = ema[id(p)]
                    e.mul_(ema_decay).add_(p.detach(), alpha=1 - ema_decay)
            step += 1
            ep_loss += loss.item(); ep_n += 1
            loss_curve.append((step, ep, round(loss.item(), 4)))
            if step % log_every == 0:
                _log(f"epoch {ep}/{epochs} step {step}/{total_steps} loss={loss.item():.4f} lr={sched.get_last_lr()[0]:.2e}", progress_cb)
        avg = ep_loss / max(1, ep_n)
        _log(f"epoch {ep} 完成, 平均 loss={avg:.4f}, 耗时 {time.time()-t0:.0f}s", progress_cb)
        # ZOpt-5: 最优轮次检查点
        if avg < best_avg:
            best_avg, best_epoch = avg, ep
            model.save_pretrained(str(out))
            tokenizer.save_pretrained(str(out))
            _log(f"  ↑ 保存最优 checkpoint (epoch {ep})", progress_cb)

    # ZOpt-4: 最终采用 EMA 权重保存
    with torch.no_grad():
        for p in params:
            p.copy_(ema[id(p)])
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))
    stats = {
        "optimizer": "ZOpt" if use_zopt else "AdamW",
        "zopt": ["warmup+cosine", "knowledge-weighted-loss x2", "label-smoothing 0.05",
                 "EMA-0.999", "best-epoch-checkpoint"],
        "trainable_params": trainable,
        "epochs": epochs,
        "steps": step,
        "samples": len(samples),
        "loss_curve": loss_curve,
        "final_loss": loss_curve[-1][2] if loss_curve else None,
        "first_avg": round(sum(l for _, e, l in loss_curve if e == 1) / max(1, sum(1 for _, e, _ in loss_curve if e == 1)), 4),
        "last_avg": round(avg, 4) if avg is not None else None,
        "best_epoch": best_epoch,
        "best_avg": round(best_avg, 4),
        "seconds": round(time.time() - t0, 1),
        "adapter_dir": str(out),
    }
    (out / "train_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(f"训练完成, EMA adapter 保存至 {out}", progress_cb)
    return stats


@torch.no_grad()
def generate(model_dir: str = None, adapter_dir: str = None, prompt: str = "你好",
             max_new_tokens: int = 64) -> str:
    """生成文本。adapter_dir 为空则用纯底座（用于训练前后对比）。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = Path(model_dir or DEFAULT_BASE)
    tok = AutoTokenizer.from_pretrained(str(base))
    model = AutoModelForCausalLM.from_pretrained(
        str(base), torch_dtype=torch.float32, low_cpu_mem_usage=True)
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
        _log(f"已加载 adapter: {adapter_dir}")
    model.eval()
    msgs = [{"role": "system", "content": SYSTEM_KNOWLEDGE},
            {"role": "user", "content": prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")["input_ids"]
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=True,
                         temperature=0.7, top_p=0.9,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    reply = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    return reply.strip()


def merge_lora(base_dir: str = None, adapter_dir: str = None, out_dir: str = None) -> str:
    """合并 LoRA 到底座权重，输出完整模型目录（供 GGUF 转换）。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    base = Path(base_dir or DEFAULT_BASE)
    out = Path(out_dir or (base.parent / "merged"))
    out.mkdir(parents=True, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(str(base), torch_dtype=torch.float32, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload()
    model.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(base)).save_pretrained(str(out))
    return str(out)
