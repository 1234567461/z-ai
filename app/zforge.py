"""ZForge - ZAI 原生「从零造模型」引擎。

完全不依赖任何预训练模型 / 第三方底座：
  - ForgeTokenizer : 从数据自动构建的字符级词表（中文/任意文本通用）
  - ZGPT           : 从随机权重初始化的自研小型 Transformer（因果语言模型）
  - forge()        : ZOpt 优化算法训练（warmup+余弦退火 / label smoothing /
                     梯度裁剪 / EMA / 最优轮次检查点）
  - ZForgeModel    : 自回归生成（temperature + top-k）
  - .zai 格式      : 自包含模型文件（配置+词表+权重+训练统计）
  - model_info()   : 反编译式查看模型内部结构
"""
from __future__ import annotations

import json
import math
import time
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

PAD_TOK, BOS_TOK, EOS_TOK, UNK_TOK = "<PAD>", "<BOS>", "<EOS>", "<UNK>"
SPECIALS = [PAD_TOK, BOS_TOK, EOS_TOK, UNK_TOK]


# ---------------------------------------------------------------- 设备自适应
def get_device(prefer: str = "auto") -> torch.device:
    """自动挑选可用算力：有 NVIDIA GPU 用 CUDA，Apple 用 MPS，否则 CPU。

    prefer: auto / cpu / cuda / mps；请求不可用时会安全回退到 CPU。
    """
    prefer = (prefer or "auto").lower()
    if prefer in ("cuda", "gpu"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if prefer == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    # auto：CUDA > MPS > CPU
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(dev: torch.device) -> str:
    if dev.type == "cuda":
        try:
            return f"GPU(CUDA:{torch.cuda.get_device_name(0)})"
        except Exception:
            return "GPU(CUDA)"
    if dev.type == "mps":
        return "GPU(MPS)"
    return "CPU"


# ---------------------------------------------------------------- 分词器
class ForgeTokenizer:
    """字符级分词器：词表完全由训练数据决定，天然支持中文与任意符号。"""

    def __init__(self, chars: Optional[List[str]] = None):
        self.itos: List[str] = list(SPECIALS) + [c for c in (chars or []) if c not in SPECIALS]
        self.stoi: Dict[str, int] = {t: i for i, t in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> "ForgeTokenizer":
        chars = sorted(set(text))
        return cls(chars)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @property
    def pad_id(self) -> int:
        return self.stoi[PAD_TOK]

    @property
    def bos_id(self) -> int:
        return self.stoi[BOS_TOK]

    @property
    def eos_id(self) -> int:
        return self.stoi[EOS_TOK]

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self.stoi.get(c, self.stoi[UNK_TOK]) for c in text)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        out = []
        for i in ids:
            t = self.itos[i] if 0 <= i < len(self.itos) else UNK_TOK
            if skip_special and t in SPECIALS:
                continue
            out.append(t)
        return "".join(out)

    def to_dict(self) -> Dict[str, Any]:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ForgeTokenizer":
        tk = cls.__new__(cls)
        tk.itos = list(d["itos"])
        tk.stoi = {t: i for i, t in enumerate(tk.itos)}
        return tk


# ---------------------------------------------------------------- 配置
@dataclass
class ForgeConfig:
    vocab_size: int
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    max_seq_len: int = 96
    ffn_mult: int = 4
    dropout: float = 0.1
    tie_embeddings: bool = True

    def __post_init__(self):
        if self.d_model % self.n_heads != 0:
            self.d_model = self.n_heads * (self.d_model // self.n_heads)
        self.head_dim = self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("head_dim", None)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ForgeConfig":
        d = {k: v for k, v in d.items() if k != "head_dim"}
        return cls(**d)


# ---------------------------------------------------------------- 模型
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ForgeConfig):
        super().__init__()
        self.n_heads, self.head_dim = cfg.n_heads, cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len)).view(
                1, 1, cfg.max_seq_len, cfg.max_seq_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = self.attn_drop(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().reshape(B, T, C)
        return self.resid_drop(self.proj(y))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ForgeConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model * cfg.ffn_mult),
            nn.GELU(),
            nn.Linear(cfg.d_model * cfg.ffn_mult, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class ZGPT(nn.Module):
    """从零初始化的自研因果语言模型。"""

    def __init__(self, cfg: ForgeConfig, label_smoothing: float = 0.05):
        super().__init__()
        self.cfg = cfg
        self.label_smoothing = label_smoothing
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        _, T = idx.shape
        if T > self.cfg.max_seq_len:
            idx = idx[:, -self.cfg.max_seq_len:]
            T = idx.shape[1]
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                label_smoothing=self.label_smoothing,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new: int, temperature: float = 0.8,
                 top_k: int = 40, eos_id: Optional[int] = None,
                 repetition_penalty: float = 1.0, top_p: float = 1.0,
                 no_repeat_ngram: int = 0) -> torch.Tensor:
        self.eval()
        for _ in range(max_new):
            cond = idx[:, -self.cfg.max_seq_len:]
            logits, _ = self(cond)
            logits = logits[:, -1, :] / max(temperature, 1e-4)

            # ① 重复惩罚：向量化实现，避免 GPU 上逐 token 的 Python 循环同步
            if repetition_penalty and repetition_penalty > 1.0:
                valid = (cond >= 0) & (cond < logits.size(-1))
                tokens = cond[valid]                       # 在设备上，不 .tolist()
                if tokens.numel() > 0:
                    uniq = torch.unique(tokens)
                    rows = torch.arange(logits.size(0), device=logits.device)
                    # 只在 batch=1 时按 token 集合惩罚；多 batch 用 gather 广播
                    if logits.size(0) == 1:
                        factor = torch.ones_like(logits[0])
                        factor[uniq.long()] = 1.0 / repetition_penalty
                        logits = logits * factor.unsqueeze(0)
                    else:
                        # 构造 [B, V] 掩码，命中过的 token 位置降权
                        mask = torch.zeros_like(logits, dtype=torch.bool)
                        for b in range(logits.size(0)):
                            tb = cond[b][valid[b]].unique().long()
                            mask[b, tb] = True
                        logits = torch.where(mask, logits / repetition_penalty, logits)

            # ② n-gram 禁重复：避免 "ZAI。\nZAI。" 这类循环（对中文字符级尤其有效）
            if no_repeat_ngram and no_repeat_ngram > 1:
                n = no_repeat_ngram
                # 对 batch=1 用一次 tolist 找禁词（CPU 同步一次，词数极少）
                cur = cond[0].tolist()
                banned = set()
                if len(cur) >= n:
                    prefix = cur[-(n - 1):]
                    for j in range(len(cur) - n + 1):
                        if cur[j:j + n - 1] == prefix:
                            banned.add(cur[j + n - 1])
                for t in banned:
                    if 0 <= t < logits.size(-1):
                        logits[0, t] = float("-inf")

            # ③ top-k 截断
            if top_k and top_k > 0:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

            # ④ top-p（nucleus）核采样：只保留累计概率达 p 的核心候选
            if top_p and 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, dim=-1, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[:, 0] = False  # 至少保留一个候选
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], dim=1)
            if eos_id is not None and nxt.item() == eos_id:
                break
        return idx


# ---------------------------------------------------------------- 数据集
class WindowDataset(Dataset):
    def __init__(self, samples: List[Tuple[List[int], List[int]]]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        x, y = self.samples[i]
        return {"input_ids": x, "labels": y}


def build_samples(text: str, tk: ForgeTokenizer, seq_len: int,
                  stride: Optional[int] = None, max_samples: int = 6000) -> List[Tuple[List[int], List[int]]]:
    """滑窗切分训练样本（字符级下一 token 预测）。"""
    ids = tk.encode(text, add_bos=True, add_eos=True)
    stride = stride or max(8, seq_len // 4)
    samples = []
    for i in range(0, max(1, len(ids) - seq_len), stride):
        chunk = ids[i:i + seq_len + 1]
        if len(chunk) < seq_len + 1:
            break
        samples.append((chunk[:-1], chunk[1:]))
        if len(samples) >= max_samples:
            break
    if not samples:  # 数据太短时兜底
        pad = [tk.pad_id] * (seq_len + 1 - len(ids))
        ids2 = ids + pad
        samples.append((ids2[:-1], ids2[1:]))
    return samples


def collate(batch, pad_id):
    maxlen = max(len(b["input_ids"]) for b in batch)
    x, y = [], []
    for b in batch:
        n = maxlen - len(b["input_ids"])
        x.append(b["input_ids"] + [pad_id] * n)
        y.append(b["labels"] + [-100] * n)
    return {"input_ids": torch.tensor(x), "labels": torch.tensor(y)}


# ---------------------------------------------------------------- 内置数据位
BUILTIN_DATA = """ZAI 是一个从零造模型的工具。
ZAI 的英文是 Z Artificial Intelligence。
ZAI 能给数据造出属于自己的 AI。
ZAI 是什么？ZAI 是一个自己造模型的工具。
ZAI 能做什么？ZAI 可以用数据训练出专属 AI。
ZAI 的核心流程：导入数据，分块训练，参数合并，生成验证，导出或销毁。
ZAI 有三种训练模式：统计提取，模型训练，规则推理。
统计提取是频率、权重和惩罚系数的纯算法计算。
模型训练是 numpy 共现嵌入，产出可合并向量。
规则推理是稀有度和新鲜度加权的确定性规则。
ZAI 不需要别人的模型，它从随机权重开始，自己造一个模型。
ZAI 是可定制的，你可以给它任何数据，它就会学会数据的风格和知识。
ZAI 的会话用完可以销毁，释放内存和磁盘。
ZAI 支持命令行、桌面界面和移动端。
ZAI 可以导出模型文件，也可以直接在内部生成。
造模型只需要给数据，或者用内置的数据位。
ZAI 自研了 ZOpt 优化算法，让训练更快更稳。
ZOpt 包含预热、余弦退火、标签平滑和最优轮次保存。
"""

DATA_CATEGORIES = {
    "zai": BUILTIN_DATA,
    "poem": """春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。
床前明月光，疑是地上霜。举头望明月，低头思故乡。
白日依山尽，黄河入海流。欲穷千里目，更上一层楼。
锄禾日当午，汗滴禾下土。谁知盘中餐，粒粒皆辛苦。
空山新雨后，天气晚来秋。明月松间照，清泉石上流。
""",
    "code": """def add(a, b):
    return a + b

def hello(name):
    print("hello", name)

class Foo:
    def bar(self):
        return 42

for i in range(10):
    print(i)

if x > 0:
    y = x * 2
""",
}


def get_data(data: Optional[str] = None, category: str = "zai") -> Tuple[str, str]:
    """返回 (文本, 来源描述)。不传 data 时用内置数据位。"""
    if data:
        # 只有短、无换行、且真实存在的路径才当作文件；否则一律当文本内容
        looks_like_path = len(data) < 500 and "\n" not in data and "\r" not in data
        if looks_like_path:
            p = Path(data)
            if p.exists() and p.is_file():
                return p.read_text(encoding="utf-8", errors="replace"), f"文件:{p.name}"
        return data, f"直接文本({len(data)}字符)"
    text = DATA_CATEGORIES.get(category, BUILTIN_DATA)
    return text, f"内置数据位:{category}"


# ---------------------------------------------------------------- 训练（ZOpt）
def _split_text(text: str, chunks: int) -> List[str]:
    """按行均衡切分数据为 chunks 份（行不会被截断）。"""
    lines = text.rstrip("\n").split("\n")
    if chunks <= 1 or len(lines) < chunks:
        return [text]
    per = max(1, len(lines) // chunks)
    out = []
    for i in range(chunks):
        seg = lines[i * per: (i + 1) * per] if i < chunks - 1 else lines[i * per:]
        if seg:
            out.append("\n".join(seg))
    return out


def _merge_states(states: List[Dict[str, torch.Tensor]], weights: List[int],
                  strategy: str) -> Dict[str, torch.Tensor]:
    """合并多个模型权重：average 平均 / weighted 样本数加权 / vote 中位数投票。"""
    merged = {}
    for k in states[0].keys():
        ts = torch.stack([s[k].float() for s in states])
        if strategy == "average":
            m = ts.mean(0)
        elif strategy == "weighted":
            w = torch.tensor(weights, dtype=torch.float32)
            w = w / w.sum()
            m = (ts * w.view(-1, *([1] * (ts.dim() - 1)))).sum(0)
        else:  # vote -> 参数级中位数（对离群块鲁棒）
            m = ts.median(0).values
        merged[k] = m.to(states[0][k].dtype)
    return merged


def _train_model(model, samples, loader_factory, epochs, lr, batch_size,
                 ema_decay, log, pad_id, device=None):
    """ZOpt 训练一个模型，返回 (loss_curve, ep_avgs, best_loss, chosen_state)。"""
    device = device or torch.device("cpu")
    loader = loader_factory(samples)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total_steps = max(1, len(loader) * epochs)
    warmup = max(1, int(total_steps * 0.1))

    def lr_at(step):
        if step < warmup:
            return lr * step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    ema = None
    if ema_decay > 0:
        ema = {k: v.detach().clone() for k, v in model.state_dict().items()
               if v.is_floating_point()}

    loss_curve, ep_avgs = [], []
    step, best_loss, best_state = 0, float("inf"), None
    model.train()
    for ep in range(1, epochs + 1):
        ep_loss, ep_n = 0.0, 0
        for batch in loader:
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad()
            x = batch["input_ids"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            _, loss = model(x, y)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            ep_loss += loss.item()
            ep_n += 1
            loss_curve.append((step, ep, round(loss.item(), 4)))
            if ema is not None:
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if k in ema and v.is_floating_point():
                            ema[k].mul_(ema_decay).add_(v.detach(), alpha=1 - ema_decay)
        avg = ep_loss / max(1, ep_n)
        ep_avgs.append(round(avg, 4))
        if avg < best_loss:
            best_loss = avg
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            log(f"epoch {ep}/{epochs}  loss={avg:.4f}  lr={lr_at(step):.2e}")

    if ema is not None:
        chosen_state = {k: ema[k].clone() if k in ema else v
                        for k, v in model.state_dict().items()}
        chosen = "ema"
    else:
        chosen_state = best_state
        chosen = "best_epoch"
    return loss_curve, ep_avgs, best_loss, chosen_state, chosen


def _extend_vocab(model: ZGPT, tk: ForgeTokenizer, added: List[str]):
    """增量学习新字符：扩展 embedding，旧 token 权重保留，新 token 随机初始化。"""
    if not added:
        return
    d = model.cfg.d_model
    new_v = tk.vocab_size
    old_v = new_v - len(added)
    dev = model.tok_emb.weight.device
    new_emb = nn.Embedding(new_v, d).to(dev)
    nn.init.normal_(new_emb.weight, std=0.02)
    with torch.no_grad():
        new_emb.weight[:old_v] = model.tok_emb.weight[:old_v]
    model.tok_emb = new_emb
    model.head = nn.Linear(d, new_v, bias=False).to(dev)
    if model.cfg.tie_embeddings:
        model.head.weight = new_emb.weight
    else:
        with torch.no_grad():
            model.head.weight[:old_v] = model.head.weight[:old_v]
    model.cfg.vocab_size = new_v


def forge(
    data: Optional[str] = None,
    category: str = "zai",
    name: str = "my_ai",
    epochs: int = 30,
    lr: float = 8e-4,
    batch_size: int = 16,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 3,
    max_seq_len: int = 64,
    dropout: float = 0.1,
    label_smoothing: float = 0.05,
    ema_decay: float = 0.0,
    augment: int = 0,
    chunks: int = 1,
    merge_strategy: str = "weighted",
    continue_from: Optional[str] = None,
    out_dir: Optional[str] = None,
    seed: int = 42,
    device: str = "auto",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """从零造一个模型：数据 -> 自研 Transformer -> .zai 模型文件。

    - chunks > 1: 数据按行分块，各块从同一初始化独立训练，再按 merge_strategy 合并
    - continue_from: 加载已有 .zai 增量训练，新字符自动扩展词表
    """
    def log(msg: str):
        if progress_cb:
            try:
                progress_cb(msg)
            except Exception:
                pass

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(max(1, __import__("os").cpu_count() or 4))
    dev = get_device(device)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        # CUDA 上尽量确定性；某些算子无确定性实现会抛错，关闭该选项而非中断训练
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass
    log(f"算力设备: {device_name(dev)}" + ("（未检测到GPU，自动用CPU）" if device == "auto" and dev.type == "cpu" else ""))

    text, source = get_data(data, category)
    if not text or len(text.strip()) == 0:
        raise ValueError("数据为空，无法造模型")

    continued_from_name = None
    vocab_added = 0
    if continue_from:
        model, tk, old_stats = load_bundle(continue_from, device=dev)
        model.to(dev)
        continued_from_name = old_stats.get("name", Path(continue_from).stem)
        cfg = model.cfg
        added = sorted({c for c in set(text) if c not in tk.stoi and c not in SPECIALS})
        vocab_added = len(added)
        if added:
            tk.itos.extend(added)
            tk.stoi = {t: i for i, t in enumerate(tk.itos)}
            _extend_vocab(model, tk, added)
            log(f"增量学习: 扩展词表 +{vocab_added} 新字符")
        old_text = old_stats.get("train_text", "")
        if old_text:
            # 经验回放：混入旧训练数据，防止灾难性遗忘
            text = text.rstrip() + "\n" + old_text
            source += " +旧知识回放"
            log(f"经验回放: 混入旧训练数据 {len(old_text)} 字符，防止遗忘")
        log(f"继续训练: 基于 {continued_from_name}（{model.num_params:,} 参数）")
        raw_text = text  # 记忆混合文本（防多代知识丢失，保存时设上限）
    else:
        raw_text = text

    # 小数据自动增强：重复若干次，让字符级模型充分学习（大数据不重复）
    repetitions = augment if augment > 0 else (10 if len(text) < 3000 else 1)
    if repetitions > 1:
        # 每遍重复打乱行顺序，打破「句末→换行→固定开头」的机械循环
        lines = [ln for ln in text.rstrip().split("\n") if ln.strip()]
        rng = random.Random(seed)
        reps = []
        for _ in range(repetitions):
            order = lines[:]
            rng.shuffle(order)
            reps.append("\n".join(order))
        text = ("\n" * 0).join(reps) + ("\n" if not text.endswith("\n") else "")
        source += f" ×{repetitions}增强(乱序)"
    log(f"数据来自 {source}，共 {len(text)} 字符")

    if not continue_from:
        tk = ForgeTokenizer.from_text(text)
        cfg = ForgeConfig(
            vocab_size=tk.vocab_size, d_model=d_model, n_heads=n_heads,
            n_layers=n_layers, max_seq_len=max_seq_len, dropout=dropout,
        )
        model = ZGPT(cfg, label_smoothing=label_smoothing).to(dev)
        log(f"自研 ZGPT 架构: {cfg.n_layers}层/{cfg.d_model}维/{cfg.n_heads}头, 词表 {cfg.vocab_size}")
        log(f"从随机权重初始化: {model.num_params:,} 参数（无任何预训练底座）")

    n_params = model.num_params
    pad_id = tk.pad_id
    loader_factory = lambda s: DataLoader(
        WindowDataset(s), batch_size=batch_size, shuffle=True,
        collate_fn=lambda b: collate(b, pad_id),
    )

    chunk_texts = _split_text(text, max(1, chunks))
    n_chunks = len(chunk_texts)
    t0 = time.time()
    loss_curve, ep_avgs = [], []

    if n_chunks == 1:
        samples = build_samples(text, tk, cfg.max_seq_len)
        log(f"训练样本 {len(samples)} 条")
        loss_curve, ep_avgs, best_loss, final_state, chosen = _train_model(
            model, samples, loader_factory, epochs, lr, batch_size, ema_decay, log, pad_id, dev)
        model.load_state_dict(final_state)
    else:
        init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        log(f"分块训练: {n_chunks} 块，各自从同一{'初始权重' if not continue_from else '已有权重'}独立训练")
        states, weights, chunk_losses = [], [], []
        for i, ctext in enumerate(chunk_texts):
            model.load_state_dict(init_state)
            samples_i = build_samples(ctext, tk, cfg.max_seq_len)
            log(f"--- 分块 {i+1}/{n_chunks}（{len(samples_i)} 样本）---")
            curve_i, avgs_i, best_i, state_i, chosen_i = _train_model(
                model, samples_i, loader_factory, epochs, lr, batch_size, ema_decay, log, pad_id, dev)
            states.append(state_i)
            weights.append(max(1, len(samples_i)))
            chunk_losses.append(round(best_i, 4))
            loss_curve.extend(curve_i)
            ep_avgs.extend(avgs_i)
        log(f"合并策略: {merge_strategy}（块 loss: {chunk_losses}）")
        merged = _merge_states(states, weights, merge_strategy)
        model.load_state_dict(merged)
        best_loss = min(chunk_losses)
        chosen = f"merged_{merge_strategy}"

    root = Path(__file__).resolve().parent.parent
    out = Path(out_dir or (root / "models" / "forged" / f"{name}.zai"))
    out.parent.mkdir(parents=True, exist_ok=True)
    all_samples = build_samples(text, tk, cfg.max_seq_len)
    stats = {
        "name": name,
        "source": source,
        "augment_repeats": repetitions,
        "algorithm": "ZOpt",
        "architecture": "ZGPT (from scratch)",
        "continued_from": continued_from_name,
        "vocab_added": vocab_added,
        "chunks": n_chunks,
        "merge_strategy": merge_strategy if n_chunks > 1 else None,
        "model_chosen": chosen,
        "params": n_params,
        "vocab_size": cfg.vocab_size,
        "chars": len(text),
        "samples": len(all_samples),
        "epochs": epochs,
        "steps": len(loss_curve),
        "first_avg": ep_avgs[0] if ep_avgs else None,
        "last_avg": ep_avgs[-1] if ep_avgs else None,
        "best_avg": round(best_loss, 4),
        "loss_curve": loss_curve,
        "epoch_avgs": ep_avgs,
        "seconds": round(time.time() - t0, 1),
        "device": device_name(dev),
        "config": cfg.to_dict(),
        "train_text": raw_text[:100000],  # 供后续增量训练做经验回放
    }
    save_bundle(out, model, tk, stats)
    log(f"✓ 模型已造好并保存: {out.name}  ({out.stat().st_size / 1048576:.1f} MB)")
    return stats


# ---------------------------------------------------------------- 存取
def save_bundle(path, model: ZGPT, tk: ForgeTokenizer, stats: Dict[str, Any]):
    # 统一以 CPU 权重保存，保证 .zai 文件在 CPU/GPU 机器上都能加载
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({
        "format": "zai-forge-v1",
        "config": model.cfg.to_dict(),
        "tokenizer": tk.to_dict(),
        "state_dict": state,
        "stats": stats,
    }, str(path))


def load_bundle(path, device=None) -> Tuple[ZGPT, ForgeTokenizer, Dict[str, Any]]:
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if obj.get("format") != "zai-forge-v1":
        raise ValueError("不是有效的 ZAI .zai 模型文件")
    cfg = ForgeConfig.from_dict(obj["config"])
    tk = ForgeTokenizer.from_dict(obj["tokenizer"])
    model = ZGPT(cfg)
    model.load_state_dict(obj["state_dict"])
    dev = device or get_device("auto")
    model.to(dev)
    model.eval()
    return model, tk, obj.get("stats", {})


class ZForgeModel:
    """自造模型的便捷封装：加载一次，多次生成。"""

    def __init__(self, path, device: str = "auto"):
        self.path = str(path)
        self.device = get_device(device)
        self.model, self.tk, self.stats = load_bundle(path, device=self.device)

    @classmethod
    def latest(cls, models_dir=None, device="auto") -> "ZForgeModel":
        root = Path(__file__).resolve().parent.parent
        d = Path(models_dir or (root / "models" / "forged"))
        files = sorted(d.glob("*.zai"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            raise FileNotFoundError("没有找到自造模型，请先运行 forge")
        return cls(files[0], device=device)

    def generate(self, prompt: str = "", max_new: int = 80, temperature: float = 0.8,
                 top_k: int = 40, seed: Optional[int] = None,
                 repetition_penalty: float = 1.3, top_p: float = 0.9,
                 no_repeat_ngram: int = 0) -> str:
        if seed is not None:
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
        ids = self.tk.encode(prompt, add_bos=True, add_eos=False) if prompt else [self.tk.bos_id]
        x = torch.tensor([ids], device=self.device)
        out = self.model.generate(
            x, max_new, temperature, top_k, self.tk.eos_id,
            repetition_penalty=repetition_penalty, top_p=top_p,
            no_repeat_ngram=no_repeat_ngram,
        )
        return self.tk.decode(out[0].tolist(), skip_special=True)

    def info(self) -> Dict[str, Any]:
        st = self.stats
        return {
            "format": "zai-forge-v1",
            "name": st.get("name"),
            "algorithm": st.get("algorithm"),
            "architecture": st.get("architecture"),
            "config": self.model.cfg.to_dict(),
            "params": self.model.num_params,
            "vocab_size": self.tk.vocab_size,
            "device": device_name(self.device),
            "training": {k: st.get(k) for k in
                         ("source", "chars", "samples", "epochs", "steps",
                          "first_avg", "best_avg", "last_avg", "seconds")},
            "special_tokens": {t: self.tk.stoi[t] for t in SPECIALS},
        }


def model_info(path) -> Dict[str, Any]:
    """反编译式查看模型内部结构。"""
    return ZForgeModel(path).info()
