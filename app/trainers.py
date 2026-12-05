"""三种训练器：统计提取 / 轻量模型训练 / 规则推理。

每个训练器对"一块数据"训练，产出一组"参数片段"(dict)，
后续由 merger 合并成完整参数。
"""
import math
from collections import Counter
from typing import List, Dict, Any

import numpy as np


def _token_freq(tokens: List[str]) -> Counter:
    return Counter(tokens)


# ---------------- 统计提取 ----------------
def train_statistical(tokens: List[str], params: Dict[str, Any]) -> Dict[str, Any]:
    """统计模式：频率、概率分布、n-gram 共现、可惩罚权重。"""
    freq = _token_freq(tokens)
    total = sum(freq.values())
    vocab = list(freq.keys())

    # 概率分布
    probs = {t: c / total for t, c in freq.items()} if total else {}

    # bigram 共现
    ngram = params.get("no_repeat_ngram", 2)
    bigram: Dict[str, Counter] = {}
    for i in range(len(tokens) - 1):
        a, b = tokens[i], tokens[i + 1]
        bigram.setdefault(a, Counter())[b] += 1
    bigram_top = {a: c.most_common(5) for a, c in bigram.items()}

    return {
        "kind": "statistical",
        "sample_count": total,
        "freq": dict(freq),
        "probs": probs,
        "bigram": bigram_top,
        "ngram_size": ngram,
        "vocab": vocab,
    }


# ---------------- 轻量模型训练 ----------------
def train_model(tokens: List[str], params: Dict[str, Any]) -> Dict[str, Any]:
    """模型模式：纯 numpy 实现的共现嵌入模型（Skip-gram 风格）。

    无需 torch，全平台可用，打包体积更小。用相邻共现构造目标矩阵，
    梯度下降学习每个 token 的嵌入向量，合并时按维度加权平均。
    """
    epochs = int(params.get("train_epochs", 5))
    vocab = sorted(set(tokens))
    if not vocab:
        return {"kind": "model", "sample_count": 0, "vocab": [], "embedding": {}}
    idx = {t: i for i, t in enumerate(vocab)}
    n = len(vocab)
    emb_dim = min(24, max(6, n // 2 or 6))

    # 共现矩阵：co[i,j] = token_i 后面跟 token_j 的次数
    co = np.zeros((n, n), dtype=np.float64)
    for i in range(len(tokens) - 1):
        a, b = idx.get(tokens[i]), idx.get(tokens[i + 1])
        if a is not None and b is not None:
            co[a, b] += 1

    # 初始化嵌入（小随机值保证可复现）
    rng = np.random.default_rng(12345)
    W = rng.normal(0, 0.1, (n, emb_dim))
    lr = 0.1
    loss = 0.0
    for _ in range(max(1, epochs)):
        grad = np.zeros_like(W)
        for i in range(n):
            for j in range(n):
                if co[i, j] == 0:
                    continue
                # 目标：让 W[i] 与 co 加权上下文之和接近
                ctx = co[i] @ W  # 加权上下文向量
                diff = ctx - W[i]
                grad[i] -= 2 * diff
                grad += 2 * np.outer(co[i], diff)
        W += lr * (grad / max(1, n))
        W -= lr * 0.001 * W  # L2
        loss = float(((co - W @ W.T) ** 2).sum())

    # 归一化便于合并
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    norms[norms == 0] = 1
    W = W / norms
    embedding = {t: W[idx[t]].round(6).tolist() for t in vocab}
    return {
        "kind": "model",
        "sample_count": len(tokens),
        "vocab": vocab,
        "embedding": embedding,
        "emb_dim": emb_dim,
        "final_loss": round(loss, 6),
    }


# ---------------- 规则推理 ----------------
def train_rule(tokens: List[str], params: Dict[str, Any]) -> Dict[str, Any]:
    """规则模式：按位置/新鲜度/稀有度推导权重，完全确定性。"""
    freq = _token_freq(tokens)
    total = len(tokens)
    n = len(freq)
    vocab = list(freq.keys())

    # 稀有度权重：出现越少权重越高（逆文档频率思路）
    idf = {t: math.log((1 + total) / (1 + c)) + 1 for t, c in freq.items()}

    # 位置新鲜度：越靠后权重越高
    last_seen = {}
    for i, t in enumerate(tokens):
        last_seen[t] = i
    recency = {
        t: (last_seen[t] + 1) / total for t in vocab
    } if total else {}

    # 综合规则分
    score = {
        t: idf[t] * (0.5 + 0.5 * recency.get(t, 0)) for t in vocab
    }
    max_s = max(score.values()) if score else 1
    score = {t: s / max_s for t, s in score.items()} if max_s else score

    return {
        "kind": "rule",
        "sample_count": total,
        "vocab": vocab,
        "idf": idf,
        "recency": recency,
        "score": score,
    }


TRAINERS = {
    "statistical": train_statistical,
    "model": train_model,
    "rule": train_rule,
}
