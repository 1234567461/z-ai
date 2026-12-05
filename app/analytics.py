"""分析模块：训练质量指标 + 可视化数据。"""
import math
from collections import Counter
from typing import Dict, Any, List


def analyze(merged: Dict[str, Any], tokens: List[str] = None) -> Dict[str, Any]:
    """计算合并参数的质量指标。"""
    kind = merged.get("kind", "")
    vocab = merged.get("vocab", [])
    result = {
        "kind": kind,
        "vocab_size": len(vocab),
        "fragment_count": merged.get("fragment_count", 0),
        "sample_count": merged.get("sample_count", 0),
    }

    if kind == "statistical":
        probs = merged.get("probs", {})
        result["entropy"] = round(_entropy(list(probs.values())), 4)
        result["max_prob"] = round(max(probs.values()), 4) if probs else 0
        result["min_prob"] = round(min(probs.values()), 4) if probs else 0
        top = sorted(probs.items(), key=lambda x: -x[1])[:5]
        result["top_tokens"] = [{"token": t, "prob": round(p, 4)} for t, p in top]
        result["bigram_count"] = len(merged.get("bigram", {}))
    elif kind == "rule":
        score = merged.get("score", {})
        result["score_range"] = [
            round(min(score.values()), 4),
            round(max(score.values()), 4),
        ] if score else [0, 0]
        top = sorted(score.items(), key=lambda x: -x[1])[:5]
        result["top_tokens"] = [{"token": t, "score": round(s, 4)} for t, s in top]
    elif kind == "model":
        emb = merged.get("embedding", {})
        norms = [math.sqrt(sum(v * v for v in vec)) for vec in emb.values()]
        result["embedding_dim"] = merged.get("emb_dim", 0)
        result["avg_norm"] = round(sum(norms) / len(norms), 4) if norms else 0
        result["final_loss"] = merged.get("final_loss")

    if tokens:
        freq = Counter(tokens)
        result["token_diversity"] = round(len(freq) / len(tokens), 4) if tokens else 0
        result["top_frequency"] = freq.most_common(3)
    return result


def _entropy(probs: List[float]) -> float:
    """香农熵（bits）。"""
    h = 0.0
    for p in probs:
        if p > 0:
            h -= p * math.log2(p)
    return h


def distribution_data(merged: Dict[str, Any], top_n: int = 30) -> List[Dict[str, Any]]:
    """生成可视化分布数据（供 GUI 绘图）。"""
    kind = merged.get("kind")
    if kind == "statistical":
        data = merged.get("probs", {})
    elif kind == "rule":
        data = merged.get("score", {})
    elif kind == "model":
        data = {t: math.sqrt(sum(v * v for v in vec)) for t, vec in merged.get("embedding", {}).items()}
    else:
        return []
    items = sorted(data.items(), key=lambda x: -x[1])[:top_n]
    return [{"label": str(k), "value": round(float(v), 6)} for k, v in items]
