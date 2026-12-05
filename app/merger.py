"""参数合并：把多个分块训练出的参数片段合并成一套完整参数。

三种策略：
  - weighted  加权合并：按样本量加权（默认）
  - average   平均合并：每块等权
  - vote      Borda 投票：按"在多少块中排名靠前"计分，突出跨块一致性
"""
from collections import Counter
from typing import List, Dict, Any

import numpy as np

try:
    from .config import MERGE_AVG, MERGE_WEIGHTED, MERGE_VOTE
except ImportError:
    from config import MERGE_AVG, MERGE_WEIGHTED, MERGE_VOTE


def merge_fragments(fragments: List[Dict[str, Any]], strategy: str) -> Dict[str, Any]:
    """根据片段 kind 选择对应合并逻辑。"""
    if not fragments:
        return {"kind": "empty"}
    kind = fragments[0].get("kind")
    if kind == "statistical":
        return _merge_statistical(fragments, strategy)
    if kind == "model":
        return _merge_model(fragments, strategy)
    if kind == "rule":
        return _merge_rule(fragments, strategy)
    return {"kind": "unknown", "fragment_count": len(fragments)}


def _weights(fragments: List[Dict[str, Any]], strategy: str) -> List[float]:
    if strategy == MERGE_AVG:
        return [1.0] * len(fragments)
    if strategy == MERGE_VOTE:
        # 投票模式下每块权重相等（计分逻辑在各 _merge_* 中按排名处理）
        return [1.0] * len(fragments)
    counts = [f.get("sample_count", 1) for f in fragments]
    total = sum(counts) or 1
    return [c / total for c in counts]


def _borda_scores(fragments: List[Dict[str, Any]], key: str) -> Dict[str, float]:
    """Borda 计分：每个片段内按 value 排名，第1名得 N 分，末名得 1 分。

    反映 token 在多少个分块中稳定地排在前面，抑制单块偶发高频。
    """
    scores: Dict[str, float] = {}
    for f in fragments:
        items = f.get(key, {})
        if not items:
            continue
        ranked = sorted(items.items(), key=lambda kv: -kv[1])
        n = len(ranked)
        for rank, (token, _) in enumerate(ranked):
            scores[token] = scores.get(token, 0.0) + (n - rank)
    return scores


def _merge_statistical(fragments, strategy) -> Dict[str, Any]:
    total = sum(f.get("sample_count", 0) for f in fragments)
    bigram: Dict[str, Counter] = {}

    if strategy == MERGE_VOTE:
        # 投票：用 Borda 分数作为权重，而非原始频次
        freq = {t: round(v, 4) for t, v in _borda_scores(fragments, "freq").items()}
        # bigram 仍按出现块数投票
        vote_bg: Dict[str, Counter] = {}
        for f in fragments:
            for a, pairs in f.get("bigram", {}).items():
                for b, _ in pairs:
                    vote_bg.setdefault(a, Counter())[b] += 1
        bigram = vote_bg
    else:
        w = _weights(fragments, strategy)
        freq_c: Counter = Counter()
        for f, wi in zip(fragments, w):
            for t, c in f.get("freq", {}).items():
                freq_c[t] += c * wi
            for a, pairs in f.get("bigram", {}).items():
                for b, c in pairs:
                    bigram.setdefault(a, Counter())[b] += c * wi
        freq = {t: round(c, 4) for t, c in freq_c.items()}

    s = sum(freq.values()) or 1
    probs = {t: round(c / s, 6) for t, c in freq.items()}
    return {
        "kind": "statistical", "strategy": strategy,
        "fragment_count": len(fragments), "sample_count": total,
        "freq": freq, "probs": probs,
        "bigram": {a: c.most_common(5) for a, c in bigram.items()},
        "vocab": list(freq.keys()),
    }


def _merge_model(fragments, strategy) -> Dict[str, Any]:
    vocab = sorted(set().union(*[set(f.get("vocab", [])) for f in fragments]))
    emb_dim = fragments[0].get("emb_dim", 8)
    acc = {t: np.zeros(emb_dim) for t in vocab}
    wsum = {t: 0.0 for t in vocab}

    if strategy == MERGE_VOTE:
        # 投票：每块的排名分作为该块嵌入的权重
        for f in fragments:
            emb = f.get("embedding", {})
            if not emb:
                continue
            ranked = sorted(emb.items(), key=lambda kv: -float(np.linalg.norm(kv[1])))
            n = len(ranked)
            for rank, (t, vec) in enumerate(ranked):
                pts = n - rank
                acc[t] += np.array(vec) * pts
                wsum[t] += pts
    else:
        w = _weights(fragments, strategy)
        for f, wi in zip(fragments, w):
            for t, vec in f.get("embedding", {}).items():
                acc[t] += np.array(vec) * wi
                wsum[t] += wi

    embedding = {}
    for t in vocab:
        v = acc[t] / (wsum[t] or 1)
        norm = np.linalg.norm(v)
        embedding[t] = (v / norm if norm else v).round(6).tolist()
    return {
        "kind": "model", "strategy": strategy,
        "fragment_count": len(fragments),
        "sample_count": sum(f.get("sample_count", 0) for f in fragments),
        "vocab": vocab, "embedding": embedding, "emb_dim": emb_dim,
    }


def _merge_rule(fragments, strategy) -> Dict[str, Any]:
    if strategy == MERGE_VOTE:
        raw = _borda_scores(fragments, "score")
    else:
        w = _weights(fragments, strategy)
        raw: Dict[str, float] = {}
        for f, wi in zip(fragments, w):
            for t, s in f.get("score", {}).items():
                raw[t] = raw.get(t, 0.0) + s * wi
    max_s = max(raw.values()) if raw else 1
    score = {t: round(v / max_s, 6) for t, v in raw.items()} if max_s else raw
    return {
        "kind": "rule", "strategy": strategy,
        "fragment_count": len(fragments),
        "sample_count": sum(f.get("sample_count", 0) for f in fragments),
        "vocab": list(score.keys()), "score": score,
    }
