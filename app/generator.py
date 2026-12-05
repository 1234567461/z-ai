"""基于合并参数生成结果：支持重复惩罚、不可重复 n-gram、温度采样。"""
import random
from typing import List, Dict, Any

import numpy as np


def _build_weights(merged: Dict[str, Any]) -> Dict[str, float]:
    kind = merged.get("kind")
    if kind == "statistical":
        return merged.get("probs", {})
    if kind == "rule":
        return merged.get("score", {})
    if kind == "model":
        emb = merged.get("embedding", {})
        return {t: float(np.linalg.norm(v)) for t, v in emb.items()}
    return {}


def generate(
    merged: Dict[str, Any],
    n: int,
    params: Dict[str, Any],
    seed: int = None,
) -> List[str]:
    """生成 n 个 token。"""
    rng = random.Random(seed)
    base_w = _build_weights(merged)
    if not base_w:
        return []

    vocab = list(base_w.keys())
    penalty = float(params.get("repetition_penalty", 1.0))
    no_repeat = int(params.get("no_repeat_ngram", 0))
    temp = float(params.get("temperature", 1.0)) or 1.0

    result: List[str] = []
    hist: Dict[str, int] = {}

    for _ in range(n):
        weights = []
        for t in vocab:
            w = base_w[t]
            # 重复惩罚
            if penalty > 0 and hist.get(t, 0) > 0:
                w = w / (penalty ** hist[t])
            # 不可重复 n-gram：候选 token 与最近 (n-1) 个组成的 n-gram 是否已在历史出现
            if no_repeat > 0 and no_repeat > 1 and len(result) >= no_repeat - 1:
                suffix = tuple(result[-(no_repeat - 1):])
                candidate = suffix + (t,)
                seen = any(
                    tuple(result[i:i + no_repeat]) == candidate
                    for i in range(len(result) - no_repeat + 1)
                )
                if seen:
                    w = 0.0
            weights.append(max(w, 0.0))

        total = sum(weights)
        if total <= 0:
            weights = [1.0] * len(vocab)
            total = float(len(vocab))
        if temp != 1.0:
            weights = [w ** (1.0 / temp) for w in weights]
            total = sum(weights) or 1
        probs = [w / total for w in weights]
        pick = rng.choices(vocab, weights=probs, k=1)[0]
        result.append(pick)
        hist[pick] = hist.get(pick, 0) + 1

    return result
