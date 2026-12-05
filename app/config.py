"""全局配置与路径管理。"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
SESSION_DIR = BASE_DIR / "sessions"
EXPORT_DIR = BASE_DIR / "exports"

for d in (SESSION_DIR, EXPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# 训练模式
MODE_STAT = "statistical"   # 统计提取
MODE_MODEL = "model"        # 轻量模型训练
MODE_RULE = "rule"          # 规则推理

# 合并策略
MERGE_AVG = "average"       # 平均
MERGE_WEIGHTED = "weighted" # 加权
MERGE_VOTE = "vote"         # 投票

DEFAULT_PARAMS = {
    "chunk_count": 4,          # 分块数量
    "no_repeat_ngram": 2,      # 不可重复 n-gram 大小 (0=关闭)
    "repetition_penalty": 1.2, # 重复惩罚系数 (>1 惩罚, =1 关闭)
    "temperature": 1.0,        # 生成温度
    "merge_strategy": MERGE_WEIGHTED,
    "train_epochs": 5,         # 模型训练轮数
}

MAX_SESSIONS = 20

# 预设目录
PRESET_DIR = BASE_DIR / "presets"
PRESET_DIR.mkdir(parents=True, exist_ok=True)

# 训练模式展示信息（GUI/CLI 共用）
MODE_INFO = {
    MODE_STAT: {"name": "统计提取", "desc": "频率 / 权重 / 惩罚系数，纯算法快速"},
    MODE_MODEL: {"name": "模型训练", "desc": "numpy 共现嵌入，产出可合并向量（无 torch 依赖）"},
    MODE_RULE: {"name": "规则推理", "desc": "确定性规则，稀有度 + 新鲜度加权"},
}
