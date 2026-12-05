"""数据加载：支持数字/文本列表、CSV、JSON、任意文本。"""
import json
import re
import csv
import io
from typing import List, Dict, Any


def detect_format(filename: str, content: str) -> str:
    """根据文件名和内容推断数据格式。"""
    name = filename.lower()
    if name.endswith(".csv"):
        return "csv"
    if name.endswith(".json"):
        return "json"
    if name.endswith((".txt", ".log", ".md")):
        return "text"
    # 内容探测
    stripped = content.strip()
    if stripped.startswith(("[", "{")):
        return "json"
    if "," in stripped and "\n" in stripped:
        return "csv"
    return "text"


def _flatten_tokens(value: Any) -> List[str]:
    """把嵌套结构摊平成 token 字符串列表。"""
    tokens = []
    if isinstance(value, dict):
        for v in value.values():
            tokens.extend(_flatten_tokens(v))
    elif isinstance(value, (list, tuple)):
        for v in value:
            tokens.extend(_flatten_tokens(v))
    else:
        tokens.append(str(value))
    return tokens


class DataLoadError(ValueError):
    """数据加载错误（格式非法或内容为空）。"""


def load_data(content: str, fmt: str) -> Dict[str, Any]:
    """
    解析数据，返回:
      - tokens: 一维 token 列表
      - records: 原始记录(结构化)
      - meta: 统计信息
    """
    if not content or not content.strip():
        raise DataLoadError("数据内容为空")
    fmt = fmt or "text"
    tokens: List[str] = []
    records: Any = None

    if fmt == "json":
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise DataLoadError(f"JSON 格式错误: {e.msg}（第{e.lineno}行第{e.colno}列）")
        records = data
        tokens = _flatten_tokens(data)

    elif fmt == "csv":
        reader = csv.reader(io.StringIO(content))
        rows = [row for row in reader if any(c.strip() for c in row)]
        records = rows
        tokens = [cell.strip() for row in rows for cell in row if cell.strip()]

    elif fmt == "list":
        # 逗号/空格/换行分隔的数字或文本
        parts = re.split(r"[\s,，;；]+", content.strip())
        tokens = [p for p in parts if p]
        records = tokens

    else:  # text - 任意文本
        tokens = re.findall(r"\b[\w\u4e00-\u9fff]+\b", content)
        records = content

    # 过滤空 token
    tokens = [t for t in tokens if t != ""]
    if not tokens:
        raise DataLoadError(f"未能从数据中提取任何有效 token（格式: {fmt}）")
    return {
        "tokens": tokens,
        "records": records,
        "meta": {
            "format": fmt,
            "token_count": len(tokens),
            "unique_count": len(set(tokens)),
        },
    }


def split_chunks(tokens: List[str], chunk_count: int) -> List[List[str]]:
    """把 token 序列切成 N 块（尽量均匀）。"""
    if chunk_count < 1:
        chunk_count = 1
    n = len(tokens)
    chunk_count = min(chunk_count, n) if n > 0 else 1
    size = n // chunk_count
    remainder = n % chunk_count
    chunks = []
    idx = 0
    for i in range(chunk_count):
        take = size + (1 if i < remainder else 0)
        chunks.append(tokens[idx:idx + take])
        idx += take
    return [c for c in chunks if c]
