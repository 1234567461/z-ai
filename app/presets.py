"""参数预设管理：保存/加载/删除命名预设。"""
import json
from pathlib import Path
from typing import Dict, Any, List

try:
    from .config import PRESET_DIR
except ImportError:
    from config import PRESET_DIR


def list_presets() -> List[str]:
    return sorted(p.stem for p in PRESET_DIR.glob("*.json"))


def save_preset(name: str, data: Dict[str, Any]) -> bool:
    """保存预设。name 做基本安全过滤。"""
    safe = "".join(c for c in name if c.isalnum() or c in "-_") or "preset"
    path = PRESET_DIR / f"{safe}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return True


def load_preset(name: str) -> Dict[str, Any]:
    safe = "".join(c for c in name if c.isalnum() or c in "-_") or "preset"
    path = PRESET_DIR / f"{safe}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def delete_preset(name: str) -> bool:
    safe = "".join(c for c in name if c.isalnum() or c in "-_") or "preset"
    path = PRESET_DIR / f"{safe}.json"
    if path.exists():
        path.unlink()
        return True
    return False
