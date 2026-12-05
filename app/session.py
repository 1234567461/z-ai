"""会话管理：每个训练任务一个 session，含临时文件，销毁时彻底清理。"""
import json
import shutil
import threading
import uuid
from pathlib import Path
from typing import Dict, Any, Optional

try:
    from .config import SESSION_DIR, EXPORT_DIR, MAX_SESSIONS
except ImportError:
    from config import SESSION_DIR, EXPORT_DIR, MAX_SESSIONS

_lock = threading.Lock()
_sessions: Dict[str, Dict[str, Any]] = {}


def create_session() -> str:
    with _lock:
        # 超限清理最早的
        if len(_sessions) >= MAX_SESSIONS:
            oldest = min(_sessions, key=lambda k: _sessions[k].get("created", 0))
            destroy_session(oldest)
        sid = uuid.uuid4().hex[:12]
        path = SESSION_DIR / sid
        path.mkdir(parents=True, exist_ok=True)
        import time
        _sessions[sid] = {
            "id": sid,
            "path": str(path),
            "created": time.time(),
            "status": "idle",
            "progress": 0,
            "message": "",
            "chunks": [],
            "merged": None,
            "meta": {},
        }
        return sid


def get_session(sid: str) -> Optional[Dict[str, Any]]:
    return _sessions.get(sid)


def update_session(sid: str, **kwargs) -> None:
    s = _sessions.get(sid)
    if s:
        with _lock:
            s.update(kwargs)


def append_chunk(sid: str, fragment: Dict[str, Any]) -> None:
    s = _sessions.get(sid)
    if not s:
        return
    with _lock:
        s["chunks"].append(fragment)
        # 落盘一份，便于销毁核验
        path = Path(s["path"]) / f"chunk_{len(s['chunks'])}.json"
        path.write_text(json.dumps(fragment, ensure_ascii=False), encoding="utf-8")


def save_merged(sid: str, merged: Dict[str, Any]) -> None:
    s = _sessions.get(sid)
    if not s:
        return
    with _lock:
        s["merged"] = merged
        path = Path(s["path"]) / "merged.json"
        path.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")


def list_sessions() -> list:
    return [
        {
            "id": s["id"],
            "status": s["status"],
            "progress": s["progress"],
            "message": s["message"],
            "created": s["created"],
        }
        for s in _sessions.values()
    ]


def destroy_session(sid: str) -> bool:
    """销毁会话：删除临时目录与内存引用。"""
    s = _sessions.pop(sid, None)
    if not s:
        return False
    path = Path(s["path"])
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    return True


def purge_all() -> int:
    with _lock:
        ids = list(_sessions.keys())
    for sid in ids:
        destroy_session(sid)
    return len(ids)
