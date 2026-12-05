#!/usr/bin/env python3
"""把 ZAI 清洁源码推送到公开仓库 z-ai（GitHub）。

用法:
  export GITHUB_TOKEN=ghp_xxx          # 需 repo 权限（含创建仓库权限）
  python push_to_github.py

只推送文本文件（源码/文档/构建脚本）；大文件产物、模型权重由 .gitignore 排除。
使用 GitHub REST API，requests 实现，幂等（文件存在则更新）。
"""
import os
import sys
import base64
import socket
import requests
from pathlib import Path

# 部分环境 DNS 把 GitHub 域名污染到不可达 IP，锁定官方 IP 保证可推送。
_GH_DNS = {"api.github.com": "140.82.112.6"}
_orig_getaddrinfo = socket.getaddrinfo


def _patched_getaddrinfo(host, port, *args, **kwargs):
    if host in _GH_DNS:
        return _orig_getaddrinfo(_GH_DNS[host], port, *args, **kwargs)
    return _orig_getaddrinfo(host, port, *args, **kwargs)


socket.getaddrinfo = _patched_getaddrinfo

ROOT = Path(__file__).resolve().parent
OWNER = os.environ.get("GITHUB_OWNER", "1234567461")
REPO = "z-ai"
TOKEN = os.environ.get("GITHUB_TOKEN", "")
API = "https://api.github.com"

# 要推送的清洁源码文件（相对路径）
FILES = [
    "README.md", "LICENSE", ".gitignore", "requirements.txt",
    "zai_main.py", "zai_cli.py", "zai_desktop.py", "zai_mobile.py", "zai_selftest.py",
    "make_dataset.py", "make_icon.py",
    "build_unified.sh", "build_desktop.py", "build_full.py",
    "build_android.sh", "build_deb.sh", "build_wine_exe.sh", "build_ios.md",
    "app/__init__.py", "app/config.py", "app/data_loader.py", "app/generator.py",
    "app/analytics.py", "app/presets.py", "app/selfcheck.py", "app/session.py",
    "app/trainers.py", "app/merger.py", "app/llm_trainer.py", "app/gguf_exporter.py",
    "app/zforge.py",
    "datasets/zai_finetune.jsonl",
]


def headers():
    return {"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json"}


def ensure_repo():
    r = requests.get(f"{API}/repos/{OWNER}/{REPO}", headers=headers())
    if r.status_code == 200:
        print(f"✓ 仓库已存在: {r.json()['html_url']}")
        return True
    r = requests.post(f"{API}/user/repos", headers=headers(), json={
        "name": REPO,
        "description": "ZAI - 从零造模型的定制化 AI 工具：真原生 GUI/CLI 双端，分块训练·权重合并·ZForge 自研 Transformer，GPU/CPU 自适应，不依赖预训练底座",
        "private": False,
        "auto_init": True,
    })
    if r.status_code in (201, 422):  # 422=已存在
        print(f"✓ 仓库就绪: https://github.com/{OWNER}/{REPO}")
        return True
    print(f"✗ 创建仓库失败 {r.status_code}: {r.text[:300]}")
    return False


def sha_of(path):
    r = requests.get(f"{API}/repos/{OWNER}/{REPO}/contents/{path}", headers=headers())
    if r.status_code == 200:
        return r.json().get("sha")
    return None


def push_file(rel):
    p = ROOT / rel
    if not p.exists():
        print(f"  - 跳过（不存在）: {rel}")
        return True
    content = base64.b64encode(p.read_bytes()).decode("ascii")
    payload = {
        "message": f"chore: sync {rel}",
        "content": content,
        "branch": "main",
    }
    sha = sha_of(rel)
    if sha:
        payload["sha"] = sha
    r = requests.put(f"{API}/repos/{OWNER}/{REPO}/contents/{rel}",
                     headers=headers(), json=payload)
    if r.status_code in (200, 201):
        print(f"  ✓ {rel}")
        return True
    print(f"  ✗ {rel}: {r.status_code} {r.text[:200]}")
    return False


def main():
    if not TOKEN:
        print("✗ 请先设置 GITHUB_TOKEN 环境变量（需 repo 权限）")
        sys.exit(1)
    if not ensure_repo():
        sys.exit(1)
    print(f"推送 {len(FILES)} 个源码文件...")
    ok = sum(1 for f in FILES if push_file(f))
    print(f"\n结果: {ok}/{len(FILES)} 成功")
    print(f"仓库: https://github.com/{OWNER}/{REPO}")
    sys.exit(0 if ok == len(FILES) else 1)


if __name__ == "__main__":
    main()
