#!/usr/bin/env python3
"""ZAI 自检：一键验证安装与核心功能。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.selfcheck import run_checks, summary


def main():
    print("=" * 52)
    print("  ZAI 自检")
    print("=" * 52)
    results = run_checks()
    for name, ok, note in results:
        mark = "✓" if ok else "✗"
        print(f"  {mark} {name:16} {note}")
    s = summary()
    print("=" * 52)
    print(f"  结果: {s['passed']}/{s['total']} 通过")
    print("=" * 52)
    return 0 if s["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
