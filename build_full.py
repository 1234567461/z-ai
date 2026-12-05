#!/usr/bin/env python3
"""完整版打包：把训练引擎（PyTorch CPU）一起打进去，打包版可直接「造模型」。

与 build_desktop.py（轻量版，不含 torch）的区别：
  - 轻量版：体积 20~65MB，造模型功能优雅降级（提示用源码运行）
  - 完整版：体积 ~400MB，双击即可从零造模型、增量训练、生成，无需 Python 环境

用法:
  python build_full.py                # 打包完整版 CLI + GUI（onedir）
  python build_full.py --cli-only     # 只打包 CLI
  python build_full.py --gui-only     # 只打包 GUI

前置: 系统 Python(3.12) 需装 CPU 版 torch:
  pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu
"""
import sys
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"


def find_python():
    """优先选带 torch 的系统 Python。"""
    for cand in (sys.executable, "/usr/bin/python3", "/usr/local/bin/python3"):
        if not Path(cand).exists():
            continue
        chk = subprocess.run([cand, "-c", "import torch, PyInstaller, numpy"],
                             capture_output=True)
        if chk.returncode == 0:
            ver = subprocess.run([cand, "-c", "import torch; print(torch.__version__)"],
                                 capture_output=True, text=True).stdout.strip()
            print(f"使用带训练引擎的 Python: {cand} (torch {ver})")
            return cand
    print("✗ 未找到带 torch 的 Python。请先安装 CPU 版 torch（见本文件顶部说明）")
    sys.exit(1)


def sep():
    return ";" if platform.system() == "Windows" else ":"


def build(python, target, name, extra_excludes=()):
    cmd = [
        python, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
        "--name", name,
        "--add-data", f"{ROOT / 'app'}{sep()}app",
        "--add-data", f"{ROOT / 'assets'}{sep()}assets",
        "--collect-submodules", "torch",
        "--exclude-module", "matplotlib",
        "--exclude-module", "nvidia",
        "--exclude-module", "triton",
        "--exclude-module", "cuda",
        "--exclude-module", "transformers",
        "--exclude-module", "pyarrow",
        "--exclude-module", "PyQt5" if target == "zai_cli.py" else "pytest",
    ]
    for m in extra_excludes:
        cmd += ["--exclude-module", m]
    cmd.append(str(ROOT / target))
    print(f"\n打包 {name}: " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
    exe = DIST / name / (name + (".exe" if platform.system() == "Windows" else ""))
    print(f"✓ 完成: {exe}")


def main():
    cli_only = "--cli-only" in sys.argv
    gui_only = "--gui-only" in sys.argv
    python = find_python()
    if not gui_only:
        build(python, "zai_cli.py", "zai-cli-full",
              extra_excludes=("pandas", "scipy", "IPython"))
    if not cli_only:
        build(python, "zai_desktop.py", "ZAI-Full")
    print("\n全部完成。完整版位置:")
    print(f"  CLI: {DIST / 'zai-cli-full' / 'zai-cli-full'}")
    print(f"  GUI: {DIST / 'ZAI-Full' / 'ZAI-Full'}")


if __name__ == "__main__":
    main()
