#!/usr/bin/env python3
"""跨平台桌面打包：用 PyInstaller 生成各平台原生可执行文件。

用法:
  python build_desktop.py            # 打包当前平台
  python build_desktop.py --clean    # 清理构建缓存
"""
import sys
import shutil
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
BUILD = ROOT / "build"


def main():
    clean = "--clean" in sys.argv
    if clean:
        for d in (DIST, BUILD):
            if d.exists(): shutil.rmtree(d)
        print("已清理构建缓存"); return

    try:
        import PyInstaller
    except ImportError:
        print("请先安装: pip install pyinstaller"); sys.exit(1)

    # pyenv 自编译的 Python 常缺少共享库，PyInstaller 无法使用；
    # 自动切换到系统 Python（若其可用且带共享库）。
    python_exe = sys.executable
    import glob
    for cand in ("/usr/bin/python3", "/usr/local/bin/python3"):
        if Path(cand).exists() and cand != sys.executable:
            check = subprocess.run(
                [cand, "-c", "import PyInstaller, PyQt5, numpy"],
                capture_output=True,
            )
            if check.returncode == 0:
                python_exe = cand
                print(f"使用系统 Python 打包: {cand}")
                break

    system = platform.system()
    name = "ZAI"
    icon = ROOT / "assets" / ("icon.ico" if system == "Windows" else "icon.icns" if system == "Darwin" else "icon.png")

    cmd = [
        python_exe, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onefile",
        "--name", name,
        "--add-data", f"{ROOT / 'app'}{os_path_sep()}app",
        "--add-data", f"{ROOT / 'assets'}{os_path_sep()}assets",
        "--exclude-module", "torch",
        "--exclude-module", "matplotlib",
    ]
    if icon.exists():
        cmd += ["--icon", str(icon)]
    if system == "Darwin":
        cmd += ["--windowed"]
    cmd.append(str(ROOT / "zai_desktop.py"))

    print(f"打包平台: {system}")
    print("命令: " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
    exe = DIST / name / ("ZAI.exe" if system == "Windows" else name)
    print(f"\n✓ 打包完成: {exe}")


def os_path_sep():
    return ";" if platform.system() == "Windows" else ":"


if __name__ == "__main__":
    main()
