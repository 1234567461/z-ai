#!/usr/bin/env bash
# ZAI 统一版打包：GUI + CLI + 训练引擎合一，一套文件功能完全一致。
# 产物: dist/ZAI-Uni/  （onedir，内置 CPU PyTorch）
set -e
cd "$(dirname "$0")"
PY="${1:-/usr/bin/python3}"

echo "[1/3] 检查打包环境（Python + torch + PyInstaller）..."
"$PY" -c "import torch, PyInstaller, numpy; print('  torch', torch.__version__)" || {
  echo "  缺少依赖，请先安装 CPU 版 torch 与 PyInstaller："
  echo "  pip install torch==2.5.1+cpu --index-url https://download.pytorch.org/whl/cpu pyinstaller numpy"
  exit 1
}

echo "[2/3] 清理旧产物..."
rm -rf build/ZAI-Uni dist/ZAI-Uni ZAI-Uni.spec

echo "[3/3] 打包统一版（GUI+CLI+torch）..."
"$PY" -m PyInstaller --noconfirm --clean --onedir \
  --name ZAI-Uni \
  --add-data "app:app" --add-data "assets:assets" \
  --collect-submodules torch \
  --hidden-import zai_cli --hidden-import zai_desktop \
  --exclude-module matplotlib --exclude-module nvidia --exclude-module triton \
  --exclude-module cuda --exclude-module transformers --exclude-module pyarrow \
  --exclude-module pandas --exclude-module scipy --exclude-module IPython \
  zai_main.py

echo "✓ 完成: dist/ZAI-Uni/ZAI-Uni"
echo "  GUI: ./dist/ZAI-Uni/ZAI-Uni"
echo "  CLI: ./dist/ZAI-Uni/ZAI-Uni forge ...  （算力自动 GPU/CPU）"
du -sh dist/ZAI-Uni
