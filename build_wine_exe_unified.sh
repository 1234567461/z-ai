#!/usr/bin/env bash
# ZAI Windows 全功能统一版交叉打包（Wine）
# GUI + CLI + 训练引擎（CPU torch）合一，onedir 后压缩为 zip 交付。
# 前置: wine64；Windows Python 3.11 embeddable；已装 PyQt5/numpy/PyInstaller/torch。
set -e
cd "$(dirname "$0")"
export WINEPREFIX="${WINEPREFIX:-/root/.wine_zai}"
export WINEARCH=win64
PY="${WIN_PYTHON:-/tmp/py311embed/python.exe}"

if ! command -v wine >/dev/null; then
  echo "✗ 未安装 wine，请先: apt install wine64"; exit 1
fi
if [ ! -f "$PY" ]; then
  echo "✗ 找不到 Windows Python: $PY"; exit 1
fi

echo "=== [1/3] 校验 Windows Python 依赖 ==="
timeout 180 wine "$PY" -c "import torch,PyQt5,numpy,PyInstaller; print('  torch',torch.__version__)" 2>&1 \
  | grep -E "torch [0-9]|Error|error" | tail -2

echo "=== [2/3] PyInstaller 打包统一版（onedir，带 torch）==="
rm -rf build/ZAI-Windows-Uni dist/ZAI-Windows-Uni ZAI-Windows-Uni.spec
wine "$PY" -m PyInstaller --noconfirm --clean --onedir \
  --name ZAI-Windows-Uni \
  --add-data "app;app" --add-data "assets;assets" \
  --collect-submodules torch \
  --hidden-import zai_cli --hidden-import zai_desktop \
  --exclude-module matplotlib --exclude-module nvidia --exclude-module triton \
  --exclude-module cuda --exclude-module transformers --exclude-module pyarrow \
  --exclude-module pandas --exclude-module scipy --exclude-module IPython \
  --icon assets/icon.ico \
  zai_main.py 2>&1 | grep -vE "err:wine|fixme|systray" | tail -8

echo "=== [3/3] 压缩交付 ==="
cd dist
zip -qr ZAI-Windows-Uni.zip ZAI-Windows-Uni
cd ..
echo "✓ 完成: dist/ZAI-Windows-Uni.zip"
du -sh dist/ZAI-Windows-Uni dist/ZAI-Windows-Uni.zip
echo "用法: 解压后运行 ZAI-Windows-Uni\\ZAI-Windows-Uni.exe（GUI）"
echo "      ZAI-Windows-Uni.exe forge ...（CLI，算力自动 GPU/CPU）"
