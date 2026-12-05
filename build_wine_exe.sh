#!/usr/bin/env bash
# ZAI — 在 Linux 上用 Wine 交叉打包 Windows .exe
# 前置: sudo apt install wine64；本脚本自动下载 Windows Python 与依赖（走国内镜像）。
set -e
cd "$(dirname "$0")"

echo "=== ZAI Windows 交叉打包 (Wine) ==="
export WINEPREFIX="${WINEPREFIX:-/root/.wine_zai}"
export WINEARCH=win64
TMP=$(mktemp -d)
PY_DIR="$TMP/py311embed"
PY="$TMP/py311embed/python.exe"

if ! command -v wine >/dev/null; then
  echo "✗ 未安装 wine，请先: sudo apt install wine64"; exit 1
fi

# 初始化 wine prefix（无 X server 也会有警告，不影响打包）
wineboot -u >/dev/null 2>&1 || true

# 下载 Windows Python embeddable（华为云镜像）
if [ ! -f "$PY" ]; then
  echo "[1/4] 下载 Windows Python 3.11.9 ..."
  curl -sL --max-time 120 -o "$TMP/py.zip" \
    https://mirrors.huaweicloud.com/python/3.11.9/python-3.11.9-embed-amd64.zip
  unzip -q "$TMP/py.zip" -d "$PY_DIR"
  sed -i 's/^#import site/import site/' "$PY_DIR/python311._pth"
fi

# 安装 pip
if ! wine "$PY" -m pip --version >/dev/null 2>&1; then
  echo "[2/4] 安装 pip ..."
  curl -sL --max-time 60 -o "$TMP/get-pip.py" https://mirrors.aliyun.com/pypi/get-pip.py
  wine "$PY" "$TMP/get-pip.py" -i https://mirrors.aliyun.com/pypi/simple/ --no-warn-script-location >/dev/null 2>&1
fi

# 安装依赖
echo "[3/4] 安装打包依赖 (PyQt5 / numpy / PyInstaller) ..."
wine "$PY" -m pip install -q -i https://mirrors.aliyun.com/pypi/simple/ \
  "pyinstaller>=6.0,<7" "PyQt5>=5.15" "numpy>=1.24,<2" --no-warn-script-location 2>&1 | tail -3

# 打包
mkdir -p dist
echo "[4/4] 打包 Windows 可执行文件 ..."
wine "$PY" -m PyInstaller --noconfirm --clean --onefile \
  --name ZAI-Windows --windowed \
  --add-data "app;app" --add-data "assets;assets" \
  --exclude-module torch --exclude-module matplotlib \
  --icon assets/icon.ico zai_desktop.py >/dev/null 2>&1
wine "$PY" -m PyInstaller --noconfirm --clean --onefile \
  --name zai-cli-win --add-data "app;app" \
  --exclude-module torch --exclude-module matplotlib \
  --icon assets/icon.ico zai_cli.py >/dev/null 2>&1

rm -f ZAI-Windows.spec zai-cli-win.spec
echo "✓ 打包完成:"
ls -lh dist/ZAI-Windows.exe dist/zai-cli-win.exe
echo ""
echo "提示: 这是交叉打包产物，建议在真实 Windows 上做一次冒烟测试。"
