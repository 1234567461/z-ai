#!/usr/bin/env bash
# ZAI Android 打包脚本（在 Linux/macOS 上执行）
# 前置依赖: pip install buildozer cython kivy
set -e
cd "$(dirname "$0")"

echo "=== ZAI Android 打包 ==="
if ! command -v buildozer &> /dev/null; then
  echo "Installing buildozer..."
  pip install --user buildozer cython
  export PATH="$HOME/.local/bin:$PATH"
fi

# 生成 buildozer.spec（若不存在）
if [ ! -f buildozer.spec ]; then
cat > buildozer.spec <<'EOF'
[app]
title = ZAI
package.name = zai
package.domain = com.zai.tool
source.dir = .
source.include_exts = py,png,json,txt,ico
icon = assets/icon.png
version = 0.2
requirements = python3,kivy,numpy
orientation = portrait
fullscreen = 0
android.permissions = INTERNET
android.api = 33
android.minapi = 21
android.sdk = 33
android.ndk = 25.1.8937393
p4a.branch = develop

[buildozer]
log_level = 2
warn_on_root = 0
EOF
  echo "已生成 buildozer.spec"
fi

echo "开始构建 APK（首次耗时较长，需下载 SDK/NDK）..."
buildozer android debug
echo "✓ APK 已生成于 bin/ 目录"
