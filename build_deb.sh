#!/usr/bin/env bash
# ZAI Linux .deb 打包脚本（Debian/Ubuntu）
# 打包独立可执行，用户安装后无需 Python 依赖。
set -e
cd "$(dirname "$0")"
PKG="zai_0.2.0_amd64"
ROOT="$PKG/DEBIAN"
APP="$PKG/usr/share/zai"
BIN="$PKG/usr/bin"
DESKTOP="$PKG/usr/share/applications"

echo "=== ZAI .deb 打包 v0.2 ==="
rm -rf "$PKG"
mkdir -p "$ROOT" "$APP" "$BIN" "$DESKTOP"

cat > "$ROOT/control" <<EOF
Package: zai
Version: 0.2.0
Section: utils
Priority: optional
Architecture: amd64
Depends: libc6, libz1
Maintainer: ZAI <zai@example.com>
Description: ZAI - 分块参数训练与临时 AI 组装工具
 真实原生 GUI（PyQt5），支持统计/模型/规则三种训练模式，
 参数分块训练与合并，用完即销毁。内置独立可执行，无需 Python 环境。
EOF

# 优先使用打包好的独立可执行；若无则回退到源码+启动脚本
if [ -x dist/ZAI ]; then
  cp dist/ZAI "$APP/ZAI"
  cp dist/zai-cli "$APP/zai-cli"
  echo "使用独立可执行打包"
else
  cat > "$APP/run.sh" <<'EOF'
#!/usr/bin/env bash
cd /usr/share/zai && python3 zai_desktop.py "$@"
EOF
  chmod +x "$APP/run.sh"
  cp -r app "$APP/"
  cp zai_desktop.py zai_cli.py zai_mobile.py "$APP/"
  echo "使用源码模式打包（需 python3 + PyQt5）"
fi
cp -r assets "$APP/"
cp README.md "$APP/"

cat > "$BIN/zai" <<EOF
#!/usr/bin/env bash
/usr/share/zai/ZAI "\$@" 2>/dev/null || /usr/share/zai/run.sh "\$@"
EOF
chmod +x "$BIN/zai"

cat > "$BIN/zai-cli" <<EOF
#!/usr/bin/env bash
/usr/share/zai/zai-cli "\$@" 2>/dev/null || (cd /usr/share/zai && python3 zai_cli.py "\$@")
EOF
chmod +x "$BIN/zai-cli"

cat > "$DESKTOP/zai.desktop" <<EOF
[Desktop Entry]
Name=ZAI
Comment=分块参数训练与临时 AI 组装工具
Exec=/usr/bin/zai
Icon=/usr/share/zai/assets/icon.png
Terminal=false
Type=Application
Categories=Utility;
EOF

dpkg-deb --build "$PKG"
echo "✓ 已生成 $PKG.deb"
echo "安装: sudo dpkg -i $PKG.deb"
echo "启动: 终端输入 zai，或从应用菜单打开 ZAI"
