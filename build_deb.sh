#!/usr/bin/env bash
# ZAI Linux .deb 打包脚本（Debian/Ubuntu）
# 使用全功能统一版 dist/ZAI-Uni（GUI+CLI+训练引擎，内置 CPU PyTorch）。
set -e
cd "$(dirname "$0")"
PKG="zai_0.3.2_amd64"
ROOT="$PKG/DEBIAN"
APP="$PKG/usr/share/zai"
BIN="$PKG/usr/bin"
DESKTOP="$PKG/usr/share/applications"
UNI="dist/ZAI-Uni"

echo "=== ZAI .deb 打包 v0.3.2（全功能统一版）==="
if [ ! -x "$UNI/ZAI-Uni" ]; then
  echo "✗ 缺少 $UNI/ZAI-Uni，请先运行 bash build_unified.sh"; exit 1
fi
rm -rf "$PKG"
mkdir -p "$ROOT" "$APP" "$BIN" "$DESKTOP"

cat > "$ROOT/control" <<EOF
Package: zai
Version: 0.3.2
Section: utils
Priority: optional
Architecture: amd64
Depends: libc6, libglib2.0-0, libx11-6
Maintainer: ZAI <zai@example.com>
Description: ZAI - 从零造模型的定制化 AI 工具
 自研 ZGPT Transformer + ZOpt 训练，真原生 GUI 与 CLI 双端，
 分块训练/权重合并/增量继续训练，GPU/CPU 自适应，内置 CPU PyTorch，
 安装后无需 Python 环境即可从零造模型。
EOF

# 全功能统一版整目录（onedir + torch）拷入
cp -r "$UNI" "$APP/ZAI-Uni"
cp -r assets "$APP/assets"
cp README.md "$APP/README.md"

cat > "$BIN/zai" <<'EOF'
#!/usr/bin/env bash
exec /usr/share/zai/ZAI-Uni/ZAI-Uni "$@"
EOF
chmod +x "$BIN/zai"

cat > "$BIN/zai-cli" <<'EOF'
#!/usr/bin/env bash
exec /usr/share/zai/ZAI-Uni/ZAI-Uni --cli "$@"
EOF
chmod +x "$BIN/zai-cli"

cat > "$DESKTOP/zai.desktop" <<EOF
[Desktop Entry]
Name=ZAI
Comment=从零造模型的定制化 AI 工具
Exec=/usr/bin/zai
Icon=/usr/share/zai/assets/icon.png
Terminal=false
Type=Application
Categories=Utility;
EOF

dpkg-deb --build "$PKG"
echo "✓ 已生成 $PKG.deb"
du -sh "$PKG.deb"
echo "安装: sudo dpkg -i $PKG.deb"
echo "启动: 终端输入 zai（GUI）/ zai-cli（CLI）"
