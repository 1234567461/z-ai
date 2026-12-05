# ZAI 安装指南（v0.3.2）

一套程序，多端交付。**桌面端（Linux/Windows/macOS）全功能**：GUI + CLI + 从零造模型（内置 CPU PyTorch，算力自动 GPU/CPU）。**移动端（Android/iOS）轻量版**：Kivy 原生界面 + 纯 numpy 三模式训练（不含 torch 造模型，手机算力不适合训练）。

## 桌面端（全功能）

### Linux · 目录版
```bash
cd dist/ZAI-Uni
./ZAI-Uni              # 图形界面
./ZAI-Uni forge ...    # 命令行（造模型等全部功能）
```

### Linux · .deb 安装包
```bash
sudo dpkg -i zai_0.3.2_amd64.deb
zai                    # 图形界面
zai-cli forge ...      # 命令行
```

### Windows
1. 解压 `dist/ZAI-Windows-Uni.zip`
2. 进入 `ZAI-Windows-Uni/`，双击 `ZAI-Windows-Uni.exe` 开图形界面
3. 命令行：`ZAI-Windows-Uni.exe forge ...`
> 自带 CPU PyTorch，无需另行安装 Python。若机器有 NVIDIA GPU 且另装了 CUDA 版 torch，会自动启用 GPU。

### macOS
在 macOS 上执行 `python build_desktop.py` 打包 `.app`，或直接用源码：`pip install -r requirements.txt && python zai_main.py`。

## 移动端（轻量）

### Android
- 现成 APK：`bin/zai-debug.apk`（若已构建），直接安装
- 自行构建：`bash build_android.sh`（首次需下载 Android SDK/NDK，耗时较长）
- 功能：统计 / numpy 模型 / 规则三种训练模式

### iOS
- 需在 **macOS + Xcode + Apple 账号** 下构建，见 [build_ios.md](build_ios.md)
- 功能同 Android 轻量版

## 源码运行（任意平台）
```bash
pip install -r requirements.txt
python zai_main.py              # GUI
python zai_main.py forge ...    # CLI
```

## 验证
```bash
./dist/ZAI-Uni/ZAI-Uni selftest    # 应显示 19/19 通过
```
