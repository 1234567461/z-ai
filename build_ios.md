# ZAI iOS 打包指南

iOS 无法在 Linux 上直接打包，需要 **macOS + Xcode + Apple 开发者账号**（免费账号可真机调试 7 天，付费 ¥688/年可上架/长期安装）。

## 前置条件
- macOS 电脑
- Xcode（App Store 安装）
- Python 3.9+ / pip
- Apple ID（免费或付费）

## 步骤

### 1. 安装依赖
```bash
pip3 install kivy numpy
python3 -m pip install --user ios-deploy  # 真机部署工具
```

### 2. 安装 kivy-ios 工具链
```bash
git clone https://github.com/kivy/kivy-ios.git
cd kivy-ios
pip3 install -e .
toolchain build python3 kivy numpy
```

### 3. 创建 Xcode 工程
```bash
cd /path/to/ZAI
toolchain create ZAI zai_mobile.py
```
执行后会生成 `ZAI-ios/` 目录，里面有 `.xcodeproj`。

### 4. 用 Xcode 打包
1. 打开 `ZAI-ios/ZAI.xcodeproj`
2. 选择你的 Apple ID 作为 Signing Team（Xcode → Preferences → Accounts 添加）
3. 选择目标设备（模拟器或真机）
4. 点击 Run（⌘R）安装到设备

### 5. 导出 .ipa
- 真机运行后，在 Xcode 左侧 Products → ZAI.app → 右键 "Show in Finder"
- 或 Product → Archive → Distribute App → Development/Ad Hoc 导出 .ipa

## 说明
- 打包出的 App 使用 Kivy 真实原生渲染，**不是 WebView**。
- **移动端定位**：手机端采用纯 numpy 的轻量引擎，statistical / model / rule 三种训练模式均可用、无需 torch；从零造模型（ZForge/torch）只在桌面端提供（iOS 无法打包 torch，手机算力也不适合训练）。PC/Mac 端则内置 CPU PyTorch，GUI+CLI+造模型全功能。
- 若需要上架 App Store，需走完整审核流程（付费账号）。
