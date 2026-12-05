# ZAI v0.3.2

分块参数训练 · 临时 AI 组装工具。**真实原生 GUI**（非 Web），一套核心多端交付，内置专业图标。

> 给数据 → 切成小块分别训练 → 每块产出零散参数 → 合并成一套参数 → 临时组装 AI 生成结果 → 用完即销毁，释放内存与磁盘。

开源仓库：`https://github.com/1234567461/z-ai`（MIT License）

## 界面演示

**主界面 — 数据导入 / 分块训练 / 分析 / 生成销毁**

![ZAI 主界面](docs/gui-main.png)

**造模型页 — ZForge 从零造模型（自研 ZGPT + ZOpt）**

![ZForge 造模型](docs/gui-forge.png)

**ZOpt 训练收敛曲线 — loss 4.39 → 0.96（-78%）**

![训练收敛曲线](docs/loss-curve.png)

## v0.3.2 统一版 + 算力自适应
- **取消轻量版/完整版区分**：统一入口 `zai_main.py`，GUI 与 CLI 共用一套训练引擎，所有端功能完全一致，都能从零造模型
- **GPU/CPU 自适应**：自动检测 CUDA/MPS，有 GPU 用 GPU 否则 CPU；`--device cpu/cuda/mps` 可强制指定；`.zai` 权重统一存 CPU，跨设备通用
- **一个统一打包产物**：`dist/ZAI-Uni/`，`ZAI-Uni` 直接开 GUI，`ZAI-Uni forge ...` 走 CLI；18/18 自检 + 造模型实测通过
- **README 与脚本同步**：`build_unified.sh` 一键复现

## v0.3.1 生成质量升级
- **解决字符级循环退化**：小数据增强时每遍随机打乱行序，打破「句末→换行→固定开头」的机械循环；重训后 200 字长文本无重复
- **新采样算法**：加入重复惩罚（`--rep`）、top-p 核采样（`--top-p`，CLI/GUI 可调）、n-gram 禁重复开关；重复生成明显减少
- **修复 forge-chat 崩溃**：退出时引用未定义变量导致对话结束即报错，已修复
- **自检扩至 18 项**：新增采样参数、反编译信息、分块合并、增量训练覆盖

## v0.2.1 质量升级
- **修复投票合并空壳**：vote 之前实际跑的是加权合并，现已实现真正的 Borda 投票（跨块一致性计分），三种策略结果确实不同
- **Windows 交叉打包成功**：用 Wine 在 Linux 上真实产出 `.exe`（`build_wine_exe.sh` 一键复现）
- **内置自检**：`python zai_selftest.py` 或 CLI `selftest`，12 项检查验证安装完整性
- **健壮性**：JSON 语法错误给出行列号、空数据友好提示，不再抛原始异常
- **Windows 编码修复**：CLI 强制 UTF-8 输出，避免 cp1252 下 ✓ 和中文报错

## 新特性（v0.2）
- **全新界面**：现代化深色主题、三列布局、状态指示、历史记录条
- **训练分析**：香农熵、多样性、最高概率、Top 高频 Token 等质量指标
- **参数分布图**：纯 QPainter 绘制的柱状图（Top 20），无额外依赖
- **数据预览表**：导入后直接预览前 100 个 Token
- **参数预设**：保存 / 加载 / 删除命名预设（GUI 与 CLI 通用）
- **model 模式重写**：纯 numpy 共现嵌入，去掉 torch 依赖 → 包体积更小、全平台可用
- **专业图标**：渐变蓝 + 神经网络节点 + 发光 Z，PNG/ICO/ICNS 多尺寸齐全

## 核心功能
- **三种训练模式**：统计提取 / 模型训练(numpy) / 规则推理
- **分块训练**：数据切片独立训练，参数片段合并（加权/平均/投票）
- **可调参数**：分块数量、重复惩罚、不可重复 n-gram、生成温度、训练轮数
- **用完即销毁**：一键清除会话内存与临时文件
- **多端**：桌面 GUI / 移动 GUI / 终端 CLI，共用同一套核心

## 快速开始

### 方式 A：独立可执行（无需 Python，推荐）
```bash
# Linux 已产出（见下方产物）
./dist/ZAI          # 桌面 GUI
./dist/zai-cli demo # 终端 CLI
```

### 方式 B：源码运行
```bash
pip install -r requirements.txt
python zai_desktop.py     # 桌面 GUI
python zai_cli.py demo    # 终端 CLI
```

### CLI 命令
```bash
python zai_cli.py load data.txt --fmt text   # 载入数据
python zai_cli.py train --mode model --chunks 4
python zai_cli.py analyze                     # 查看分析指标
python zai_cli.py generate --n 30 --seed 1
python zai_cli.py preset save --name mycfg    # 预设管理
python zai_cli.py export --kind params
python zai_cli.py destroy                     # 销毁
```

## 统一版本（所有端功能完全一致）

从 v0.3.2 起取消「轻量版 / 完整版」区分：**一个入口 `zai_main.py`，GUI 与 CLI 共用同一套训练引擎，造模型功能处处可用**。

| 用法 | 命令 | 说明 |
|---|---|---|
| 启动桌面 GUI | `ZAI-Uni/ZAI-Uni` | 真原生 PyQt5 界面 |
| 跑命令行 | `ZAI-Uni/ZAI-Uni forge ...` | 全部 CLI 子命令，功能与 GUI 一致 |
| 源码运行 | `python zai_main.py` / `python zai_main.py forge ...` | 与打包版同源同功能 |

**算力自适应**：程序自动检测——有 NVIDIA GPU(CUDA) / Apple(MPS) 就用 GPU，否则用 CPU；也可 `--device cpu/cuda/mps` 强制指定。打包版内置 CPU PyTorch（保证任何机器开箱即用），源码版若装 CUDA 版 torch 则自动启用 GPU。

### 已产出安装包（各端全功能）
| 平台 | 产物 | 功能 | 验证 |
|---|---|---|---|
| **Linux（目录版）** | `dist/ZAI-Uni/`（855MB） | GUI+CLI+训练引擎，造模型/增量/生成/反编译全可用 | 19/19 自检 + 造模型实测通过 |
| **Linux（.deb）** | `zai_0.3.2_amd64.deb`（195MB） | 同上，内置 CPU PyTorch，安装后免 Python | 解压实测 19/19 + 造模型通过 |
| **Windows（zip）** | `dist/ZAI-Windows-Uni.zip`（163MB） | 同上，onedir + CPU torch，解压即用 | Wine 实测 19/19 通过 |
| **Android** | `bin/zai-debug.apk`（构建中/见下） | Kivy 原生，轻量 numpy 三模式（手机端不含 torch 造模型） | 需 Android SDK/NDK |
| **iOS** | 见 `build_ios.md` | Kivy 原生，需在 macOS+Xcode 构建 | 平台限制，附完整指南 |

> **桌面端（Linux/Windows/macOS）功能完全一致**：均内置 CPU PyTorch，可离线从零造模型，算力自动 GPU/CPU。**移动端（Android/iOS）为轻量版**：纯 numpy 三模式训练，不含 ZForge 造模型（torch 不支持移动端打包，手机算力也不适合训练）。
>
> 源码运行：`pip install -r requirements.txt && python zai_main.py`。想用 GPU：装 CUDA 版 torch 即可自动识别。
>
> 复现脚本：`build_unified.sh`（Linux 统一版）、`build_deb.sh`（deb）、`build_wine_exe_unified.sh`（Windows）、`build_android.sh`（Android）、`build_ios.md`（iOS）。

## 自检
```bash
python zai_selftest.py        # 独立自检脚本
dist/zai-cli selftest         # 打包后 CLI 自检
python zai_cli.py selftest    # 源码 CLI 自检
# GUI 底部有"自检"按钮
```

## ZForge 从零造模型（v0.3 核心，不依赖任何底座）✅ 已实战验证

**不微调别人的模型**——ZAI 自研 ZGPT Transformer 架构，从随机权重开始，给数据（或用内置数据位）就造出专属 AI。

```bash
# 用内置数据位造模型（zai 知识 / poem 古诗 / code 代码）
python zai_cli.py forge --category zai --name my_ai

# 给自己的数据造模型（任意文本文件）
python zai_cli.py forge --data 我的数据.txt --name my_ai --epochs 50

# 自定义架构：层数/维度/头数/序列长度全部可调
python zai_cli.py forge --layers 6 --d-model 256 --heads 8 --seq-len 128

# 分块训练 + 合并（ZAI 核心理念：数据分块独立训练 → 权重合并）
python zai_cli.py forge --chunks 4 --merge vote   # weighted/average/vote(参数中位数)

# 增量继续训练：给已有模型叠加新知识（自动经验回放防遗忘，词表自动扩展）
python zai_cli.py forge --continue-from my_ai --data 新知识.txt

# 用自造模型生成 / 连续对话（rep=重复惩罚 1.0~1.5，top-p=核采样 0.9）
python zai_cli.py forge-gen "ZAI 是什么" --model my_ai --rep 1.3 --top-p 0.9
python zai_cli.py forge-chat --model my_ai

# 反编译查看模型内部结构
python zai_cli.py forge-info --model my_ai
```

**实测效果**（CPU 数秒到数分钟）：
- ZAI 知识位 → 问「ZAI 是什么」→「ZAI 是一个从零造模型的工具……」精准复述
- 古诗位 → 给「春」→「春眠不觉晓，处处闻啼鸟……」
- 代码位 → 给「def add(」→「def add(a, b): return a + b」风格延续
- loss 5.03 → 0.51（自动数据增强 ×10 + ZOpt）

**组成**：ForgeTokenizer 字符级词表（数据决定词表，天然支持中文）· ZGPT 自研因果 Transformer · ZOpt 训练（warmup+余弦退火/label smoothing/梯度裁剪/最优轮次检查点/可选 EMA）· **分块训练合并**（数据分块独立训练 → weighted/average/vote 合并）· **增量继续训练**（词表自动扩展 + 经验回放防灾难性遗忘）· `.zai` 自包含模型格式（含训练文本供回放）· GUI「造模型」标签页。

> 能力边界：小模型+小数据学的是**数据的模式与知识**（记忆+风格续写），适合定制化专属 AI（知识卡、古诗、代码风格、对话模式）；通用对话能力仍需大模型。

## LLM 微调（以 Ollama 生态为底座）✅ 已实战验证

以 **Qwen2.5-0.5B-Instruct** 为底座，LoRA 微调出懂 ZAI 的专属小模型，导出 GGUF 给 Ollama 运行。**本机已跑通全链路**。

```bash
# 1. LoRA 微调（CPU 即可，55 条中文指令数据 × 12 轮 ≈ 30 分钟）
python zai_cli.py llm-train --epochs 12

# 2. 合并权重 → 导出 GGUF + Ollama Modelfile（Qwen2 对话模板 + 内置知识卡 SYSTEM）
python zai_cli.py llm-export

# 3. 导入 Ollama 并对话
ollama create zai -f models/zai-finetuned.Modelfile
ollama run zai "什么是 ZAI？"
# → "ZAI 是一个使用分块参数训练工具微调而来的 AI 助手，核心流程：导入数据→分块训练→参数合并→生成验证→导出或销毁……"

# 4. 反编译/检查任意 GGUF（元数据 + 张量表）
python zai_cli.py gguf-inspect models/zai-finetuned.gguf
```

### ZOpt 自研优化算法（本机实测 loss 4.39 → 0.96，下降 78%）
裸 AdamW 相同数据只降到 2.52（-34%），ZOpt 五件套：
1. **warmup(10%) + 余弦退火**学习率
2. **知识加权损失**：含核心关键词的样本 response token 损失 ×2，强化知识记忆
3. **label smoothing 0.05**：防小数据过拟合
4. **EMA-0.999 参数平均**：收尾用全程滑动平均权重，比最后一步更稳
5. **最优轮次检查点**：按 epoch 平均 loss 保留最佳 adapter

### 模型反编译（gguf-inspect）
解析 GGUF 二进制，输出全部 25 项元数据 + 291 个张量（名称/形状/精度），可看到：
qwen2 架构、24 层、151936 词表、GQA 14头/2KV头、F16 矩阵 + F32 norm 混合精度。

### 导出器踩坑实录（已全部修复）
- 词表 151665 vs embed 151936：词表按 vocab_size 补 UNUSED 占位
- o_proj 映射名：llama.cpp 叫 `attn_output.weight`
- 1D norm/bias 必须 F32：llama.cpp CPU 后端不支持 f32/f16 混合二元运算
- Ollama 需要 Modelfile 显式声明 Qwen2 TEMPLATE，否则按补全模式跑飞

## 打包脚本
| 平台 | 格式 | 命令 | 状态 |
|---|---|---|---|
| Windows | `.exe` | `bash build_wine_exe.sh` | ✅ **已在 Linux 交叉打包实测产出**；也可在 Windows 执行 `python build_desktop.py` |
| macOS | `.app` | `python build_desktop.py` | 脚本就绪，需在 macOS 执行 |
| Linux | 可执行文件 | `python build_desktop.py` | ✅ 已实测产出 |
| Linux | `.deb` | `bash build_deb.sh` | ✅ 已实测产出 |
| Android | `.apk` | `bash build_android.sh` | 脚本就绪，需 Android SDK |
| iOS | `.ipa` | 见 [build_ios.md](build_ios.md) | 需 macOS + Xcode + Apple 账号 |

> `.exe/.app` 需在对应平台执行脚本（代码完全一致）。`build_desktop.py` 会自动切换到带共享库的系统 Python，规避 pyenv 打包限制。

## 目录结构
```
ZAI/
├── app/                 # 核心模块（数据/训练/合并/生成/分析/预设/会话）
├── zai_desktop.py       # 桌面真实 GUI（PyQt5）
├── zai_mobile.py        # 移动真实 GUI（Kivy）
├── zai_cli.py           # 终端 CLI
├── make_icon.py         # 图标生成脚本
├── assets/              # 多尺寸图标
├── build_*.py/.sh       # 各平台打包脚本
└── requirements.txt
```

## 数据格式
支持数字/文本列表、任意文本、CSV、JSON。自动识别或手动指定。

## 许可
MIT License — 详见 [LICENSE](LICENSE)。允许自由使用、修改与商用，保留版权声明即可。
