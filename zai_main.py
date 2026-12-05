#!/usr/bin/env python3
"""ZAI 统一入口：一套程序，GUI 与 CLI 功能完全一致。

用法:
  ZAI                      # 启动原生桌面 GUI
  ZAI --gui                # 同上
  ZAI <CLI 命令> [参数]     # 直接跑命令行，如 ZAI forge --category poem
  ZAI --cli <CLI 命令>      # 同上（显式）

所有模式共用同一套训练引擎（torch），造模型/增量/生成/反编译功能完全一致；
算力自动检测：有 GPU(CUDA/MPS) 用 GPU，否则用 CPU，也可用 --device 指定。
"""
import sys

CLI_COMMANDS = {
    "load", "train", "generate", "export", "destroy", "demo", "analyze",
    "preset", "selftest", "llm-train", "llm-export", "llm-chat",
    "gguf-inspect", "forge", "forge-gen", "forge-info", "forge-chat",
}


def main():
    argv = sys.argv[1:]
    # 显式 --cli，去掉该标记后交给 CLI
    if argv and argv[0] == "--cli":
        argv = argv[1:]
        import zai_cli
        sys.argv = [sys.argv[0]] + argv
        return zai_cli.main()
    # 显式 --gui
    if argv and argv[0] == "--gui":
        import zai_desktop
        return zai_desktop.main()
    # 第一个参数是已知 CLI 子命令 → CLI；否则默认 GUI
    if argv and argv[0] in CLI_COMMANDS:
        import zai_cli
        sys.argv = [sys.argv[0]] + argv
        return zai_cli.main()
    import zai_desktop
    return zai_desktop.main()


if __name__ == "__main__":
    main()
