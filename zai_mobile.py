#!/usr/bin/env python3
"""ZAI 移动端 - Kivy 真实原生 GUI（Android / iOS）。

三种模式均可用（model 已改为纯 numpy 实现，无 torch 依赖）。
移动端数据保存在应用私有目录，销毁即删除。
"""
import os
import sys
import json
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput
from kivy.uix.spinner import Spinner
from kivy.uix.slider import Slider
from kivy.uix.button import Button
from kivy.uix.progressbar import ProgressBar
from kivy.uix.scrollview import ScrollView
from kivy.uix.popup import Popup
from kivy.core.window import Window

from app import config
from app.data_loader import load_data, split_chunks
from app.trainers import TRAINERS
from app.merger import merge_fragments
from app.generator import generate
from app.analytics import analyze


class ZAIMobile(App):
    def build(self):
        try:
            self.data_dir = Path(self.user_data_dir)
        except Exception:
            self.data_dir = Path(".")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.tokens = []
        self.fragments = []
        self.merged = None

        root = BoxLayout(orientation="vertical", padding=10, spacing=8)

        title = Label(text="ZAI · 分块参数训练", size_hint=(1, 0.08),
                      font_size="20sp", bold=True, color=(0.35, 0.8, 1, 1))
        root.add_widget(title)

        # 数据输入
        root.add_widget(Label(text="① 粘贴数据（文本/数字/CSV/JSON）", size_hint=(1, 0.06), halign="left"))
        self.data_input = TextInput(multiline=True, size_hint=(1, 0.28), font_size="13sp",
                                    hint_text="输入训练数据……")
        root.add_widget(self.data_input)
        self.fmt = Spinner(text="list", values=("list", "text", "csv", "json"), size_hint=(1, 0.07))
        root.add_widget(self.fmt)

        btn_load = Button(text="载入数据", size_hint=(1, 0.08))
        btn_load.bind(on_press=self.load_data)
        root.add_widget(btn_load)

        # 模式（三种均可用，model 已无 torch 依赖）
        self.mode = Spinner(text="statistical", values=("statistical", "model", "rule"), size_hint=(1, 0.07))
        root.add_widget(self.mode)

        # 参数
        grid = GridLayout(cols=2, size_hint=(1, 0.16), spacing=4)
        grid.add_widget(Label(text="分块数量", font_size="12sp"))
        self.chunk_slider = Slider(min=1, max=8, value=4, step=1)
        grid.add_widget(self.chunk_slider)
        grid.add_widget(Label(text="重复惩罚", font_size="12sp"))
        self.rep_slider = Slider(min=1, max=3, value=1.2, step=0.1)
        grid.add_widget(self.rep_slider)
        root.add_widget(grid)

        self.progress = ProgressBar(max=100, value=0, size_hint=(1, 0.05))
        root.add_widget(self.progress)
        self.status = Label(text="就绪", size_hint=(1, 0.06), font_size="12sp")
        root.add_widget(self.status)

        btn_train = Button(text="开始训练", size_hint=(1, 0.08))
        btn_train.bind(on_press=self.train)
        root.add_widget(btn_train)

        btn_gen = Button(text="生成结果", size_hint=(1, 0.08))
        btn_gen.bind(on_press=self.generate)
        root.add_widget(btn_gen)

        self.output = TextInput(multiline=True, readonly=True, size_hint=(1, 0.2), font_size="12sp")
        root.add_widget(self.output)

        btn_destroy = Button(text="销毁会话", size_hint=(1, 0.07), background_color=(0.6, 0.2, 0.2, 1))
        btn_destroy.bind(on_press=self.destroy)
        root.add_widget(btn_destroy)

        return root

    def load_data(self, btn):
        text = self.data_input.text.strip()
        if not text:
            self.status.text = "请先输入数据"; return
        try:
            r = load_data(text, self.fmt.text)
            self.tokens = r["tokens"]
            self.fragments = []; self.merged = None
            self.status.text = f"已载入 {r['meta']['token_count']} 个 token"
        except Exception as e:
            self.status.text = f"解析失败: {e}"

    def train(self, btn):
        if not self.tokens:
            self.status.text = "请先载入数据"; return
        params = dict(config.DEFAULT_PARAMS)
        params["chunk_count"] = int(self.chunk_slider.value)
        params["repetition_penalty"] = self.rep_slider.value
        mode = self.mode.text

        def worker():
            try:
                self.fragments = []
                chunks = split_chunks(self.tokens, params["chunk_count"])
                for i, ch in enumerate(chunks):
                    frag = TRAINERS[mode](ch, params)
                    self.fragments.append(frag)
                    self.progress.value = int((i + 1) / len(chunks) * 100)
                self.merged = merge_fragments(self.fragments, params["merge_strategy"])
                self.params = params
                a = analyze(self.merged, self.tokens)
                self.status.text = f"完成 · 词汇{a['vocab_size']} · 熵{a.get('entropy','—')} · {a['fragment_count']}块"
            except Exception as e:
                self.status.text = f"训练失败: {e}"

        threading.Thread(target=worker, daemon=True).start()

    def generate(self, btn):
        if not self.merged:
            self.status.text = "请先完成训练"; return
        result = generate(self.merged, 30, self.params)
        self.output.text = "  ".join(result)

    def destroy(self, btn):
        self.tokens = []; self.fragments = []; self.merged = None
        self.data_input.text = ""; self.output.text = ""
        self.progress.value = 0
        import shutil
        if self.data_dir.exists():
            shutil.rmtree(self.data_dir, ignore_errors=True)
            self.data_dir.mkdir(parents=True, exist_ok=True)
        self.status.text = "会话已销毁"


def main():
    ZAIMobile().run()


if __name__ == "__main__":
    main()
