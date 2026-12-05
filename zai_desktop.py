#!/usr/bin/env python3
"""ZAI 桌面版 - PyQt5 真实原生 GUI（v0.2 全新界面）。"""
import sys
import json
import threading
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PyQt5.QtCore import Qt, pyqtSignal, QObject
from PyQt5.QtGui import QFont, QIcon, QLinearGradient, QColor, QPainter, QPen
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QLineEdit, QTextEdit, QComboBox, QSlider, QSpinBox,
    QProgressBar, QFileDialog, QMessageBox, QGroupBox, QTableWidget, QTableWidgetItem,
    QFrame, QScrollArea, QAbstractItemView, QInputDialog, QTabWidget, QCheckBox,
)

from app import config
from app.data_loader import load_data, split_chunks, detect_format
from app.trainers import TRAINERS
from app.merger import merge_fragments
from app.generator import generate
from app.analytics import analyze, distribution_data
from app import presets as preset_mod

ASSETS = Path(__file__).resolve().parent / "assets"


class Signals(QObject):
    progress = pyqtSignal(int, str)
    done = pyqtSignal(dict)
    error = pyqtSignal(str)


class BarChart(QFrame):
    """轻量柱状图（纯 QPainter，无 matplotlib 依赖）。"""
    def __init__(self):
        super().__init__()
        self.data = []
        self.setMinimumHeight(160)
        self.setStyleSheet("background:#151b24; border:1px solid #2a3240; border-radius:6px;")

    def set_data(self, data):
        self.data = data[:20]
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.data:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        pad_l, pad_b, pad_t = 28, 34, 12
        chart_h = h - pad_b - pad_t
        chart_w = w - pad_l - 12
        max_v = max(d["value"] for d in self.data) or 1

        painter.setPen(QPen(QColor("#232c39"), 1))
        for i in range(5):
            y = pad_t + chart_h * i / 4
            painter.drawLine(pad_l, int(y), w - 12, int(y))

        n = len(self.data)
        slot = chart_w / max(1, n)
        bar_w = max(4, slot * 0.65)
        for i, d in enumerate(self.data):
            bh = chart_h * (d["value"] / max_v)
            x = pad_l + i * slot + (slot - bar_w) / 2
            y = pad_t + chart_h - bh
            gradient = QLinearGradient(x, y, x, y + bh)
            gradient.setColorAt(0, QColor("#5ad1ff"))
            gradient.setColorAt(1, QColor("#2b7fb8"))
            painter.setBrush(gradient)
            painter.setPen(Qt.NoPen)
            painter.drawRect(int(x), int(y), int(bar_w), int(bh))
            painter.setPen(QColor("#8892a0"))
            f = QFont(); f.setPointSize(7); painter.setFont(f)
            painter.drawText(int(x - 6), h - pad_b + 14, int(bar_w + 12), 16,
                             Qt.AlignCenter, str(d["label"])[:6])


class ForgeSignals(QObject):
    progress = pyqtSignal(str)
    done = pyqtSignal(dict)
    error = pyqtSignal(str)


class ZAIWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.sig = Signals()
        self.sig.progress.connect(self.on_progress)
        self.sig.done.connect(self.on_done)
        self.sig.error.connect(self.on_error)
        self.fsig = ForgeSignals()
        self.fsig.progress.connect(self.on_forge_progress)
        self.fsig.done.connect(self.on_forge_done)
        self.fsig.error.connect(self.on_forge_error)
        self.forged_model = None
        self.tokens = []
        self.fragments = []
        self.merged = None
        self.meta = {}
        self.params = dict(config.DEFAULT_PARAMS)
        self.history = []
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle("ZAI · 分块参数训练工具 v0.2")
        self.resize(1180, 820)
        icon = ASSETS / "icon_256.png"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.setStyleSheet(self.stylesheet())

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 10)

        hdr = QHBoxLayout()
        logo = QLabel("ZAI")
        logo.setObjectName("title")
        sub = QLabel("分块训练 · 临时 AI 组装 · 用完即销毁")
        sub.setObjectName("subtitle")
        hdr.addWidget(logo)
        hdr.addWidget(sub, 1, Qt.AlignBottom)
        self.status_chip = QLabel("● 就绪")
        self.status_chip.setObjectName("chip")
        hdr.addWidget(self.status_chip, 0, Qt.AlignTop)
        root.addLayout(hdr)

        self.tabs = QTabWidget()
        tab1 = QWidget()
        b1 = QVBoxLayout(tab1); b1.setContentsMargins(0, 0, 0, 0)
        panels = [self.build_import_panel(), self.build_train_panel(), self.build_result_panel()]
        for w, stretch in zip(panels, (32, 34, 34)):
            sa = QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(w)
            sa.setStyleSheet("QScrollArea{border:none;background:transparent;}")
            sa.setMinimumWidth(300)
            b1.addWidget(sa, stretch)
        self.tabs.addTab(tab1, "分块训练")
        self.tabs.addTab(self.build_forge_panel(), "造模型 · ZForge")
        root.addWidget(self.tabs, 1)

        history_frame = QFrame()
        history_frame.setObjectName("historybar")
        hl = QHBoxLayout(history_frame)
        hl.addWidget(QLabel("历史:"))
        self.history_label = QLabel("无")
        self.history_label.setObjectName("hint")
        hl.addWidget(self.history_label, 1)
        btn_selftest = QPushButton("自检")
        btn_selftest.setObjectName("ghost")
        btn_selftest.clicked.connect(self.selftest_ui)
        hl.addWidget(btn_selftest)
        root.addWidget(history_frame)

    def build_import_panel(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("① 数据导入")
        gl = QVBoxLayout(g)
        self.file_label = QLabel("未选择文件")
        self.file_label.setObjectName("hint")
        btn_file = QPushButton("选择数据文件")
        btn_file.clicked.connect(self.choose_file)
        gl.addWidget(btn_file); gl.addWidget(self.file_label)
        gl.addWidget(QLabel("或直接粘贴内容："))
        self.text_input = QTextEdit()
        self.text_input.setPlaceholderText("粘贴文本 / 数字序列 / CSV / JSON / 日志……")
        gl.addWidget(self.text_input, 1)
        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel("格式："))
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems(["auto", "text", "list", "csv", "json"])
        fmt_row.addWidget(self.fmt_combo)
        gl.addLayout(fmt_row)
        btn_load = QPushButton("载入数据")
        btn_load.setObjectName("primary")
        btn_load.clicked.connect(self.load_data_ui)
        gl.addWidget(btn_load)
        self.data_info = QLabel("数据信息：—")
        self.data_info.setObjectName("hint")
        gl.addWidget(self.data_info)
        lay.addWidget(g)

        g2 = QGroupBox("数据预览")
        g2l = QVBoxLayout(g2)
        self.preview_table = QTableWidget(0, 1)
        self.preview_table.setHorizontalHeaderLabels(["Token / 内容"])
        self.preview_table.horizontalHeader().setStretchLastSection(True)
        self.preview_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        g2l.addWidget(self.preview_table)
        lay.addWidget(g2, 1)

        g3 = QGroupBox("参数预设")
        g3l = QVBoxLayout(g3)
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(preset_mod.list_presets())
        g3l.addWidget(self.preset_combo)
        prow = QHBoxLayout()
        for text, fn in [("加载", self.load_preset_ui), ("保存", self.save_preset_ui), ("删除", self.delete_preset_ui)]:
            b = QPushButton(text); b.clicked.connect(fn); prow.addWidget(b)
        g3l.addLayout(prow)
        lay.addWidget(g3)
        return w

    def build_train_panel(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("② 训练配置")
        gl = QVBoxLayout(g)
        gl.addWidget(QLabel("训练模式："))
        self.mode_combo = QComboBox()
        for mid, info in config.MODE_INFO.items():
            self.mode_combo.addItem(f"{info['name']} — {info['desc']}", mid)
        gl.addWidget(self.mode_combo)
        form = QGridLayout()
        r = 0
        self.s_chunk = self._slider(form, r, "分块数量", 1, 16, 4, 1); r += 1
        self.s_rep = self._slider(form, r, "重复惩罚", 1.0, 3.0, 1.2, 0.1, True); r += 1
        self.s_ngram = self._slider(form, r, "不可重复 n-gram", 0, 5, 2, 1); r += 1
        self.s_temp = self._slider(form, r, "生成温度", 0.2, 2.0, 1.0, 0.1, True); r += 1
        self.s_epoch = self._slider(form, r, "训练轮数", 1, 30, 5, 1); r += 1
        gl.addLayout(form)
        merge_row = QHBoxLayout()
        merge_row.addWidget(QLabel("合并策略："))
        self.merge_combo = QComboBox()
        self.merge_combo.addItem("加权合并", "weighted")
        self.merge_combo.addItem("平均合并", "average")
        self.merge_combo.addItem("投票合并", "vote")
        merge_row.addWidget(self.merge_combo)
        gl.addLayout(merge_row)
        self.progress = QProgressBar(); self.progress.setValue(0)
        gl.addWidget(self.progress)
        self.train_msg = QLabel("等待开始"); self.train_msg.setObjectName("hint")
        gl.addWidget(self.train_msg)
        btn = QPushButton("开始分块训练 ⚡")
        btn.setObjectName("primary")
        btn.clicked.connect(self.start_train)
        gl.addWidget(btn)
        lay.addWidget(g)

        ga = QGroupBox("训练分析")
        gal = QGridLayout(ga)
        self.metric_labels = {}
        metrics = [("词汇量", "vocab"), ("样本数", "samples"), ("熵(bit)", "entropy"),
                   ("分块数", "frags"), ("最高概率", "maxp"), ("多样性", "diversity")]
        for i, (name, key) in enumerate(metrics):
            gal.addWidget(QLabel(name + ":"), i // 2, (i % 2) * 2)
            v = QLabel("—"); v.setObjectName("metric")
            gal.addWidget(v, i // 2, (i % 2) * 2 + 1)
            self.metric_labels[key] = v
        lay.addWidget(ga)

        gc = QGroupBox("参数分布（Top 20）")
        gcl = QVBoxLayout(gc)
        self.chart = BarChart()
        gcl.addWidget(self.chart)
        lay.addWidget(gc, 1)
        return w

    # ---------------- 造模型 (ZForge) ----------------
    def build_forge_panel(self):
        w = QWidget()
        root = QHBoxLayout(w)
        root.setContentsMargins(4, 8, 4, 4)

        # 左列：数据 + 架构 + 训练
        left = QWidget(); ll = QVBoxLayout(left)
        g1 = QGroupBox("① 训练数据（给数据就造模型，或用内置数据位）")
        g1l = QVBoxLayout(g1)
        row = QHBoxLayout()
        row.addWidget(QLabel("内置数据位："))
        self.forge_cat = QComboBox()
        self.forge_cat.addItems(["zai（ZAI 知识）", "poem（古诗）", "code（代码）"])
        row.addWidget(self.forge_cat, 1)
        g1l.addLayout(row)
        self.forge_data_input = QTextEdit()
        self.forge_data_input.setPlaceholderText(
            "留空 = 使用内置数据位；或粘贴任意文本 / 选择文件。\n"
            "模型完全从零训练：自研架构 + 随机权重起步，数据决定它学会什么。")
        self.forge_data_input.setMaximumHeight(120)
        g1l.addWidget(self.forge_data_input)
        bf = QPushButton("选择数据文件")
        bf.clicked.connect(self.forge_choose_file)
        g1l.addWidget(bf)
        self.forge_file_label = QLabel("未选择文件")
        self.forge_file_label.setObjectName("hint")
        g1l.addWidget(self.forge_file_label)
        ll.addWidget(g1)

        g2 = QGroupBox("② 模型架构（全部自研 ZGPT，可完全定制）")
        g2l = QGridLayout(g2)
        self.forge_spins = {}
        for i, (label, key, mn, mx, val) in enumerate([
            ("训练轮数", "epochs", 5, 200, 30),
            ("学习率 ×1e-4", "lr", 1, 30, 8),
            ("层数", "layers", 1, 8, 3),
            ("维度", "d_model", 32, 256, 128),
            ("注意力头", "heads", 1, 8, 4),
            ("序列长度", "seq_len", 32, 256, 64),
        ]):
            g2l.addWidget(QLabel(label), i // 2, (i % 2) * 2)
            sp = QSpinBox(); sp.setRange(mn, mx); sp.setValue(val)
            self.forge_spins[key] = sp
            g2l.addWidget(sp, i // 2, (i % 2) * 2 + 1)
        g2l.addWidget(QLabel("模型名"), 3, 0)
        self.forge_name = QLineEdit("my_ai")
        g2l.addWidget(self.forge_name, 3, 1)
        g2l.addWidget(QLabel("分块数"), 4, 0)
        self.forge_chunks = QSpinBox(); self.forge_chunks.setRange(1, 8); self.forge_chunks.setValue(1)
        self.forge_chunks.setToolTip("数据分块独立训练后合并（ZAI 核心理念）")
        g2l.addWidget(self.forge_chunks, 4, 1)
        g2l.addWidget(QLabel("合并策略"), 4, 2)
        self.forge_merge = QComboBox()
        self.forge_merge.addItems(["weighted（加权）", "average（平均）", "vote（投票/中位数）"])
        g2l.addWidget(self.forge_merge, 4, 3)
        self.forge_continue = QCheckBox("增量继续训练（基于已有模型叠加新知识，自动经验回放防遗忘）")
        g2l.addWidget(self.forge_continue, 5, 0, 1, 4)
        ll.addWidget(g2)

        g3 = QGroupBox("③ 从零训练（ZOpt 优化算法）")
        g3l = QVBoxLayout(g3)
        self.forge_btn = QPushButton("🔧 开始造模型（从随机权重开始）")
        self.forge_btn.setObjectName("primary")
        self.forge_btn.clicked.connect(self.start_forge)
        g3l.addWidget(self.forge_btn)
        self.forge_progress = QProgressBar()
        self.forge_progress.setRange(0, 0)  # 不确定进度
        self.forge_progress.hide()
        g3l.addWidget(self.forge_progress)
        self.forge_msg = QLabel("就绪 — 无预训练底座，权重全部从零学起")
        self.forge_msg.setObjectName("hint")
        self.forge_msg.setWordWrap(True)
        g3l.addWidget(self.forge_msg)
        ll.addWidget(g3)
        ll.addStretch(1)

        # 右列：模型信息 + 生成
        right = QWidget(); rl = QVBoxLayout(right)
        g4 = QGroupBox("④ 模型信息（反编译）")
        g4l = QVBoxLayout(g4)
        btn_info = QPushButton("查看模型结构")
        btn_info.clicked.connect(self.forge_info_ui)
        g4l.addWidget(btn_info)
        self.forge_info_text = QTextEdit()
        self.forge_info_text.setReadOnly(True)
        self.forge_info_text.setMaximumHeight(160)
        self.forge_info_text.setPlaceholderText("造好模型后点击「查看模型结构」— 架构 / 参数量 / 词表 / 训练统计")
        g4l.addWidget(self.forge_info_text)
        rl.addWidget(g4)

        g5 = QGroupBox("⑤ 生成测试（自造模型对话）")
        g5l = QVBoxLayout(g5)
        grow = QHBoxLayout()
        grow.addWidget(QLabel("提示词："))
        self.forge_prompt = QLineEdit()
        self.forge_prompt.setPlaceholderText("例如：ZAI 是什么 / 春 / def …")
        grow.addWidget(self.forge_prompt, 1)
        g5l.addLayout(grow)
        prow = QHBoxLayout()
        prow.addWidget(QLabel("温度"))
        self.forge_temp = QSpinBox(); self.forge_temp.setRange(1, 20); self.forge_temp.setValue(5)
        prow.addWidget(self.forge_temp)
        prow.addWidget(QLabel("Top-K"))
        self.forge_topk = QSpinBox(); self.forge_topk.setRange(1, 100); self.forge_topk.setValue(15)
        prow.addWidget(self.forge_topk)
        prow.addWidget(QLabel("长度"))
        self.forge_len = QSpinBox(); self.forge_len.setRange(10, 500); self.forge_len.setValue(60)
        prow.addWidget(self.forge_len)
        prow.addWidget(QLabel("重复抑制"))
        self.forge_rep = QSpinBox(); self.forge_rep.setRange(10, 20); self.forge_rep.setValue(13)
        self.forge_rep.setToolTip("重复惩罚 ×10：13=1.3，越大越不易出现循环")
        prow.addWidget(self.forge_rep)
        g5l.addLayout(prow)
        btn_gen = QPushButton("生成")
        btn_gen.setObjectName("primary")
        btn_gen.clicked.connect(self.forge_gen_ui)
        g5l.addWidget(btn_gen)
        self.forge_output = QTextEdit()
        self.forge_output.setReadOnly(True)
        self.forge_output.setPlaceholderText("生成结果…")
        g5l.addWidget(self.forge_output, 1)
        rl.addWidget(g5, 1)

        root.addWidget(left, 1)
        root.addWidget(right, 1)
        return w

    def forge_choose_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择数据文件", "", "文本文件 (*.txt *.md *.json *.csv *.log);;所有文件 (*)")
        if path:
            self.forge_file_label.setText(path)
            self.forge_file_label.setProperty("path", path)

    def start_forge(self):
        zf = self._load_zforge()
        if zf is None:
            return
        data = None
        path = self.forge_file_label.property("path")
        text = self.forge_data_input.toPlainText().strip()
        if path:
            data = path
        elif text:
            data = text
        cat = self.forge_cat.currentText().split("（")[0]
        name = self.forge_name.text().strip() or "my_ai"
        sp = self.forge_spins
        self.forge_btn.setEnabled(False)
        self.forge_progress.show()
        self.forge_msg.setText("造模型中…（从随机权重开始，无预训练底座）")
        self.status_chip.setText("● 造模型中")

        def worker():
            try:
                cont = None
                if self.forge_continue.isChecked():
                    cont = str(Path(__file__).resolve().parent / "models" / "forged" /
                               f"{self.forge_name.text().strip() or 'my_ai'}.zai")
                    if not Path(cont).exists():
                        self.fsig.error.emit(f"增量训练需要已有模型 {cont.name}，请先造一次")
                        return
                merge = self.forge_merge.currentText().split("（")[0]
                stats = zf.forge(
                    data=data, category=cat, name=name,
                    epochs=sp["epochs"].value(), lr=sp["lr"].value() * 1e-4,
                    d_model=sp["d_model"].value(), n_heads=sp["heads"].value(),
                    n_layers=sp["layers"].value(), max_seq_len=sp["seq_len"].value(),
                    chunks=self.forge_chunks.value(), merge_strategy=merge,
                    continue_from=cont, device="auto",
                    progress_cb=lambda m: self.fsig.progress.emit(m),
                )
                self.fsig.done.emit(stats)
            except Exception as e:
                self.fsig.error.emit(f"{e}\n{traceback.format_exc()}")

        threading.Thread(target=worker, daemon=True).start()

    def on_forge_progress(self, msg):
        self.forge_msg.setText(msg)

    def on_forge_done(self, stats):
        self.forge_btn.setEnabled(True)
        self.forge_progress.hide()
        self.status_chip.setText("● 模型已造好")
        self.forge_msg.setText(
            f"✓ 完成 · {stats.get('device', 'CPU')} · 参数 {stats['params']:,} · "
            f"loss {stats['first_avg']} → {stats['best_avg']} · {stats['seconds']}s")
        self.forge_name_done = stats.get("name")
        try:
            zf = self._load_zforge(quiet=True)
            if zf:
                self.forged_model = zf.ZForgeModel(
                    Path(__file__).resolve().parent / "models" / "forged" / f"{stats['name']}.zai")
        except Exception:
            self.forged_model = None
        self.forge_info_ui()

    def on_forge_error(self, msg):
        self.forge_btn.setEnabled(True)
        self.forge_progress.hide()
        self.status_chip.setText("● 造模型失败")
        self.forge_msg.setText(f"✗ {msg.splitlines()[0] if msg else '错误'}")

    def _load_zforge(self, quiet=False):
        try:
            from app import zforge
            return zforge
        except ImportError:
            if not quiet:
                QMessageBox.warning(self, "不可用", "造模型需要完整 Python 环境（含 PyTorch）。")
            return None

    def _latest_forged(self):
        zf = self._load_zforge(quiet=True)
        if zf is None:
            return None
        try:
            return zf.ZForgeModel.latest()
        except FileNotFoundError:
            return None

    def forge_info_ui(self):
        m = self.forged_model or self._latest_forged()
        if m is None:
            self.forge_info_text.setPlainText("还没有自造模型 — 先点击「开始造模型」。")
            return
        info = m.info()
        c, t = info["config"], info["training"]
        lines = [
            f"名称: {info['name']}    架构: {info['architecture']}    算法: {info['algorithm']}",
            f"参数量: {info['params']:,}    词表: {info['vocab_size']}",
            f"结构: {c['n_layers']} 层 × {c['d_model']} 维 × {c['n_heads']} 头 × 序列 {c['max_seq_len']}",
            f"数据: {t.get('source', '—')}    字符 {t.get('chars', '—')}    样本 {t.get('samples', '—')}",
            f"训练: {t.get('epochs', '—')} 轮 / {t.get('steps', '—')} 步 / {t.get('seconds', '—')}s    "
            f"loss {t.get('first_avg', '—')} → {t.get('best_avg', '—')}",
            f"特殊 token: " + "  ".join(f"{k}={v}" for k, v in info["special_tokens"].items()),
        ]
        self.forge_info_text.setPlainText("\n".join(lines))

    def forge_gen_ui(self):
        m = self.forged_model or self._latest_forged()
        if m is None:
            QMessageBox.information(self, "提示", "请先造一个模型"); return
        prompt = self.forge_prompt.text().strip()
        out = m.generate(prompt, max_new=self.forge_len.value(),
                         temperature=self.forge_temp.value() / 10,
                         top_k=self.forge_topk.value(),
                         repetition_penalty=self.forge_rep.value() / 10)
        self.forge_output.setPlainText(out or "（空）")

    def build_result_panel(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("③ 生成 / 导出 / 销毁")
        gl = QVBoxLayout(g)
        gen_row = QHBoxLayout()
        gen_row.addWidget(QLabel("数量："))
        self.gen_n = QSpinBox(); self.gen_n.setRange(1, 1000); self.gen_n.setValue(30)
        gen_row.addWidget(self.gen_n)
        gen_row.addWidget(QLabel("种子："))
        self.gen_seed = QLineEdit(); self.gen_seed.setPlaceholderText("随机")
        gen_row.addWidget(self.gen_seed)
        gl.addLayout(gen_row)
        btn_gen = QPushButton("生成结果")
        btn_gen.clicked.connect(self.generate_ui)
        gl.addWidget(btn_gen)
        self.gen_output = QTextEdit()
        self.gen_output.setReadOnly(True)
        self.gen_output.setPlaceholderText("生成结果将显示在这里")
        gl.addWidget(self.gen_output, 1)
        gl.addWidget(QLabel("分块明细："))
        self.chunk_table = QTableWidget(0, 2)
        self.chunk_table.setHorizontalHeaderLabels(["分块", "样本数"])
        self.chunk_table.horizontalHeader().setStretchLastSection(True)
        self.chunk_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        gl.addWidget(self.chunk_table)
        exp_row = QHBoxLayout()
        b1 = QPushButton("导出参数"); b1.clicked.connect(lambda: self.export("params"))
        b2 = QPushButton("导出模型"); b2.clicked.connect(lambda: self.export("model"))
        exp_row.addWidget(b1); exp_row.addWidget(b2)
        gl.addLayout(exp_row)
        btn_destroy = QPushButton("✕ 销毁会话")
        btn_destroy.setObjectName("danger")
        btn_destroy.clicked.connect(self.destroy_ui)
        gl.addWidget(btn_destroy)
        lay.addWidget(g)
        return w

    def _slider(self, layout, row, label, mn, mx, val, step, float_=False):
        layout.addWidget(QLabel(label), row, 0)
        s = QSlider(Qt.Horizontal)
        s.setRange(int(mn / step), int(mx / step))
        s.setValue(int(val / step))
        lbl = QLabel(f"{val:.1f}" if float_ else str(val))
        lbl.setObjectName("hint")
        def on_change():
            v = s.value() * step
            lbl.setText(f"{v:.1f}" if float_ else str(int(v)))
        s.valueChanged.connect(on_change)
        layout.addWidget(s, row, 1)
        layout.addWidget(lbl, row, 2)
        return s

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择数据文件", "",
            "数据文件 (*.txt *.csv *.json *.log *.md *.dat);;所有文件 (*)")
        if path:
            self.file_label.setText(Path(path).name)
            try:
                text = Path(path).read_text(encoding="utf-8", errors="replace")
                self.text_input.setPlainText(text)
                if self.fmt_combo.currentText() == "auto":
                    idx = self.fmt_combo.findText(detect_format(Path(path).name, text))
                    if idx >= 0: self.fmt_combo.setCurrentIndex(idx)
            except Exception as e:
                QMessageBox.warning(self, "读取失败", str(e))

    def load_data_ui(self):
        text = self.text_input.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "提示", "请选择文件或粘贴内容"); return
        fmt = self.fmt_combo.currentText()
        if fmt == "auto": fmt = detect_format("", text)
        try:
            r = load_data(text, fmt)
        except Exception as e:
            QMessageBox.critical(self, "解析失败", str(e)); return
        self.tokens = r["tokens"]
        self.meta = r["meta"]
        self.fragments = []; self.merged = None
        self.data_info.setText(
            f"格式:{fmt}   token:{self.meta['token_count']}   唯一:{self.meta['unique_count']}")
        self.status_chip.setText("● 数据已载入")
        self.preview_table.setRowCount(min(100, len(self.tokens)))
        for i, t in enumerate(self.tokens[:100]):
            self.preview_table.setItem(i, 0, QTableWidgetItem(t))
        self.gen_output.clear()
        self.chart.set_data([])

    def collect_params(self):
        return {
            "chunk_count": self.s_chunk.value(),
            "repetition_penalty": round(self.s_rep.value() * 0.1, 2),
            "no_repeat_ngram": self.s_ngram.value(),
            "temperature": round(self.s_temp.value() * 0.1, 2),
            "train_epochs": self.s_epoch.value(),
            "merge_strategy": self.merge_combo.currentData(),
        }

    def start_train(self):
        if not self.tokens:
            QMessageBox.information(self, "提示", "请先载入数据"); return
        self.params = self.collect_params()
        mode = self.mode_combo.currentData()
        self.progress.setValue(0)
        self.train_msg.setText("开始训练…")
        self.status_chip.setText("● 训练中")

        def worker():
            try:
                self.fragments = []
                chunks = split_chunks(self.tokens, self.params["chunk_count"])
                total = len(chunks)
                for i, ch in enumerate(chunks):
                    frag = TRAINERS[mode](ch, self.params)
                    self.fragments.append(frag)
                    self.sig.progress.emit(int((i + 1) / total * 85),
                                           f"训练分块 {i+1}/{total}（{len(ch)} 样本）")
                merged = merge_fragments(self.fragments, self.params["merge_strategy"])
                self.sig.progress.emit(95, "计算分析指标…")
                self.sig.done.emit(merged)
            except Exception as e:
                self.sig.error.emit(f"{e}\n{traceback.format_exc()}")

        threading.Thread(target=worker, daemon=True).start()

    def on_progress(self, val, msg):
        self.progress.setValue(val)
        self.train_msg.setText(msg)

    def on_done(self, merged):
        self.merged = merged
        self.progress.setValue(100)
        self.train_msg.setText("训练完成，参数已合并")
        self.status_chip.setText("● 训练完成")
        self.chunk_table.setRowCount(len(self.fragments))
        for i, frag in enumerate(self.fragments):
            self.chunk_table.setItem(i, 0, QTableWidgetItem(f"分块 {i+1}"))
            self.chunk_table.setItem(i, 1, QTableWidgetItem(str(frag.get("sample_count", 0))))

        a = analyze(merged, self.tokens)
        self.metric_labels["vocab"].setText(str(a["vocab_size"]))
        self.metric_labels["samples"].setText(str(a["sample_count"]))
        self.metric_labels["entropy"].setText(str(a.get("entropy", "—")))
        self.metric_labels["frags"].setText(str(a["fragment_count"]))
        self.metric_labels["maxp"].setText(str(a.get("max_prob", a.get("score_range", ["—"])[-1])))
        self.metric_labels["diversity"].setText(str(a.get("token_diversity", "—")))
        self.chart.set_data(distribution_data(merged, 20))

        self.history.insert(0, f"{merged.get('kind')} · {a['vocab_size']}词 · {a['fragment_count']}块")
        self.history = self.history[:5]
        self.history_label.setText("  |  ".join(self.history))

    def on_error(self, msg):
        self.train_msg.setText("训练失败")
        self.status_chip.setText("● 错误")
        QMessageBox.critical(self, "错误", msg)

    def generate_ui(self):
        if not self.merged:
            QMessageBox.information(self, "提示", "请先完成训练"); return
        n = self.gen_n.value()
        seed_txt = self.gen_seed.text().strip()
        seed = int(seed_txt) if seed_txt.lstrip("-").isdigit() else None
        result = generate(self.merged, n, self.params, seed=seed)
        self.gen_output.setPlainText("  ".join(result))

    def export(self, kind):
        if not self.merged:
            QMessageBox.information(self, "提示", "请先完成训练"); return
        from app.config import EXPORT_DIR
        EXPORT_DIR.mkdir(exist_ok=True)
        if kind == "params":
            data = self.merged
            path, _ = QFileDialog.getSaveFileName(
                self, "保存参数", str(EXPORT_DIR / "zai_params.json"), "JSON (*.json)")
        else:
            data = {
                "model": "zai-merged", "kind": self.merged.get("kind"),
                "vocab": self.merged.get("vocab", []),
                "embedding": self.merged.get("embedding"),
                "score": self.merged.get("score"),
                "probs": self.merged.get("probs"),
            }
            path, _ = QFileDialog.getSaveFileName(
                self, "保存模型", str(EXPORT_DIR / "zai_model.json"), "JSON (*.json)")
        if path:
            Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            self.status_chip.setText(f"● 已导出 {Path(path).name}")

    def destroy_ui(self):
        reply = QMessageBox.question(self, "确认销毁",
                                     "销毁后当前会话的参数、临时文件与预设将被清除，确定吗？",
                                     QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.tokens = []; self.fragments = []; self.merged = None; self.meta = {}
            self.text_input.clear(); self.gen_output.clear()
            self.preview_table.setRowCount(0); self.chunk_table.setRowCount(0)
            self.progress.setValue(0); self.data_info.setText("数据信息：—")
            self.chart.set_data([])
            for lbl in self.metric_labels.values(): lbl.setText("—")
            import shutil
            shutil.rmtree(config.SESSION_DIR, ignore_errors=True)
            config.SESSION_DIR.mkdir(exist_ok=True)
            self.status_chip.setText("● 已销毁")
            QMessageBox.information(self, "完成", "会话已销毁，内存与磁盘已释放")

    def save_preset_ui(self):
        name, ok = QInputDialog.getText(self, "保存预设", "预设名称:")
        if ok and name.strip():
            data = self.collect_params()
            data["mode"] = self.mode_combo.currentData()
            preset_mod.save_preset(name.strip(), data)
            self.preset_combo.clear()
            self.preset_combo.addItems(preset_mod.list_presets())
            self.status_chip.setText(f"● 已保存预设 {name}")

    def load_preset_ui(self):
        name = self.preset_combo.currentText()
        if not name: return
        data = preset_mod.load_preset(name)
        if not data: return
        self.s_chunk.setValue(int(data.get("chunk_count", 4)))
        self.s_rep.setValue(int(data.get("repetition_penalty", 1.2) * 10))
        self.s_ngram.setValue(int(data.get("no_repeat_ngram", 2)))
        self.s_temp.setValue(int(data.get("temperature", 1.0) * 10))
        self.s_epoch.setValue(int(data.get("train_epochs", 5)))
        idx = self.merge_combo.findData(data.get("merge_strategy", "weighted"))
        if idx >= 0: self.merge_combo.setCurrentIndex(idx)
        idx = self.mode_combo.findData(data.get("mode", "statistical"))
        if idx >= 0: self.mode_combo.setCurrentIndex(idx)
        self.status_chip.setText(f"● 已加载预设 {name}")

    def selftest_ui(self):
        from app.selfcheck import run_checks
        results = run_checks()
        passed = sum(1 for _, ok, _ in results if ok)
        lines = [f"{'✓' if ok else '✗'} {name}: {note}" for name, ok, note in results]
        lines.append(f"\n共 {passed}/{len(results)} 项通过")
        QMessageBox.information(self, "ZAI 自检", "\n".join(lines))

    def delete_preset_ui(self):
        name = self.preset_combo.currentText()
        if not name: return
        preset_mod.delete_preset(name)
        self.preset_combo.clear()
        self.preset_combo.addItems(preset_mod.list_presets())

    def stylesheet(self):
        return """
        QWidget { background:#0f131a; color:#e6e8ec; font-family:'Segoe UI','Microsoft YaHei',sans-serif; font-size:13px; }
        QMainWindow { background:#0b0e14; }
        #title { font-size:30px; font-weight:bold; color:#5ad1ff; }
        #subtitle { color:#8892a0; font-size:12px; }
        #chip { color:#7fd1a8; background:#16251f; border:1px solid #244534; border-radius:12px; padding:4px 12px; }
        QGroupBox { border:1px solid #2a3140; border-radius:8px; margin-top:14px; padding-top:18px; font-weight:bold; color:#cdd6e4; background:#131922; }
        QGroupBox::title { subcontrol-origin:margin; left:12px; color:#5ad1ff; }
        QPushButton { background:#232b38; border:1px solid #38445a; border-radius:6px; padding:7px 12px; }
        QPushButton:hover { background:#2e3a4d; border-color:#5ad1ff; }
        QPushButton#primary { background:#2b8cbe; border-color:#3aa8e0; color:#fff; font-weight:bold; }
        QPushButton#primary:hover { background:#39a4d8; }
        QPushButton#ghost { background:transparent; border:1px solid #38445a; padding:3px 10px; color:#8892a0; }
        QPushButton#danger { background:#7a2b2b; border-color:#a83b3b; color:#fff; }
        QPushButton#danger:hover { background:#963535; }
        QLineEdit, QTextEdit, QComboBox, QSpinBox { background:#1a2029; border:1px solid #2f3949; border-radius:5px; padding:6px; color:#e6e8ec; }
        QComboBox::drop-down { border:none; }
        QSlider::groove:horizontal { height:4px; background:#2f3949; border-radius:2px; }
        QSlider::handle:horizontal { width:14px; height:14px; margin:-5px 0; background:#5ad1ff; border-radius:7px; }
        QProgressBar { border:1px solid #2f3949; border-radius:5px; text-align:center; background:#1a2029; }
        QProgressBar::chunk { background:#2b8cbe; border-radius:4px; }
        QTableWidget { background:#1a2029; border:1px solid #2f3949; border-radius:5px; gridline-color:#232c39; }
        QHeaderView::section { background:#232b38; border:none; padding:5px; color:#cdd6e4; }
        #hint { color:#8892a0; font-size:11px; }
        #metric { color:#5ad1ff; font-weight:bold; font-size:14px; }
        #historybar { background:#131922; border:1px solid #2a3140; border-radius:6px; padding:4px 8px; }
        QScrollBar:vertical { background:#131922; width:8px; border-radius:4px; }
        QScrollBar::handle:vertical { background:#38445a; border-radius:4px; min-height:20px; }
        """


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("ZAI")
    icon = ASSETS / "icon_256.png"
    if icon.exists(): app.setWindowIcon(QIcon(str(icon)))
    w = ZAIWindow()
    w.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
