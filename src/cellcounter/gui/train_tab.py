"""「学習」タブ：Cellpose の再学習（① 下書きを作る（任意）→ ② 学習用に整理 → ③ 学習 → ④ 評価）。

各作業は解析と同じく子プロセス（worker.train_task_entry）で実行するので、GUI は固まらず、停止もできる。
④ の評価は、学習しなくても単独で使える（評価する画像のフォルダとモデルを選ぶだけ）。
"""
from __future__ import annotations

import queue as queue_mod
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMenu, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QSplitter,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..config import TrainSettings
from ..segmenter import default_cellpose_model
from ..training import available_models, default_model_name, fmt_count, training_images
from . import worker

EVAL_COLUMNS = ["ファイル", "正解", "モデル", "差", "差 %", "比較モデル", "差", "差 %"]
# 合計の下に並べる指標（列名、表の見出し、桁、説明）。値は各モデルの「モデル」「比較モデル」の列に出す
EVAL_METRICS = [
    ("RMSE", "RMSE（個）", 2, "誤差の大きさ（個）。sqrt(平均((正解 − モデル)²))。大きな外れが強く効きます"),
    ("RMSPE_pct", "RMSPE（%）", 2, "誤差の大きさ（%）。sqrt(平均(PE²))、PE = (モデル − 正解) / 正解"),
    ("MeanPE_pct", "平均 PE（%）", 2, "系統的な偏り。PE の平均。＋ は数え過ぎ、− は数え漏れ（少なく数える）の傾向"),
    ("SDPE_pct", "PE の SD（%）", 2, "画像間の安定性。PE の標準偏差（n で割る）。RMSPE² = 平均PE² + SD²"),
    ("Slope0", "傾き（切片 0）", 4, "系統的な偏り。横軸 正解・縦軸 モデルの、原点を通る直線の傾き。1 なら比例して一致、"
                                  "1 より大きいと数え過ぎ"),
    ("R2_0", "R²（切片 0）", 4, "直線的な追従性。原点を通る直線への当てはまり（Excel の近似曲線で切片を 0 にしたときと同じ）"),
]


def _hint(text: str) -> QLabel:
    lb = QLabel(text)
    lb.setWordWrap(True)
    f = lb.font()
    f.setPointSizeF(f.pointSizeF() * 0.92)  # 色は変えない（ダークモードでも読めるように）
    lb.setFont(f)
    return lb


class TrainTab(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main  # MainWindow（推論の設定・GPU の有無・プロセスの起動方法を借りる）
        self.queue = main.ctx.Queue()
        self.proc = None
        self.stop_event = None
        self.task = ""
        self.out_dir: Path | None = None
        self.eval_labels: list[str] = []
        self.eval_csv_mode = False  # 正解を個数ファイルから取った（正解の重ね画像がない）
        self._build_ui()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(100)

    @property
    def running(self) -> bool:
        return self.proc is not None

    # ------------------------------------------------------------------ UI
    def _path_row(self, folder=True, placeholder="", title="フォルダを選択", filt="すべてのファイル (*)"):
        ed = QLineEdit()
        ed.setPlaceholderText(placeholder)
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(ed, 1)
        b = QPushButton("参照…")

        def browse():
            if folder:
                p = QFileDialog.getExistingDirectory(self, title, ed.text())
            else:
                p, _ = QFileDialog.getOpenFileName(self, title, ed.text(), filt)
            if p:
                ed.setText(p)

        b.clicked.connect(browse)
        h.addWidget(b)
        return ed, w

    def _build_ui(self):
        panel = QWidget()
        pv = QVBoxLayout(panel)

        # ① 下書きの書き出し
        g1 = QGroupBox("① 下書きを作る（任意）")
        f1 = QFormLayout(g1)
        f1.addRow(_hint("手順：1. 書き出す → 2. Cellpose で開いて間違いを直し Ctrl+S → ②へ\n"
                        "今のモデル（解析タブのモデルと設定）で輪郭の下書きを作り、直すだけで済むようにします。"
                        "Cellpose で一から輪郭をなぞった画像があるなら、①は飛ばして②から始めてください。"))
        self.ed_ex_in, row = self._path_row(title="画像フォルダを選択")
        self.ed_ex_in.setToolTip("学習に使いたい画像だけを入れたフォルダ（目安 10〜30 枚）。フォルダの画像はすべて書き出します")
        f1.addRow("画像フォルダ", row)
        self.ed_ex_out, row = self._path_row(title="書き出し先を選択")
        self.ed_ex_out.textChanged.connect(self._update_cellpose_button)
        self.ed_ex_out.setPlaceholderText("下書きを入れる新しいフォルダ")
        f1.addRow("書き出し先", row)
        self.btn_export = QPushButton("1. 書き出す")
        self.btn_export.clicked.connect(self._export)
        self.btn_cellpose = QPushButton("2. Cellpose で開いて直す")
        self.btn_cellpose.setToolTip("書き出した最初の画像を Cellpose で開きます。輪郭を直して Ctrl+S で保存し、"
                                     "← → キーで次の画像へ進みます")
        self.btn_cellpose.setEnabled(False)  # 書き出しが終わってから
        self.btn_cellpose.clicked.connect(self._open_cellpose)
        r1 = QHBoxLayout()
        r1.addStretch()
        r1.addWidget(self.btn_export)
        r1.addWidget(QLabel("→"))
        r1.addWidget(self.btn_cellpose)
        f1.addRow(r1)
        pv.addWidget(g1)

        # ② 学習用に整理
        g2 = QGroupBox("② 学習用に整理する")
        f2 = QFormLayout(g2)
        f2.addRow(_hint("Cellpose で保存した輪郭（<名前>_seg.npy）がある画像フォルダを選び、「整理する」→ ③へ。"
                        "保存していない下書きは使いません。一部をテスト用に取り分け、④の評価に使います。"
                        "評価用の画像を別に用意しているときは、テストの割合を 0 にします（評価用の画像はこのフォルダに入れない）。"))
        self.ed_col_in, row = self._path_row(title="正解付き画像のフォルダを選択")
        f2.addRow("正解付きフォルダ", row)
        self.ed_col_out, row = self._path_row(title="学習用フォルダを選択")
        self.ed_col_out.setPlaceholderText("学習用に新しく作るフォルダ")
        f2.addRow("学習用フォルダ", row)
        self.sp_test = QDoubleSpinBox()
        self.sp_test.setRange(0, 0.5)
        self.sp_test.setSingleStep(0.05)
        self.sp_test.setValue(0.2)
        self.sp_test.setToolTip("テスト用に取り分ける割合（学習には使わず、④の評価に使う）。既定 0.2。"
                               "評価用の画像を別に用意しているときは 0（全部を学習に使う）")
        f2.addRow("テストの割合", self.sp_test)
        self.btn_collect = QPushButton("整理する")
        self.btn_collect.clicked.connect(self._collect)
        r2 = QHBoxLayout()
        r2.addStretch()
        r2.addWidget(self.btn_collect)
        f2.addRow(r2)
        pv.addWidget(g2)

        # ③ 学習（Cellpose の GUI の train settings と同じ項目）
        d = TrainSettings()
        g3 = QGroupBox("③ 学習する")
        f3 = QFormLayout(g3)
        f3.addRow(_hint("②の学習用フォルダを選び、設定を確かめて「学習する」→ ④へ。"
                        "GPU（NVIDIA）がある PC で実行してください。CPU だと非常に時間がかかります。"))
        self.ed_tr_dir, row = self._path_row(title="学習用フォルダを選択")
        self.ed_tr_dir.textChanged.connect(self._refresh_train_list)
        f3.addRow("学習用フォルダ", row)
        self.cmb_base = QComboBox()
        self.cmb_base.setEditable(True)
        self.cmb_base.setToolTip("学習の出発点（Cellpose の initial model）。組み込みモデルと ~/.cellpose/models にある"
                                 "モデルから選ぶか、「参照…」で一覧にないモデルファイルを選びます。既定は Cellpose の既定（4.2 以降は cpsam_v2）")
        b_base = QPushButton("参照…")
        b_base.clicked.connect(self._browse_base)
        rb = QHBoxLayout()
        rb.addWidget(self.cmb_base, 1)
        rb.addWidget(b_base)
        f3.addRow("initial model", rb)
        self.refresh_models(select=d.base_model)
        self.ed_lr = QLineEdit(f"{d.learning_rate:g}")
        self.ed_lr.setToolTip("学習率。既定 1e-05")
        self.ed_wd = QLineEdit(f"{d.weight_decay:g}")
        self.ed_wd.setToolTip("既定 0.1")
        self.ed_epochs = QLineEdit(str(d.n_epochs))
        self.ed_epochs.setToolTip("学習の繰り返し回数。既定 100")
        self.ed_tr_name = QLineEdit(default_model_name())
        self.ed_tr_name.setToolTip("できるモデルの名前（英数字と _ -）。既定は Cellpose と同じ cp4_日付_時刻")
        f3.addRow("learning_rate", self.ed_lr)
        f3.addRow("weight_decay", self.ed_wd)
        f3.addRow("n_epochs", self.ed_epochs)
        f3.addRow("model_name", self.ed_tr_name)
        self.cb_install = QCheckBox("できたモデルを ~/.cellpose/models にコピー（名前だけで使える）")
        self.cb_install.setChecked(d.install)
        f3.addRow(self.cb_install)
        self.lb_train_list = QLabel("学習に使う画像: なし")
        self.train_list = QTableWidget(0, 2)
        self.train_list.setHorizontalHeaderLabels(["filenames", "# of masks"])
        self.train_list.verticalHeader().setVisible(False)
        self.train_list.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.train_list.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.train_list.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.train_list.setFixedHeight(150)
        f3.addRow(self.lb_train_list)
        f3.addRow(self.train_list)
        self.btn_train = QPushButton("学習する")
        self.btn_train.clicked.connect(self._train)
        r3 = QHBoxLayout()
        r3.addStretch()
        r3.addWidget(self.btn_train)
        f3.addRow(r3)
        pv.addWidget(g3)

        # ④ 評価
        g4 = QGroupBox("④ 評価する（学習しなくても使えます）")
        f4 = QFormLayout(g4)
        f4.addRow(_hint("画像をモデルで数え、正解の個数と並べます（「評価する」→ 右の表）。"
                        "評価する画像のフォルダには、②のテスト用フォルダ（学習用フォルダ\\test）か、別に用意した"
                        "評価用のフォルダを選びます。正解は、画像と同じフォルダの <名前>_seg.npy / <名前>_masks.tif か、"
                        "下の「正解の個数」の CSV（輪郭がなく、画像ごとの個数だけがあるとき。フォルダは画像だけで可）。"
                        "③の学習用フォルダの画像と同じ画像が混ざっていれば、警告が出ます。"
                        "表の合計の下に RMSE・RMSPE・平均 PE・PE の SD・傾き・R² が出ます（合否の判定はしません）。"))
        self.ed_ev_dir, row = self._path_row(title="評価する画像のフォルダを選択")
        self.ed_ev_dir.setToolTip("評価する画像のフォルダ（直下の画像を使います）。正解は、同じフォルダの "
                                  "<名前>_seg.npy / <名前>_masks.tif か、「正解の個数」の CSV。結果はこのフォルダの evaluation に保存")
        f4.addRow("評価する画像のフォルダ", row)
        self.ed_ev_csv, row = self._path_row(folder=False, title="正解の個数のファイル（CSV）を選択",
                                             filt="CSV (*.csv *.txt *.tsv);;すべてのファイル (*)")
        self.ed_ev_csv.setPlaceholderText("空欄 = 輪郭のファイル（_seg.npy / _masks.tif）から数える")
        self.ed_ev_csv.setToolTip("画像ごとの細胞の個数を書いた CSV（1 行目は見出し。1 列目 = 画像のファイル名、"
                                  "2 列目 = 個数。見出しが file / 画像 / ファイル名、count / 個数 / 細胞数 などなら列の順は自由）。"
                                  "指定すると、輪郭のファイルがあっても、この個数を正解にします。Excel では"
                                  "「CSV UTF-8」か「CSV（コンマ区切り）」で保存します")
        f4.addRow("正解の個数（任意）", row)
        self.ed_ev_model, row = self._path_row(folder=False, title="モデルを選択")
        self.ed_ev_model.setPlaceholderText("空欄 = Cellpose の既定のモデル／モデルの名前かパス")
        f4.addRow("モデル", row)
        self.cb_compare = QCheckBox("比較用のモデル")
        self.ed_ev_compare = QLineEdit(default_cellpose_model())
        self.ed_ev_compare.setEnabled(False)
        self.cb_compare.toggled.connect(self.ed_ev_compare.setEnabled)
        f4.addRow(self.cb_compare, self.ed_ev_compare)
        self.btn_eval = QPushButton("評価する")
        self.btn_eval.clicked.connect(self._evaluate)
        r4 = QHBoxLayout()
        r4.addStretch()
        r4.addWidget(self.btn_eval)
        f4.addRow(r4)
        pv.addWidget(g4)
        pv.addStretch()

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(380)

        # 右：評価の表とログ
        self.table = QTableWidget(0, len(EVAL_COLUMNS))
        self.table.setHorizontalHeaderLabels(EVAL_COLUMNS)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        # 列の幅は見出しの境目をドラッグで変えられる（境目のダブルクリックでその列を内容に合わせる）。
        # 手で変えるまでは、行が増えるたびに内容に合わせて広げる
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hh.setStretchLastSection(False)
        hh.setMinimumSectionSize(40)
        hh.setToolTip("見出しの境目をドラッグで列の幅を変えます。境目のダブルクリックでその列を内容に合わせ、"
                      "右クリックで全部の列を内容に合わせ直します")
        hh.sectionResized.connect(self._on_column_resized)
        hh.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        hh.customContextMenuRequested.connect(self._column_menu)
        self._auto_fit = True
        self._fitting = False
        self.table.doubleClicked.connect(self._open_overlay)
        self.table.setToolTip("ダブルクリックで、その画像の輪郭の重ね画像を開きます")
        self.lb_eval = QLabel("④の評価結果がここに表示されます（差 = モデル − 正解）")
        self.lb_eval.setWordWrap(True)
        tw = QWidget()
        tv = QVBoxLayout(tw)
        tv.setContentsMargins(0, 0, 0, 0)
        tv.addWidget(self.lb_eval)
        tv.addWidget(self.table, 1)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(20000)

        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(tw)
        right.addWidget(self.log_view)
        right.setSizes([420, 320])

        self.lb_status = QLabel("")
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop)
        self.btn_open = QPushButton("結果フォルダを開く")
        self.btn_open.clicked.connect(self._open_out)
        bottom = QHBoxLayout()
        bottom.addWidget(self.lb_status, 1)
        bottom.addWidget(self.btn_open)
        bottom.addWidget(self.btn_stop)

        # 左の設定と右の表・ログの境目もドラッグで動かせる
        body = QSplitter(Qt.Orientation.Horizontal)
        body.addWidget(scroll)
        body.addWidget(right)
        body.setChildrenCollapsible(False)
        body.setStretchFactor(1, 1)
        body.setSizes([520, 880])
        root = QVBoxLayout(self)
        root.addWidget(body, 1)
        root.addLayout(bottom)
        self._set_compare_columns(False)

    def refresh_models(self, select: str | None = None):
        """initial model の一覧を作り直す（学習でモデルが増えたときにも呼ぶ）。"""
        cur = select if select is not None else self.cmb_base.currentText()
        self.cmb_base.blockSignals(True)
        self.cmb_base.clear()
        try:
            names = available_models()
        except Exception:
            names = [default_cellpose_model()]
        self.cmb_base.addItems(names)
        i = self.cmb_base.findText(cur)
        if i >= 0:
            self.cmb_base.setCurrentIndex(i)
        else:
            self.cmb_base.setEditText(cur)
        self.cmb_base.blockSignals(False)

    def _browse_base(self):
        p, _ = QFileDialog.getOpenFileName(self, "出発点のモデルを選択", "", "すべてのファイル (*)")
        if p:
            self.cmb_base.setEditText(p)

    def _refresh_train_list(self):
        rows = []
        d = self.ed_tr_dir.text().strip()
        if d and Path(d).is_dir():
            try:
                rows = training_images(d)
            except Exception:
                rows = []
        self.train_list.setRowCount(len(rows))
        for i, (name, n) in enumerate(rows):
            self.train_list.setItem(i, 0, QTableWidgetItem(name))
            it = QTableWidgetItem()
            it.setData(Qt.ItemDataRole.DisplayRole, n)
            it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.train_list.setItem(i, 1, it)
        total = sum(n for _, n in rows)
        n_test = len(list((Path(d) / "test").glob("*_masks.tif"))) if d and (Path(d) / "test").is_dir() else 0
        self.lb_train_list.setText(f"学習に使う画像: {len(rows)} 枚（輪郭 {total} 個）／テスト用 {n_test} 枚"
                                   if rows else "学習に使う画像: なし（②で整理した学習用フォルダを指定）")

    def _set_compare_columns(self, show: bool):
        for c in range(5, 8):
            self.table.setColumnHidden(c, not show)

    # ------------------------------------------------------------------ 表の列の幅
    def _on_column_resized(self, *_):
        if not self._fitting:  # 手で幅を変えたら、以後は自動で広げない
            self._auto_fit = False

    def _fit_columns(self, force: bool = False):
        """列の幅を内容に合わせ、余った幅はファイル名の列に回す。手で変えた後は force のときだけ。"""
        if not (self._auto_fit or force):
            return
        self._fitting = True
        try:
            self.table.resizeColumnsToContents()
            hh = self.table.horizontalHeader()
            extra = self.table.viewport().width() - hh.length()
            if extra > 0:
                hh.resizeSection(0, hh.sectionSize(0) + extra)
        finally:
            self._fitting = False
        if force:
            self._auto_fit = True

    def _column_menu(self, pos):
        menu = QMenu(self)
        act = menu.addAction("列の幅を内容に合わせる")
        if menu.exec(self.table.horizontalHeader().mapToGlobal(pos)) == act:
            self._fit_columns(force=True)

    # ------------------------------------------------------------------ 実行
    def _settings_dict(self) -> dict:
        s = self.main._collect_settings()
        if not self.main.cb_gpu.isEnabled():
            s.use_gpu = False
        return s.to_dict()

    def _ready(self) -> bool:
        if self.running or self.main.running:
            QMessageBox.information(self, "CellCounter", "ほかの処理が終わってから実行してください")
            return False
        if not self.main.env_info.get("cellpose_import_ok"):
            QMessageBox.warning(self, "CellCounter", "Cellpose の環境チェックが終わっていないか、Cellpose が使えません")
            return False
        return True

    def _run(self, task: str, payload: dict, status: str, out_dir: Path | None = None):
        self.task = task
        self.out_dir = out_dir
        self.stop_event = self.main.ctx.Event()
        self.proc = self.main.ctx.Process(target=worker.train_task_entry,
                                          args=(task, payload, self.queue, self.stop_event), daemon=True)
        self.proc.start()
        self.lb_status.setText(status)
        self._set_buttons()
        self.main._set_running(self.main.running)  # 解析の開始ボタンを無効にする

    def _set_buttons(self):
        busy = self.running
        for b in (self.btn_export, self.btn_collect, self.btn_train, self.btn_eval):
            b.setEnabled(not busy)
        self.btn_stop.setEnabled(busy)
        self.btn_stop.setText("停止")

    def _need_dir(self, ed: QLineEdit, what: str) -> Path | None:
        p = ed.text().strip()
        if not p or not Path(p).is_dir():
            QMessageBox.warning(self, "CellCounter", f"{what}を指定してください")
            return None
        return Path(p)

    def _export(self):
        if not self._ready():
            return
        src = self._need_dir(self.ed_ex_in, "画像フォルダ")
        out = self.ed_ex_out.text().strip()
        if src is None:
            return
        if not out:
            QMessageBox.warning(self, "CellCounter", "書き出し先を指定してください")
            return
        from ..imagefile import list_images
        from ..training import MANY_IMAGES

        n = len(list_images(src))
        if n > MANY_IMAGES:
            ans = QMessageBox.question(
                self, "CellCounter",
                f"画像フォルダに {n} 枚あります。すべて書き出すと、Cellpose で確認・修正する手間が大きくなります"
                f"（目安 10〜30 枚）。\n\n使う画像だけを別のフォルダに入れてから書き出すこともできます。"
                f"\n\nこのまま {n} 枚を書き出しますか？")
            if ans != QMessageBox.StandardButton.Yes:
                return
        self.log(f"① 下書きの書き出しを開始（{n} 枚）")
        self._run("export", {"settings": self._settings_dict(), "input_dir": str(src), "out_dir": out},
                  "書き出し中…", Path(out))

    def _collect(self):
        if not self._ready():
            return
        src = self._need_dir(self.ed_col_in, "正解付きフォルダ")
        out = self.ed_col_out.text().strip()
        if src is None:
            return
        if not out:
            QMessageBox.warning(self, "CellCounter", "学習用フォルダを指定してください")
            return
        if Path(out).resolve() == src.resolve():
            QMessageBox.warning(self, "CellCounter", "学習用フォルダは、正解付きフォルダとは別のフォルダにしてください")
            return
        self.log("② 学習用に整理を開始")
        self._run("collect", {"dirs": [str(src)], "out_dir": out, "test_fraction": self.sp_test.value()},
                  "整理中…", Path(out))

    def _train(self):
        if not self._ready():
            return
        d = self._need_dir(self.ed_tr_dir, "学習用フォルダ")
        if d is None:
            return
        from ..training import parse_train_params

        try:
            lr, wd, epochs = parse_train_params(self.ed_lr.text(), self.ed_wd.text(), self.ed_epochs.text())
        except ValueError as e:
            QMessageBox.warning(self, "CellCounter", str(e))
            return
        gpu = bool(self.main.env_info.get("gpu_available"))
        ts = TrainSettings(train_dir=str(d), model_name=self.ed_tr_name.text().strip(),
                           base_model=self.cmb_base.currentText().strip() or default_cellpose_model(),
                           n_epochs=epochs, learning_rate=lr, weight_decay=wd,
                           use_gpu=gpu, install=self.cb_install.isChecked())
        from ..training import check_train_settings, train_warnings

        try:
            check_train_settings(ts)
            from ..segmenter import resolve_model

            resolve_model(ts.base_model)
        except Exception as e:
            QMessageBox.warning(self, "CellCounter", str(e))
            return
        warns = train_warnings(ts, gpu)
        if warns:
            ans = QMessageBox.question(self, "CellCounter", "\n\n".join(warns) + "\n\nこのまま学習しますか？")
            if ans != QMessageBox.StandardButton.Yes:
                return
        self.log(f"③ 学習を開始: {ts.model_name}（出発点 {ts.base_model}, {ts.n_epochs} エポック）")
        self._run("train", {"train_settings": ts.to_dict()}, "学習中…（ログに進み具合が出ます）", d)

    def _evaluate(self):
        if not self._ready():
            return
        d = self._need_dir(self.ed_ev_dir, "評価する画像のフォルダ")
        if d is None:
            return
        truth_csv = self.ed_ev_csv.text().strip()
        if truth_csv and not Path(truth_csv).is_file():
            QMessageBox.warning(self, "CellCounter", f"正解の個数のファイルがありません:\n{truth_csv}")
            return
        from ..segmenter import resolve_model
        from ..training import EVAL_DIR, model_label

        models = [self.ed_ev_model.text().strip()]
        if self.cb_compare.isChecked():
            models.append(self.ed_ev_compare.text().strip())
        for m in models:
            try:
                resolve_model(m)
            except FileNotFoundError as e:
                QMessageBox.warning(self, "CellCounter", str(e))
                return
        self.eval_labels = [model_label(m) for m in models]
        self.table.setRowCount(0)
        self._set_compare_columns(len(models) > 1)
        self.table.setHorizontalHeaderItem(2, QTableWidgetItem(self.eval_labels[0]))
        if len(models) > 1:
            self.table.setHorizontalHeaderItem(5, QTableWidgetItem(self.eval_labels[1]))
        self._fit_columns(force=True)
        self.lb_eval.setTextFormat(Qt.TextFormat.PlainText)
        self.lb_eval.setText("評価中…（差 = モデル − 正解）")
        self.log(f"④ 評価を開始: {', '.join(self.eval_labels)}")
        # ③の学習用フォルダの画像（学習に使った画像）が評価用に混ざっていないかも調べる
        train_dirs = [t for t in [self.ed_tr_dir.text().strip()] if t]
        self._run("evaluate", {"settings": self._settings_dict(), "test_dir": str(d), "models": models,
                               "train_dirs": train_dirs, "truth_csv": truth_csv},
                  "評価中…", d / EVAL_DIR)

    def _stop(self):
        if not self.running:
            return
        if self.stop_event is not None and not self.stop_event.is_set():
            self.stop_event.set()
            self.log("停止要求：区切りのよいところで止めます（もう一度押すと強制停止）")
            self.btn_stop.setText("強制停止")
            return
        self.terminate()

    def terminate(self):
        if self.proc is not None and self.proc.is_alive():
            from ..training import kill_tree

            kill_tree(self.proc.pid)  # 学習中の cellpose 子プロセスも一緒に止める
            self.proc.join(3)
            self.log("強制停止しました")
        self._finish()

    def _finish(self):
        self.proc = None
        self.stop_event = None
        self._set_buttons()
        self.main._set_running(self.main.running)

    # ------------------------------------------------------------------ イベント
    def _poll(self):
        for _ in range(200):
            try:
                kind, data = self.queue.get_nowait()
            except queue_mod.Empty:
                break
            self._handle(kind, data)
        if self.proc is not None and not self.proc.is_alive() and self.queue.empty():
            if self.proc.exitcode not in (0, None):
                self.log(f"処理が異常終了しました（終了コード {self.proc.exitcode}）")
                self.lb_status.setText("異常終了")
            self._finish()

    def _handle(self, kind: str, d: dict):
        if kind == "log":
            self.log(d["message"])
        elif kind == "eval_row":
            self._add_eval_row(d["row"])
        elif kind == "task_done":
            self._on_done(d["task"], d["result"])
        elif kind == "task_error":
            self.log(f"エラー: {d['message']}")
            self.lb_status.setText("エラー")
            if "停止しました" not in d["message"]:
                QMessageBox.warning(self, "CellCounter", d["message"])
        elif kind == "exit":
            if self.proc is not None:
                self.proc.join(5)
            self._finish()

    def _on_done(self, task: str, r: dict):
        if task == "export":
            self.log(f"① {r['written']} 枚を書き出しました: {r['out']}"
                     + (f"（確認済みで上書きしなかった画像 {r['kept']} 枚）" if r["kept"] else ""))
            self.log("→ 「2. Cellpose で開いて直す」で輪郭を直し、Ctrl+S で保存。← → キーで次の画像へ。"
                     "全部終わったら②へ")
            self.ed_col_in.setText(r["out"])
            self.lb_status.setText("書き出し完了")
            self.btn_cellpose.setEnabled(True)
            self.export_dir = Path(r["out"])
            ans = QMessageBox.question(self, "CellCounter",
                                       f"{len(r['written'])} 枚の下書きを書き出しました。\n\n"
                                       "続けて Cellpose で開いて直しますか？")
            if ans == QMessageBox.StandardButton.Yes:
                self._open_cellpose()
        elif task == "collect":
            self.log(f"② 学習用 {r['n_train']} 枚、テスト用 {r['n_test']} 枚: {r['out']}")
            if r["n_prefill"]:
                self.log(f"  保存していない下書き {r['n_prefill']} 枚は使いませんでした")
            if r["missing_image"]:
                self.log(f"  画像が見つからない _seg.npy: {', '.join(r['missing_image'])}")
            self.ed_tr_dir.setText(r["out"])
            self.ed_ev_dir.setText(str(Path(r["out"]) / "test") if r["n_test"] else "")
            if r.get("base_model") and r["base_model"] != default_cellpose_model():
                self.cmb_base.setEditText(r["base_model"])
            self._refresh_train_list()
            self.lb_status.setText("整理完了")
        elif task == "train":
            self.log(f"③ 学習完了: {r['model']}")
            self.log(f"→ ④で評価し、良ければ解析タブのモデル欄に「{r['name']}」と書いて使います")
            self.ed_ev_model.setText(r["name"] if self.cb_install.isChecked() else r["model"])
            self.cb_compare.setChecked(True)
            self.ed_ev_compare.setText(self.cmb_base.currentText().strip() or default_cellpose_model())
            self.refresh_models()
            self.ed_tr_name.setText(default_model_name())  # 次に学習するときに同じ名前にならないように
            self.lb_status.setText("学習完了")
        elif task == "evaluate":
            self._show_eval_summary(r)
            self.lb_status.setText("評価完了" if r["status"] == "completed" else "評価を停止")

    def _row_for(self, name: str) -> int:
        for i in range(self.table.rowCount()):
            if self.table.item(i, 0) and self.table.item(i, 0).text() == name:
                return i
        i = self.table.rowCount()
        self.table.insertRow(i)
        self._set(i, 0, name)
        return i

    def _set(self, row: int, col: int, v, bold=False):
        item = QTableWidgetItem()
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            item.setData(Qt.ItemDataRole.DisplayRole, v)
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        else:
            item.setText(str(v))
        if bold:
            f = item.font()
            f.setBold(True)
            item.setFont(f)
        self.table.setItem(row, col, item)

    def _add_eval_row(self, r: dict):
        k = self.eval_labels.index(r["Model"]) if r["Model"] in self.eval_labels else 0
        i = self._row_for(r["FileName"])
        self._set(i, 1, r["TrueCount"] if isinstance(r["TrueCount"], int) else round(r["TrueCount"], 2))
        base = 2 if k == 0 else 5
        self._set(i, base, r["PredCount"])
        self._set(i, base + 1, fmt_count(r["Diff"], True))
        self._set(i, base + 2, f"{r['Diff_pct']:+.1f}" if r["Diff_pct"] != "" else "-")
        self._fit_columns()

    def _show_eval_summary(self, r: dict):
        sums = r["summaries"]
        if not sums:
            return
        i = self.table.rowCount()
        self.table.insertRow(i)
        self._set(i, 0, "合計", bold=True)
        self._set(i, 1, sums[0]["TrueTotal"] if isinstance(sums[0]["TrueTotal"], int)
                  else round(sums[0]["TrueTotal"], 2), bold=True)
        for k, s in enumerate(sums[:2]):
            base = 2 if k == 0 else 5
            self._set(i, base, s["PredTotal"], bold=True)
            self._set(i, base + 1, fmt_count(s["Diff"], True), bold=True)
            self._set(i, base + 2, f"{s['Diff_pct']:+.1f}" if s["Diff_pct"] != "" else "-", bold=True)
        for key, title, digits, tip in EVAL_METRICS:
            i = self.table.rowCount()
            self.table.insertRow(i)
            self._set(i, 0, title)
            self.table.item(i, 0).setToolTip(tip)
            for k, s in enumerate(sums[:2]):
                v = s.get(key, "")
                self._set(i, 2 if k == 0 else 5, f"{v:.{digits}f}" if v != "" else "-")
                item = self.table.item(i, 2 if k == 0 else 5)
                item.setToolTip(tip)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._fit_columns()
        parts = [f"{s['Model']}: 正解 {fmt_count(s['TrueTotal'])} 個に対して {s['PredTotal']} 個"
                 f"（差 {fmt_count(s['Diff'], True)} 個" + (f", {s['Diff_pct']:+.1f}%" if s["Diff_pct"] != "" else "")
                 + (f", 画像ごとの差の平均 {s['MeanAbsDiff_pct']}%" if s["MeanAbsDiff_pct"] != "" else "")
                 + f"）{s['Seconds']} 秒" for s in sums]
        text = "　".join(parts)
        csv_mode = self.eval_csv_mode = r.get("truth_source") == "csv"
        if csv_mode:
            text += "\n正解 = 個数ファイルの個数（正解の重ね画像はありません）"
        if r["skipped"]:
            text += (f"\n個数ファイルに行がないため対象外: {len(r['skipped'])} 枚" if csv_mode
                     else f"\n正解がない（または下書きのまま）ため対象外: {len(r['skipped'])} 枚")
        if r.get("csv_extra"):
            text += f"\n個数ファイルにあるのに画像がない行: {len(r['csv_extra'])} 行（ログに名前）"
        n0 = sums[0]["Images"] - sums[0].get("PE_Images", sums[0]["Images"])
        if n0:
            text += f"\n正解が 0 個の画像 {n0} 枚は、RMSPE・平均 PE・PE の SD から除きました"
        text += ("\n差 = モデル − 正解（＋ は数え過ぎ、− は数え漏れ）。PE = 差 / 正解（＋ は数え過ぎ）。"
                 "指標の意味は名前にマウスを重ねると出ます。画像の行をダブルクリックで輪郭の重ね画像を開きます")
        ov = r.get("overlap") or []
        if ov:  # 学習に使った画像が評価用に混ざっている：表の上に赤字で知らせる
            import html
            names = ", ".join(e for e, _ in ov[:5]) + (" ほか" if len(ov) > 5 else "")
            warn = (f"注意: 学習に使った画像が {len(ov)} 枚含まれています（{names}）。"
                    "その画像では実際より良い数字が出ます")
            self.lb_eval.setTextFormat(Qt.TextFormat.RichText)
            self.lb_eval.setText(f"<b style='color:#c0392b'>{html.escape(warn)}</b><br>"
                                 + html.escape(text).replace("\n", "<br>"))
        else:
            self.lb_eval.setTextFormat(Qt.TextFormat.PlainText)
            self.lb_eval.setText(text)
        self.out_dir = Path(r["out_dir"])
        self.log(f"④ 評価完了: {r['out_dir']}（evaluation.csv, evaluation_summary.csv, 重ね画像）")

    def _open_overlay(self, index):
        name = self.table.item(index.row(), 0).text() if self.table.item(index.row(), 0) else ""
        if not self.out_dir or name == "合計" or name in {t for _, t, _, _ in EVAL_METRICS}:
            return
        from ..training import _safe

        col = index.column()
        label = self.eval_labels[1] if col >= 5 and len(self.eval_labels) > 1 else (
            self.eval_labels[0] if self.eval_labels and (col >= 2 or self.eval_csv_mode) else None)
        stem = Path(name).stem
        p = self.out_dir / (f"{stem}__{_safe(label)}.png" if label else f"{stem}__truth.png")
        if p.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def _open_out(self):
        if self.out_dir and Path(self.out_dir).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.out_dir)))

    def _update_cellpose_button(self):
        """書き出し先に下書きがあれば「2. Cellpose で開いて直す」を押せるようにする（前回の続きにも使える）。"""
        t = self.ed_ex_out.text().strip()
        self.export_dir = None
        self.btn_cellpose.setEnabled(bool(t) and Path(t).is_dir() and any(Path(t).glob("*_seg.npy")))

    def _first_draft(self) -> Path | None:
        from ..training import first_unconfirmed

        t = self.ed_ex_out.text().strip()
        d = getattr(self, "export_dir", None) or (Path(t) if t else None)
        return first_unconfirmed(d) if d is not None else None

    def _open_cellpose(self):
        from ..training import python_for_subprocess

        exe = Path(python_for_subprocess())
        w = exe.with_name("pythonw.exe")
        kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        first = self._first_draft()
        if first is not None:  # 最初の下書きを開いた状態で起動（← → で同じフォルダの次の画像へ）
            cmd = ["-c", "from cellpose.gui import gui; import sys; gui.run(image=sys.argv[1])", str(first)]
        else:
            cmd = ["-m", "cellpose"]
        try:
            subprocess.Popen([str(w if w.is_file() else exe), *cmd], **kw)
            self.log("Cellpose を起動しています（少し時間がかかります）。輪郭を直して Ctrl+S で保存し、"
                     "← → キーで次の画像へ進んでください")
        except Exception as e:
            QMessageBox.warning(self, "CellCounter", f"Cellpose を起動できません: {e}")

    def log(self, msg: str):
        self.log_view.appendPlainText(f"{datetime.now():%H:%M:%S}  {msg}")
