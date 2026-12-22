"""表（QTableWidget）の列の幅を手で変えられるようにする共通の部品。

- 見出しの境目をドラッグで列の幅を変える（境目のダブルクリックでその列を内容に合わせる）
- 見出しの右クリック →「列の幅を内容に合わせる」で全部の列を自動の幅に戻す
- 手で変えるまでは、行が増えるたびに内容に合わせて広げ、余った幅は stretch_col の列に回す
- 手で変えたあとは、その幅のまま（新しく実行するときに fit(force=True) で自動に戻す）
"""
from __future__ import annotations

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QHeaderView, QMenu, QTableWidget

FIT_LABEL = "列の幅を内容に合わせる"
HEADER_TIP = ("見出しの境目をドラッグで列の幅を変えます。境目のダブルクリックでその列を内容に合わせ、"
              "右クリックで全部の列を内容に合わせ直します")


class ColumnFitter(QObject):
    """table の列の幅を、手で変えられる（Interactive）＋内容に合わせる、にする。"""

    def __init__(self, table: QTableWidget, stretch_col: int | None = 0, min_width: int = 40):
        super().__init__(table)
        self.table = table
        self.stretch_col = stretch_col
        self.auto = True
        self._fitting = False
        hh = table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hh.setStretchLastSection(False)
        hh.setMinimumSectionSize(min_width)
        hh.setToolTip(HEADER_TIP)
        hh.sectionResized.connect(self._on_resized)
        hh.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        hh.customContextMenuRequested.connect(self._menu)

    def _on_resized(self, *_):
        if not self._fitting:  # 手で幅を変えたら、以後は自動で広げない
            self.auto = False

    def fit(self, force: bool = False):
        """列の幅を内容に合わせ、余った幅は stretch_col に回す。手で変えた後は force のときだけ。"""
        if not (self.auto or force):
            return
        self._fitting = True
        try:
            t = self.table
            t.resizeColumnsToContents()
            hh = t.horizontalHeader()
            c = self.stretch_col
            if c is not None and not t.isColumnHidden(c):
                extra = t.viewport().width() - hh.length()
                if extra > 0:
                    hh.resizeSection(c, hh.sectionSize(c) + extra)
        finally:
            self._fitting = False
        if force:
            self.auto = True

    def _menu(self, pos):
        menu = QMenu(self.table)
        act = menu.addAction(FIT_LABEL)
        if menu.exec(self.table.horizontalHeader().mapToGlobal(pos)) == act:
            self.fit(force=True)
