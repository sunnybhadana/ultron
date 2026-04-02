"""Ultron Dashboard — PyQt6 native desktop UI.

Shows: Skills, Health, Permissions, Voice control, Settings.

Install:
    pip install PyQt6

Launch:
    ultron ui
    # or directly:
    python -m ultron.ui.dashboard
"""

from __future__ import annotations

import atexit
import platform
import sys
import threading
from typing import Optional

# ── PyQt6 guard ───────────────────────────────────────────────────────────────
try:
    from PyQt6.QtCore import (
        Qt, QThread, pyqtSignal, QTimer, QSize, QPropertyAnimation,
        QEasingCurve, QPoint,
    )
    from PyQt6.QtGui import (
        QColor, QFont, QFontMetrics, QIcon, QPainter, QPalette,
        QPixmap, QLinearGradient, QBrush, QPen,
    )
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QPushButton, QFrame, QScrollArea, QStackedWidget,
        QTableWidget, QTableWidgetItem, QHeaderView, QProgressBar,
        QSlider, QComboBox, QSizePolicy, QSpacerItem, QGridLayout,
        QTextEdit, QLineEdit, QSplitter, QTabWidget, QCheckBox,
        QGroupBox, QAbstractItemView,
    )
    HAS_PYQT = True
except ImportError:
    HAS_PYQT = False


# ── Module-level worker registry ──────────────────────────────────────────────
# QThreads must NOT be destroyed while still running (Qt calls abort()).
# We keep strong Python references here so neither the GC nor Qt widget
# hierarchy teardown can collect a live thread.
# This atexit handler is registered *after* PyQt6's own atexit (LIFO order),
# so it runs *first* — all threads are joined before Qt starts tearing down.
_all_workers: list = []


def _register_worker(worker):
    """Track a QThread at module level; returns the worker for easy chaining."""
    _all_workers.append(worker)
    worker.finished.connect(
        lambda: _all_workers.remove(worker) if worker in _all_workers else None
    )
    return worker


def _shutdown_all_workers() -> None:
    """Gracefully stop every live worker before Qt/PyQt6 tears down.

    Registered with atexit *after* PyQt6 is imported, so it runs *before*
    PyQt6's cleanup_on_exit (Python atexit is LIFO).  That ordering guarantees
    no QThread destructor is called while the thread is still running.
    """
    for w in list(_all_workers):
        try:
            if w.isRunning():
                w.requestInterruption()   # ask thread to stop between steps
                w.quit()                  # stop Qt event loop if it has one
                w.wait(10_000)            # block up to 10 s for it to exit
        except Exception:
            pass


if HAS_PYQT:
    atexit.register(_shutdown_all_workers)


# ── Colour palette — Ultron dark theme ────────────────────────────────────────
C = {
    "bg":        "#0D1117",   # near-black background
    "surface":   "#161B22",   # card surface
    "border":    "#21262D",   # subtle border
    "accent":    "#00D4FF",   # electric cyan — primary accent
    "accent2":   "#7C3AED",   # violet — secondary accent
    "success":   "#3FB950",   # green
    "warning":   "#D29922",   # amber
    "error":     "#F85149",   # red
    "text":      "#E6EDF3",   # primary text
    "text_dim":  "#8B949E",   # muted text
    "hover":     "#1C2128",   # hover state
}

FONT_MONO = "JetBrains Mono, Consolas, Menlo, monospace"
FONT_SANS = "Inter, Segoe UI, SF Pro Display, sans-serif"


def _style(sheet: str) -> str:
    """Interpolate colour tokens into a stylesheet."""
    for k, v in C.items():
        sheet = sheet.replace(f"${k}", v)
    return sheet


# ══════════════════════════════════════════════════════════════════════════════
# Worker threads
# ══════════════════════════════════════════════════════════════════════════════

class DoctorWorker(QThread):
    """Runs `ultron doctor` checks in the background."""
    result_ready = pyqtSignal(object)   # emits DoctorReport

    def run(self):
        try:
            import ultron.doctor as doc
            report = doc.DoctorReport()
            checks = [
                doc.check_python,
                doc.check_platform,
                doc.check_packages,
                doc.check_config,
                doc.check_app_bundle,
                doc.check_macos_permissions,
                doc.check_screenshot,
                doc.check_keyboard,
                doc.check_tesseract,
                doc.check_git,
                doc.check_llm_connectivity,
                doc.check_vector_store,
                doc.check_embedder,
                doc.check_skill_library,
            ]
            for fn in checks:
                if self.isInterruptionRequested():
                    break          # honour shutdown request between steps
                try:
                    fn(report)
                except Exception as e:
                    report.warn(fn.__name__, f"Check error: {e}")
            self.result_ready.emit(report)
        except Exception as e:
            self.result_ready.emit(None)
        finally:
            self.quit()   # tell Qt the thread's event loop is done


class SkillsWorker(QThread):
    """Loads skills from the library in the background."""
    result_ready = pyqtSignal(list)

    def run(self):
        try:
            from ultron.agent.skill_library import SkillLibrary
            lib    = SkillLibrary()
            skills = lib.list_skills()
            self.result_ready.emit(skills)
        except Exception as e:
            self.result_ready.emit([])
        finally:
            self.quit()   # tell Qt the thread's event loop is done


# ══════════════════════════════════════════════════════════════════════════════
# Reusable widgets
# ══════════════════════════════════════════════════════════════════════════════

class Card(QFrame):
    """Rounded card widget with optional title."""

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setStyleSheet(_style("""
            QFrame#Card {
                background: $surface;
                border: 1px solid $border;
                border-radius: 10px;
            }
        """))

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(16, 14, 16, 14)
        self._layout.setSpacing(10)

        if title:
            lbl = QLabel(title)
            lbl.setStyleSheet(_style(
                "color: $text_dim; font-size: 11px; font-weight: 600; "
                "letter-spacing: 1px; text-transform: uppercase;"
            ))
            self._layout.addWidget(lbl)

    def layout(self) -> QVBoxLayout:
        return self._layout


class StatusBadge(QLabel):
    """Coloured pill badge: OK / WARN / FAIL / SKIP."""

    COLORS = {
        "ok":   ("#3FB950", "#0D1117"),
        "warn": ("#D29922", "#0D1117"),
        "fail": ("#F85149", "#0D1117"),
        "skip": ("#8B949E", "#0D1117"),
    }

    def __init__(self, status: str = "ok", parent=None):
        super().__init__(parent)
        self.set_status(status)

    def set_status(self, status: str):
        bg, fg = self.COLORS.get(status.lower(), self.COLORS["skip"])
        self.setText(status.upper())
        self.setStyleSheet(
            f"background: {bg}; color: {fg}; border-radius: 4px; "
            f"padding: 2px 7px; font-size: 10px; font-weight: 700;"
        )
        self.setFixedHeight(20)


class NavButton(QPushButton):
    """Sidebar navigation button."""

    def __init__(self, icon_text: str, label: str, parent=None):
        super().__init__(parent)
        self.setText(f"{icon_text}  {label}")
        self.setCheckable(True)
        self.setFlat(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(_style("""
            QPushButton {
                color: $text_dim;
                text-align: left;
                padding: 10px 16px;
                border-radius: 8px;
                font-size: 13px;
                border: none;
            }
            QPushButton:hover {
                background: $hover;
                color: $text;
            }
            QPushButton:checked {
                background: rgba(0,212,255,0.12);
                color: $accent;
                font-weight: 600;
            }
        """))


class PulsingDot(QWidget):
    """Animated glowing dot — shows voice agent state."""

    def __init__(self, color: str = C["accent"], parent=None):
        super().__init__(parent)
        self._color  = QColor(color)
        self._radius = 5
        self._alpha  = 255
        self._timer  = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._dir    = -1
        self.setFixedSize(20, 20)

    def start(self):
        self._timer.start(30)

    def stop(self):
        self._timer.stop()
        self._alpha = 255
        self.update()

    def set_color(self, hex_color: str):
        self._color = QColor(hex_color)
        self.update()

    def _tick(self):
        self._alpha += self._dir * 8
        if self._alpha <= 60:
            self._dir = 1
        elif self._alpha >= 255:
            self._dir = -1
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(self._color)
        color.setAlpha(self._alpha)
        p.setBrush(QBrush(color))
        p.setPen(Qt.PenStyle.NoPen)
        cx, cy = self.width() // 2, self.height() // 2
        p.drawEllipse(cx - self._radius, cy - self._radius,
                      self._radius * 2, self._radius * 2)


# ══════════════════════════════════════════════════════════════════════════════
# Pages
# ══════════════════════════════════════════════════════════════════════════════

class OverviewPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        # Header
        hdr = QLabel("🤖  Ultron Agent")
        hdr.setStyleSheet(_style(
            "color: $accent; font-size: 26px; font-weight: 700; "
            f"font-family: {FONT_SANS};"
        ))
        root.addWidget(hdr)

        sub = QLabel(f"Platform: {platform.system()} {platform.release()}  ·  "
                     f"Python {sys.version.split()[0]}")
        sub.setStyleSheet(_style("color: $text_dim; font-size: 12px;"))
        root.addWidget(sub)

        root.addSpacing(8)

        # Stats row
        stats_row = QHBoxLayout()
        stats_row.setSpacing(12)
        self._stat_skills = self._stat_card("Skills", "–", C["accent"])
        self._stat_health = self._stat_card("Health", "–", C["success"])
        self._stat_voice  = self._stat_card("Voice", "OFF", C["text_dim"])
        for w in [self._stat_skills, self._stat_health, self._stat_voice]:
            stats_row.addWidget(w)
        root.addLayout(stats_row)

        # Quick actions
        actions = Card("Quick Actions")
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        for label, cb in [
            ("▶  Run Agent",    self._noop),
            ("🩺  Doctor Check", self._noop),
            ("🎤  Voice Mode",   self._noop),
        ]:
            btn = QPushButton(label)
            btn.setStyleSheet(_style("""
                QPushButton {
                    background: $hover; border: 1px solid $border;
                    color: $text; border-radius: 8px;
                    padding: 8px 16px; font-size: 13px;
                }
                QPushButton:hover { background: $accent; color: #000; border-color: $accent; }
            """))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_row.addWidget(btn)
        btn_row.addStretch()
        actions.layout().addLayout(btn_row)
        root.addWidget(actions)

        # Recent activity placeholder
        activity = Card("Recent Activity")
        lbl = QLabel("No activity yet — run a skill or ask a question to get started.")
        lbl.setStyleSheet(_style("color: $text_dim; font-size: 13px;"))
        lbl.setWordWrap(True)
        activity.layout().addWidget(lbl)
        root.addWidget(activity)

        root.addStretch()

    def _stat_card(self, title: str, value: str, color: str) -> QFrame:
        f = Card()
        f.layout().setSpacing(4)
        v = QLabel(value)
        v.setStyleSheet(f"color: {color}; font-size: 28px; font-weight: 700;")
        t = QLabel(title)
        t.setStyleSheet(_style("color: $text_dim; font-size: 11px;"))
        f.layout().addWidget(v)
        f.layout().addWidget(t)
        return f

    def update_stats(self, skills: int, health: str, voice: str):
        # Update stat values — called from main window
        for attr, val, col in [
            ("_stat_skills", str(skills), C["accent"]),
            ("_stat_health", health, C["success"] if health == "OK" else C["error"]),
            ("_stat_voice",  voice,  C["accent"] if voice == "ON" else C["text_dim"]),
        ]:
            card = getattr(self, attr)
            card.layout().itemAt(0).widget().setText(val)
            card.layout().itemAt(0).widget().setStyleSheet(
                f"color: {col}; font-size: 28px; font-weight: 700;"
            )

    def _noop(self): pass


class SkillsPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        hdr_row = QHBoxLayout()
        hdr = QLabel("Skills Library")
        hdr.setStyleSheet(_style("color: $text; font-size: 20px; font-weight: 700;"))
        hdr_row.addWidget(hdr)
        hdr_row.addStretch()

        self._search = QLineEdit()
        self._search.setPlaceholderText("Search skills…")
        self._search.setFixedWidth(220)
        self._search.setStyleSheet(_style("""
            QLineEdit {
                background: $surface; border: 1px solid $border;
                border-radius: 8px; color: $text; padding: 6px 12px;
                font-size: 13px;
            }
            QLineEdit:focus { border-color: $accent; }
        """))
        self._search.textChanged.connect(self._filter)
        hdr_row.addWidget(self._search)

        refresh_btn = QPushButton("↻  Refresh")
        refresh_btn.setStyleSheet(_style("""
            QPushButton {
                background: transparent; border: 1px solid $border;
                color: $text_dim; border-radius: 8px; padding: 6px 12px;
                font-size: 12px;
            }
            QPushButton:hover { border-color: $accent; color: $accent; }
        """))
        refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        refresh_btn.clicked.connect(self.load_skills)
        hdr_row.addWidget(refresh_btn)
        root.addLayout(hdr_row)

        # Table
        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(
            ["Name", "Description", "Domain", "Parameters", "Success rate", "Tags"]
        )
        self._table.setStyleSheet(_style("""
            QTableWidget {
                background: $surface; border: 1px solid $border;
                border-radius: 10px; color: $text; font-size: 13px;
                gridline-color: $border;
            }
            QHeaderView::section {
                background: $bg; color: $text_dim; border: none;
                border-bottom: 1px solid $border; padding: 8px 12px;
                font-size: 11px; font-weight: 600; text-transform: uppercase;
            }
            QTableWidget::item { padding: 8px 12px; }
            QTableWidget::item:selected { background: rgba(0,212,255,0.15); }
        """))
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setAlternatingRowColors(True)
        root.addWidget(self._table)

        self._all_skills = []

    def load_skills(self):
        self._table.setRowCount(0)
        self._worker = _register_worker(SkillsWorker())   # parentless + tracked
        self._worker.result_ready.connect(self._populate)
        self._worker.start()

    def _populate(self, skills: list):
        self._all_skills = skills
        self._table.setRowCount(0)
        for s in skills:
            self._add_row(s)

    def _add_row(self, s):
        row = self._table.rowCount()
        self._table.insertRow(row)

        reliability = f"{s.reliability * 100:.0f}%" if (s.success_count + s.failure_count) > 0 else "n/a"
        cells = [
            s.name,
            s.description,
            s.domain,
            ", ".join(s.parameters) if s.parameters else "—",
            reliability,
            ", ".join(s.tags) if s.tags else "—",
        ]
        for col, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setForeground(QColor(C["text"]))
            self._table.setItem(row, col, item)

    def _filter(self, query: str):
        q = query.lower()
        for row in range(self._table.rowCount()):
            match = any(
                q in (self._table.item(row, col).text().lower() if self._table.item(row, col) else "")
                for col in range(self._table.columnCount())
            )
            self._table.setRowHidden(row, not match)


class HealthPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        hdr_row = QHBoxLayout()
        hdr = QLabel("System Health")
        hdr.setStyleSheet(_style("color: $text; font-size: 20px; font-weight: 700;"))
        hdr_row.addWidget(hdr)
        hdr_row.addStretch()

        self._run_btn = QPushButton("🩺  Run Doctor Check")
        self._run_btn.setStyleSheet(_style("""
            QPushButton {
                background: $accent; color: #000; border: none;
                border-radius: 8px; padding: 8px 18px; font-size: 13px; font-weight: 600;
            }
            QPushButton:hover { background: #00AACC; }
            QPushButton:disabled { background: $border; color: $text_dim; }
        """))
        self._run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._run_btn.clicked.connect(self._run_doctor)
        hdr_row.addWidget(self._run_btn)
        root.addLayout(hdr_row)

        self._summary = QLabel("Press 'Run Doctor Check' to scan your system.")
        self._summary.setStyleSheet(_style("color: $text_dim; font-size: 13px;"))
        root.addWidget(self._summary)

        # Scrollable results
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        self._results_widget = QWidget()
        self._results_layout = QVBoxLayout(self._results_widget)
        self._results_layout.setSpacing(6)
        self._results_layout.addStretch()

        scroll.setWidget(self._results_widget)
        root.addWidget(scroll)

    def _run_doctor(self):
        self._run_btn.setEnabled(False)
        self._run_btn.setText("Running…")
        self._summary.setText("Checking…")

        # Clear old results
        while self._results_layout.count() > 1:
            item = self._results_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self._worker = _register_worker(DoctorWorker())   # parentless + tracked
        self._worker.result_ready.connect(self._show_results)
        self._worker.finished.connect(lambda: self._run_btn.setEnabled(True))
        self._worker.start()

    def _show_results(self, report):
        self._run_btn.setEnabled(True)
        self._run_btn.setText("🩺  Run Doctor Check")

        if report is None:
            self._summary.setText("Doctor check failed to run.")
            return

        n_ok   = report.n_ok
        n_warn = report.n_warn
        n_fail = report.n_fail
        self._summary.setText(
            f"✓ {n_ok} passed   "
            f"{'⚠ ' + str(n_warn) + ' warnings   ' if n_warn else ''}"
            f"{'✗ ' + str(n_fail) + ' failed' if n_fail else ''}"
        )

        STATUS_COLOR = {"ok": C["success"], "warn": C["warning"], "fail": C["error"], "skip": C["text_dim"]}
        STATUS_ICON  = {"ok": "✓", "warn": "⚠", "fail": "✗", "skip": "–"}

        for check in report.checks:
            row = QFrame()
            row.setStyleSheet(_style("""
                QFrame { background: $surface; border: 1px solid $border;
                         border-radius: 8px; }
            """))
            rl = QHBoxLayout(row)
            rl.setContentsMargins(12, 8, 12, 8)
            rl.setSpacing(10)

            icon_lbl = QLabel(STATUS_ICON.get(check.status, "–"))
            icon_lbl.setStyleSheet(
                f"color: {STATUS_COLOR.get(check.status, C['text_dim'])}; "
                f"font-size: 14px; font-weight: 700;"
            )
            icon_lbl.setFixedWidth(18)
            rl.addWidget(icon_lbl)

            name_lbl = QLabel(check.name)
            name_lbl.setStyleSheet(_style("color: $text; font-size: 13px;"))
            name_lbl.setFixedWidth(280)
            rl.addWidget(name_lbl)

            msg_lbl = QLabel(check.message)
            msg_lbl.setStyleSheet(_style(
                f"color: {STATUS_COLOR.get(check.status, C['text_dim'])}; font-size: 13px;"
            ))
            msg_lbl.setWordWrap(True)
            rl.addWidget(msg_lbl, 1)

            if check.fix_cmd and check.status != "ok":
                fix_btn = QPushButton("Fix →")
                fix_btn.setStyleSheet(_style("""
                    QPushButton {
                        background: transparent; border: 1px solid $border;
                        color: $text_dim; border-radius: 6px;
                        padding: 3px 10px; font-size: 11px;
                    }
                    QPushButton:hover { border-color: $accent; color: $accent; }
                """))
                fix_btn.setFixedHeight(26)
                fix_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                fix_cmd = check.fix_cmd
                fix_btn.clicked.connect(lambda _, c=fix_cmd: self._open_fix(c))
                rl.addWidget(fix_btn)

            self._results_layout.insertWidget(self._results_layout.count() - 1, row)

    def _open_fix(self, cmd: str):
        import subprocess, platform
        try:
            if cmd.startswith("open ") and platform.system() == "Darwin":
                subprocess.Popen(cmd, shell=True)
            elif cmd.startswith("start ") and platform.system() == "Windows":
                subprocess.Popen(cmd, shell=True)
        except Exception:
            pass


class VoicePage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._voice_agent = None
        self._agent_thread = None
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        hdr = QLabel("Voice Control")
        hdr.setStyleSheet(_style("color: $text; font-size: 20px; font-weight: 700;"))
        root.addWidget(hdr)

        # Status card
        status_card = Card("Status")
        status_row = QHBoxLayout()

        self._dot = PulsingDot(C["text_dim"])
        status_row.addWidget(self._dot)

        self._status_lbl = QLabel("Voice agent is OFF")
        self._status_lbl.setStyleSheet(_style("color: $text_dim; font-size: 14px;"))
        status_row.addWidget(self._status_lbl)
        status_row.addStretch()

        self._toggle_btn = QPushButton("▶  Start Voice Agent")
        self._toggle_btn.setStyleSheet(_style("""
            QPushButton {
                background: $accent; color: #000; border: none;
                border-radius: 8px; padding: 8px 18px;
                font-size: 13px; font-weight: 600;
            }
            QPushButton:hover { background: #00AACC; }
        """))
        self._toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle_btn.clicked.connect(self._toggle_voice)
        status_row.addWidget(self._toggle_btn)

        status_card.layout().addLayout(status_row)
        root.addWidget(status_card)

        # Settings card
        settings_card = Card("Settings")

        lang_row = QHBoxLayout()
        lang_label = QLabel("Response language:")
        lang_label.setStyleSheet(_style("color: $text;"))
        lang_row.addWidget(lang_label)
        self._lang_combo = QComboBox()
        self._lang_combo.addItems(["Auto (Hindi + English)", "English only", "Hindi only"])
        self._lang_combo.setStyleSheet(_style("""
            QComboBox {
                background: $bg; border: 1px solid $border; color: $text;
                border-radius: 6px; padding: 4px 10px; font-size: 13px;
            }
            QComboBox::drop-down { border: none; }
            QComboBox QAbstractItemView {
                background: $surface; color: $text; border: 1px solid $border;
            }
        """))
        lang_row.addWidget(self._lang_combo)
        lang_row.addStretch()

        wake_row = QHBoxLayout()
        wake_info = QLabel(f"Wake word:  \"Ultron\"  ·  Shortcut: "
                           f"{'Cmd' if platform.system() == 'Darwin' else 'Ctrl'}+Shift+U")
        wake_info.setStyleSheet(_style("color: $text_dim; font-size: 13px;"))
        wake_row.addWidget(wake_info)

        for row in [lang_row, wake_row]:
            settings_card.layout().addLayout(row)
        root.addWidget(settings_card)

        # Transcript card
        transcript_card = Card("Live Transcript")
        self._transcript = QTextEdit()
        self._transcript.setReadOnly(True)
        self._transcript.setFixedHeight(180)
        self._transcript.setStyleSheet(_style(f"""
            QTextEdit {{
                background: $bg; border: 1px solid $border; color: $text;
                border-radius: 6px; font-family: {FONT_MONO}; font-size: 13px;
                padding: 8px;
            }}
        """))
        transcript_card.layout().addWidget(self._transcript)
        root.addWidget(transcript_card)

        root.addStretch()

    def _toggle_voice(self):
        if self._voice_agent and self._voice_agent.info["running"]:
            self._stop_voice()
        else:
            self._start_voice()

    def _start_voice(self):
        lang_map = {0: None, 1: "en", 2: "hi"}
        lang = lang_map.get(self._lang_combo.currentIndex())

        from ultron.voice.voice_agent import VoiceAgent
        self._voice_agent = VoiceAgent(language=lang)
        self._voice_agent.on_state_change(self._on_state)
        self._voice_agent.on_transcript(self._on_transcript)
        self._voice_agent.on_response(self._on_response)

        self._agent_thread = threading.Thread(
            target=self._voice_agent.start, kwargs={"block": True}, daemon=True
        )
        self._agent_thread.start()

        self._toggle_btn.setText("⏹  Stop Voice Agent")
        self._dot.set_color(C["accent"])
        self._dot.start()
        self._status_lbl.setText("Listening for 'Ultron'…")
        self._status_lbl.setStyleSheet(_style("color: $accent; font-size: 14px;"))

    def _stop_voice(self):
        if self._voice_agent:
            self._voice_agent.stop()
            self._voice_agent = None
        self._toggle_btn.setText("▶  Start Voice Agent")
        self._dot.stop()
        self._dot.set_color(C["text_dim"])
        self._status_lbl.setText("Voice agent is OFF")
        self._status_lbl.setStyleSheet(_style("color: $text_dim; font-size: 14px;"))

    def _on_state(self, state: str):
        colors = {
            "idle":      (C["accent"],   "Listening for 'Ultron'…"),
            "listening": (C["success"],  "🎤  Listening for command…"),
            "thinking":  (C["warning"],  "⏳  Processing…"),
            "speaking":  (C["accent2"],  "🔊  Speaking…"),
            "stopped":   (C["text_dim"], "Voice agent is OFF"),
        }
        color, text = colors.get(state, (C["text_dim"], state))
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet(f"color: {color}; font-size: 14px;")
        self._dot.set_color(color)

    def _on_transcript(self, text: str, lang: str):
        self._transcript.append(
            f'<span style="color: {C["text_dim"]}; font-size: 11px;">'
            f'[{lang.upper()}]</span> '
            f'<span style="color: {C["text"]};">{text}</span>'
        )

    def _on_response(self, text: str):
        self._transcript.append(
            f'<span style="color: {C["accent"]}; font-weight: 600;">Ultron: </span>'
            f'<span style="color: {C["text"]};">{text}</span>'
        )
        self._transcript.append("")


class SettingsPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        hdr = QLabel("Settings")
        hdr.setStyleSheet(_style("color: $text; font-size: 20px; font-weight: 700;"))
        root.addWidget(hdr)

        from ultron.config import UltronConfig

        env_card = Card("Configuration")
        grid = QGridLayout()
        grid.setSpacing(10)
        grid.setColumnStretch(1, 1)

        rows = [
            ("LLM Provider",   UltronConfig.LLM_PROVIDER),
            ("LLM Model",      UltronConfig.LLM_MODEL),
            ("Embedding Model", UltronConfig.EMBEDDING_MODEL),
            ("Vector Store",   UltronConfig.VECTOR_STORE),
            ("Chroma Dir",     UltronConfig.CHROMA_PERSIST_DIR),
            ("Screenshot Dir", UltronConfig.TOOLS_SCREENSHOT_DIR),
            ("Memory Enabled", str(UltronConfig.MEMORY_ENABLED)),
            ("Strict RAG",     str(UltronConfig.STRICT_RAG_MODE)),
        ]

        for i, (key, val) in enumerate(rows):
            k = QLabel(key)
            k.setStyleSheet(_style("color: $text_dim; font-size: 12px;"))
            v = QLabel(val)
            v.setStyleSheet(_style(f"color: $text; font-size: 12px; font-family: {FONT_MONO};"))
            v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(k, i, 0)
            grid.addWidget(v, i, 1)

        env_card.layout().addLayout(grid)
        root.addWidget(env_card)

        # App bundle card (macOS only)
        if platform.system() == "Darwin":
            bundle_card = Card("macOS App Bundle")
            info = QLabel(
                "Run Ultron as a proper macOS app so permissions are granted once.\n"
                "  python create_app_bundle.py --install"
            )
            info.setStyleSheet(_style(f"color: $text_dim; font-size: 13px; font-family: {FONT_MONO};"))
            info.setWordWrap(True)
            bundle_card.layout().addWidget(info)
            root.addWidget(bundle_card)

        root.addStretch()


# ══════════════════════════════════════════════════════════════════════════════
# Main Window
# ══════════════════════════════════════════════════════════════════════════════

class UltronDashboard(QMainWindow):
    """Main dashboard window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ultron Agent")
        self.setMinimumSize(1000, 640)
        self.resize(1200, 760)

        # Track every QThread we spawn so closeEvent can stop them all
        self._active_workers: list[QThread] = []

        self._apply_global_style()
        self._build_layout()
        self._load_data()

    def _track(self, worker: QThread) -> QThread:
        """Register a worker and auto-remove it once finished."""
        self._active_workers.append(worker)
        worker.finished.connect(lambda: self._active_workers.remove(worker)
                                if worker in self._active_workers else None)
        return worker

    def closeEvent(self, event):
        """Stop all background threads before letting Qt destroy the window.

        We also call _shutdown_all_workers() here so the window close path is
        clean even if the atexit handler hasn't fired yet.  The atexit handler
        is a safety net for abnormal exits (e.g. sys.exit from another thread).
        """
        # Signal every live worker to stop between its current step and the next
        for w in list(_all_workers):
            if w.isRunning():
                w.requestInterruption()
                w.quit()           # no-op if thread has no Qt event loop

        # Now wait for them — up to 10 s each (NSRunLoop calls can take a few s)
        for w in list(_all_workers):
            if w.isRunning():
                w.wait(10_000)

        # Also stop the voice page's agent thread if running
        if hasattr(self, "_voice_page"):
            self._voice_page._stop_agent()
        super().closeEvent(event)

    def _apply_global_style(self):
        self.setStyleSheet(_style(f"""
            QMainWindow, QWidget {{
                background: $bg;
                color: $text;
                font-family: {FONT_SANS};
            }}
            QScrollBar:vertical {{
                background: $bg; width: 6px; border-radius: 3px;
            }}
            QScrollBar::handle:vertical {{
                background: $border; border-radius: 3px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0;
            }}
        """))

    def _build_layout(self):
        central = QWidget()
        self.setCentralWidget(central)

        main_row = QHBoxLayout(central)
        main_row.setContentsMargins(0, 0, 0, 0)
        main_row.setSpacing(0)

        # ── Sidebar ────────────────────────────────────────────────────────────
        sidebar = QFrame()
        sidebar.setFixedWidth(190)
        sidebar.setStyleSheet(_style("""
            QFrame {
                background: $surface;
                border-right: 1px solid $border;
            }
        """))
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(12, 20, 12, 20)
        sb_layout.setSpacing(4)

        # Logo
        logo = QLabel("U L T R O N")
        logo.setStyleSheet(_style(
            "color: $accent; font-size: 13px; font-weight: 800; "
            "letter-spacing: 3px; padding: 4px 4px 16px 4px;"
        ))
        sb_layout.addWidget(logo)

        # Nav buttons
        pages = [
            ("⊞", "Overview",    0),
            ("◈", "Skills",      1),
            ("🩺", "Health",      2),
            ("🎤", "Voice",       3),
            ("⚙", "Settings",    4),
        ]

        self._nav_buttons: list[NavButton] = []
        for icon, label, idx in pages:
            btn = NavButton(icon, label)
            btn.clicked.connect(lambda checked, i=idx: self._switch_page(i))
            sb_layout.addWidget(btn)
            self._nav_buttons.append(btn)

        sb_layout.addStretch()

        # Version info
        ver = QLabel("v1.0.0  ·  " + platform.system())
        ver.setStyleSheet(_style("color: $text_dim; font-size: 10px; padding: 4px;"))
        sb_layout.addWidget(ver)

        main_row.addWidget(sidebar)

        # ── Content area ────────────────────────────────────────────────────────
        self._pages = QStackedWidget()

        self._overview_page  = OverviewPage()
        self._skills_page    = SkillsPage()
        self._health_page    = HealthPage()
        self._voice_page     = VoicePage()
        self._settings_page  = SettingsPage()

        for page in [
            self._overview_page, self._skills_page, self._health_page,
            self._voice_page, self._settings_page,
        ]:
            self._pages.addWidget(page)

        main_row.addWidget(self._pages)

        # Select Overview by default
        self._switch_page(0)

    def _switch_page(self, index: int):
        self._pages.setCurrentIndex(index)
        for i, btn in enumerate(self._nav_buttons):
            btn.setChecked(i == index)

    def _load_data(self):
        """Load skills in the background on startup."""
        worker = _register_worker(SkillsWorker())   # parentless + tracked
        worker.result_ready.connect(
            lambda skills: self._overview_page.update_stats(len(skills), "?", "OFF")
        )
        worker.result_ready.connect(self._skills_page._populate)
        self._track(worker).start()


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def launch():
    """Launch the Ultron dashboard. Called by `ultron ui`."""
    if not HAS_PYQT:
        print("PyQt6 not installed. Run:  pip install PyQt6")
        sys.exit(1)

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Ultron Agent")
    app.setOrganizationName("Ultron")

    win = UltronDashboard()
    win.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    launch()
