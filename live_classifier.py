"""
LIVE EEG GUI with real-time artifact classification.

Same light-theme design as live_eeg_qt.py and classify_recording.py.

Features:
  - Live raw EEG plot (14 channels)
  - Big prediction banner (color-coded per class) updating every 1 second
  - Class probability bars
  - Per-class rolling history strip (last 60 predictions)
  - Recording with naming dialog
  - "Test This File" → opens a saved CSV's prediction timeline

Requires:
  - CyKit running on 127.0.0.1:54123
  - Trained model at trained_model/model.pt + classes.json + norm_stats.npz
"""

# ============================================================
# DLL FIX FOR TORCH ON WINDOWS UNDER VS CODE DEBUGGER — must run before any other import
# ============================================================
import os
import sys

if sys.platform == "win32":
    _torch_lib = os.path.join(
        os.path.dirname(sys.executable),
        "Lib", "site-packages", "torch", "lib"
    )
    if os.path.isdir(_torch_lib):
        try:
            os.add_dll_directory(_torch_lib)
        except Exception:
            pass

# ============================================================
# Imports
# ============================================================
import socket
import threading
import time
import csv
import struct
import json
import re
from collections import deque
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from scipy import signal as scipy_signal
import pywt

import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from PyQt5 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg


# ====================== CONFIG ======================
RECORDINGS_DIR = Path(__file__).resolve().parent / 'recordings'
MODEL_DIR = Path(__file__).resolve().parent / 'trained_model'

HOST = '127.0.0.1'
PORT = 54123
FS = 256

WINDOW_SEC = 15
BUFFER_SIZE = FS * WINDOW_SEC

STACK_SEC = 6.0
STACK_LEN = int(STACK_SEC * FS)
PRED_INTERVAL_MS = 1000
HISTORY_LEN = 60  # how many recent predictions to keep on the strip

CHANNEL_NAMES = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
                 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']

CYKIT_TO_EMOTIV = [2, 3, 0, 1, 4, 5, 6, 7, 8, 9, 12, 13, 10, 11]

LOWCUT, HIGHCUT, NOTCH_FREQ = 0.5, 40.0, 50.0
ASR_Z_THRESH, ASR_WIN_SEC = 5.0, 1.0
WAVELET_NAME, WAVELET_LEVEL = "db4", 3


# ====================== THEME ======================
THEME = {
    'bg':            '#fafafa',
    'surface':       '#ffffff',
    'surface_alt':   '#f4f4f5',
    'border':        '#e4e4e7',
    'border_strong': '#d4d4d8',
    'text':          '#18181b',
    'text_muted':    '#71717a',
    'text_dim':      '#a1a1aa',
    'primary':       '#4f46e5',
    'primary_dim':   '#6366f1',
    'primary_bg':    '#eef2ff',
    'success':       '#10b981',
    'success_bg':    '#ecfdf5',
    'danger':        '#dc2626',
    'danger_bg':     '#fef2f2',
    'warning':       '#d97706',
    'warning_bg':    '#fffbeb',
    'info':          '#7c3aed',
    'info_bg':       '#f5f3ff',
}

CLASS_COLORS = {
    'baseline':         '#71717a',
    'blink':            '#0ea5e9',
    'head_movement':    '#ea580c',
    'jaw_clench':       '#a855f7',
    'eyebrow_movement': '#10b981',
    'eye_movement':     '#d97706',
}
CLASS_EMOJI = {
    'baseline':         '💤',
    'blink':            '👁',
    'head_movement':    '↔',
    'jaw_clench':       '🦷',
    'eyebrow_movement': '🤨',
    'eye_movement':     '👀',
}

COLORS = [
    (39, 39, 42), (16, 185, 129), (14, 165, 233), (217, 119, 6),
    (220, 38, 38), (5, 150, 105), (180, 83, 9), (219, 39, 119),
    (13, 148, 136), (101, 163, 13), (37, 99, 235), (147, 51, 234),
    (234, 88, 12), (124, 58, 237),
]
COLORS_HEX = ['#%02x%02x%02x' % c for c in COLORS]

SPACING = 200
LINE_WIDTH = 1.8

RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)


# ====================== GLOBAL STYLESHEET ======================
GLOBAL_QSS = f"""
QMainWindow, QWidget {{
    background-color: {THEME['bg']};
    color: {THEME['text']};
    font-family: 'Inter', 'Segoe UI', 'San Francisco', -apple-system, sans-serif;
    font-size: 13px;
}}

QLabel {{
    color: {THEME['text']};
    background: transparent;
}}

QGroupBox {{
    background-color: {THEME['surface']};
    border: 1px solid {THEME['border']};
    border-radius: 10px;
    margin-top: 12px;
    padding-top: 14px;
    font-weight: 600;
    color: {THEME['text_muted']};
    font-size: 11px;
    letter-spacing: 1.2px;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 8px;
    margin-left: 10px;
    background-color: {THEME['bg']};
}}

QPushButton {{
    background-color: {THEME['surface']};
    color: {THEME['text']};
    border: 1px solid {THEME['border_strong']};
    border-radius: 6px;
    padding: 9px 16px;
    font-size: 13px;
    font-weight: 500;
}}

QPushButton:hover {{
    background-color: {THEME['surface_alt']};
    border-color: {THEME['text_dim']};
}}

QPushButton:disabled {{
    color: {THEME['text_dim']};
    background-color: {THEME['surface_alt']};
}}

QProgressBar {{
    background-color: {THEME['surface_alt']};
    border: 1px solid {THEME['border']};
    border-radius: 6px;
    height: 14px;
    text-align: center;
    color: {THEME['text']};
    font-size: 10px;
    font-weight: 600;
}}

QToolTip {{
    background-color: {THEME['text']};
    color: {THEME['surface']};
    border: none;
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 12px;
}}

QLineEdit {{
    background-color: {THEME['surface']};
    border: 1px solid {THEME['border_strong']};
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 13px;
    color: {THEME['text']};
}}

QLineEdit:focus {{
    border-color: {THEME['primary']};
}}

QScrollArea {{
    border: none;
    background-color: {THEME['bg']};
}}
"""


# ============== PREPROCESSING (must match data_pipeline.py) ==============

def apply_bandpass(data, fs=FS, low=LOWCUT, high=HIGHCUT):
    sos_hp = scipy_signal.butter(4, low, btype='highpass', fs=fs, output='sos')
    sos_lp = scipy_signal.butter(4, high, btype='lowpass', fs=fs, output='sos')
    out = scipy_signal.sosfiltfilt(sos_hp, data, axis=1)
    out = scipy_signal.sosfiltfilt(sos_lp, out, axis=1)
    return out

def apply_notch(data, fs=FS, freq=NOTCH_FREQ):
    b, a = scipy_signal.iirnotch(freq, Q=30, fs=fs)
    return scipy_signal.filtfilt(b, a, data, axis=1)

def apply_average_reference(data):
    return data - data.mean(axis=0, keepdims=True)

def apply_asr(data, fs=FS, z_thresh=ASR_Z_THRESH, win_sec=ASR_WIN_SEC):
    n_channels, n_times = data.shape
    win_len = int(win_sec * fs)
    if win_len <= 0 or win_len > n_times:
        return data
    cleaned = data.copy()
    for ch in range(n_channels):
        x = data[ch, :]
        n_win = n_times // win_len
        if n_win < 2:
            continue
        rms_vals = np.array([
            np.sqrt(np.mean(x[w*win_len:(w+1)*win_len]**2))
            for w in range(n_win)
        ])
        median_rms = np.median(rms_vals)
        mad_rms = np.median(np.abs(rms_vals - median_rms)) + 1e-8
        z_scores = (rms_vals - median_rms) / mad_rms
        for w in range(n_win):
            if z_scores[w] > z_thresh:
                s, e = w*win_len, (w+1)*win_len
                factor = median_rms / (rms_vals[w] + 1e-8)
                cleaned[ch, s:e] = x[s:e] * factor
    return cleaned

def apply_wavelet(data, wavelet=WAVELET_NAME, level=WAVELET_LEVEL):
    n_channels, n_times = data.shape
    out = np.zeros_like(data)
    for ch in range(n_channels):
        x = data[ch, :]
        coeffs = pywt.wavedec(x, wavelet, level=level)
        detail = coeffs[-1]
        sigma = np.median(np.abs(detail)) / 0.6745 if detail.size > 0 else 0.0
        if sigma == 0:
            out[ch, :] = x
            continue
        uth = sigma * np.sqrt(2 * np.log(len(x)))
        new_coeffs = [coeffs[0]] + [
            pywt.threshold(c, value=uth, mode="soft") for c in coeffs[1:]
        ]
        x_rec = pywt.waverec(new_coeffs, wavelet)
        out[ch, :] = x_rec[:n_times]
    return out

def preprocess_window(data, norm_mean=None, norm_std=None, fs=FS, adaptive=True):
    x = apply_bandpass(data, fs)
    x = apply_notch(x, fs)
    x = apply_average_reference(x)
    x = apply_asr(x, fs)
    x = apply_wavelet(x)
    if adaptive:
        m = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True)
        sd[sd == 0] = 1.0
        x = (x - m) / sd
    else:
        x = (x - norm_mean[:, None]) / norm_std[:, None]
    return x.astype(np.float32)


# ============== MODEL ==============

class CNNTransformerClassifier(nn.Module):
    def __init__(self, n_channels=14, n_samples=1536, n_classes=6):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_channels, 24, 7, stride=2, padding=3),
            nn.BatchNorm1d(24), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(24, 48, 5, stride=2, padding=2),
            nn.BatchNorm1d(48), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(48, 64, 3, stride=1, padding=1),
            nn.BatchNorm1d(64), nn.ReLU(),
        )
        enc = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128,
            dropout=0.4, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(64, 32),
            nn.ReLU(), nn.Dropout(0.4), nn.Linear(32, n_classes),
        )

    def forward(self, x):
        feat = self.cnn(x)
        feat = feat.permute(0, 2, 1)
        feat = self.transformer(feat)
        feat = feat.mean(dim=1)
        return self.classifier(feat)


# ============== STATE ==============

buffers = [deque([0.0]*BUFFER_SIZE, maxlen=BUFFER_SIZE) for _ in range(14)]
buffer_lock = threading.Lock()
is_recording = False
recorded_data = []
recording_lock = threading.Lock()
last_saved_file = [None]
connection_ok = [False]


def tcp_reader():
    sock = None
    for attempt in range(15):
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect((HOST, PORT))
            print(f"✓ Connected to CyKit at {HOST}:{PORT}")
            connection_ok[0] = True
            break
        except OSError:
            sock.close()
            sock = None
            print(f"Waiting for CyKit... (attempt {attempt+1}/15)")
            time.sleep(1)

    if sock is None:
        print("✗ Could not connect to CyKit.")
        return

    BPS = 14 * 4
    buf = b''
    while True:
        try:
            data = sock.recv(4096)
            if not data:
                break
            buf += data
            while len(buf) >= BPS:
                sample_bytes = buf[:BPS]
                buf = buf[BPS:]
                try:
                    eeg_values = list(struct.unpack('>14f', sample_bytes))
                    remapped = [eeg_values[CYKIT_TO_EMOTIV[i]] for i in range(14)]
                    with buffer_lock:
                        for i in range(14):
                            buffers[i].append(remapped[i])
                    if is_recording:
                        recorded_data.append([time.time()] + remapped)
                except struct.error:
                    continue
        except Exception as e:
            print(f"Reader error: {e}")
            break
    connection_ok[0] = False
    sock.close()


# ============== STATUS DOT ==============

class StatusDot(QtWidgets.QWidget):
    def __init__(self, color=THEME['success'], size=10, pulse=False):
        super().__init__()
        self.setFixedSize(size, size)
        self._color = QtGui.QColor(color)
        self._pulse = pulse
        self._pulse_value = 1.0
        self._direction = -1
        if pulse:
            self.timer = QtCore.QTimer()
            self.timer.timeout.connect(self._tick)
            self.timer.start(33)

    def set_color(self, color, pulse=False):
        self._color = QtGui.QColor(color)
        self._pulse = pulse
        if pulse and not hasattr(self, 'timer'):
            self.timer = QtCore.QTimer()
            self.timer.timeout.connect(self._tick)
            self.timer.start(33)
        elif not pulse and hasattr(self, 'timer'):
            self.timer.stop()
            self._pulse_value = 1.0
        self.update()

    def _tick(self):
        self._pulse_value += self._direction * 0.06
        if self._pulse_value <= 0.4:
            self._pulse_value = 0.4
            self._direction = 1
        elif self._pulse_value >= 1.0:
            self._pulse_value = 1.0
            self._direction = -1
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        c = QtGui.QColor(self._color)
        if self._pulse:
            c.setAlphaF(self._pulse_value)
        painter.setBrush(QtGui.QBrush(c))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawEllipse(0, 0, self.width(), self.height())


# ============== HISTORY STRIP ==============

class HistoryStrip(QtWidgets.QWidget):
    """Rolling colored strip showing the last N predictions left→right."""

    def __init__(self, max_len=HISTORY_LEN):
        super().__init__()
        self.history = deque(maxlen=max_len)  # list of (class_name, confidence)
        self.max_len = max_len
        self.setMinimumHeight(48)
        self.setMouseTracking(True)
        self.hover_idx = None

    def push(self, cls_name, confidence):
        self.history.append((cls_name, confidence))
        self.update()

    def clear(self):
        self.history.clear()
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)

        w, h = self.width(), self.height()

        # Background
        painter.setBrush(QtGui.QBrush(QtGui.QColor(THEME['surface_alt'])))
        painter.setPen(QtGui.QPen(QtGui.QColor(THEME['border']), 1))
        painter.drawRoundedRect(0, 0, w-1, h-1, 6, 6)

        if not self.history:
            painter.setPen(QtGui.QColor(THEME['text_dim']))
            font = QtGui.QFont('Inter', 10)
            painter.setFont(font)
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter,
                              "No predictions yet — waiting for the first window…")
            return

        # Tile width — anchor on the right (newest), so older slides off the left
        tile_w = max(6, w / self.max_len)
        n = len(self.history)
        # Draw oldest first (leftmost), newest at right edge
        x_start = w - n * tile_w

        painter.setPen(QtCore.Qt.NoPen)
        for i, (cls_name, conf) in enumerate(self.history):
            color = QtGui.QColor(CLASS_COLORS.get(cls_name, '#999'))
            color.setAlphaF(0.4 + 0.6 * conf)  # higher conf = more vivid
            painter.setBrush(QtGui.QBrush(color))
            x = x_start + i * tile_w
            painter.drawRect(QtCore.QRectF(x, 4, tile_w - 1, h - 8))


# ============== TEST FILE WINDOW (matches design) ==============

class TestFileWindow(QtWidgets.QMainWindow):
    """Show the timeline of predictions on a saved CSV — light theme."""

    def __init__(self, csv_path, classes, norm_mean, norm_std, model, device):
        super().__init__()
        self.setWindowTitle(f"NeuroLab — Test Result · {csv_path.name}")
        self.setStyleSheet(GLOBAL_QSS)
        self.resize(1500, 850)

        plt.style.use('default')

        import pandas as pd
        df = pd.read_csv(csv_path)
        eeg = df[CHANNEL_NAMES].values.T.astype(np.float64)
        n_times = eeg.shape[1]
        duration = n_times / FS

        stride = int(2.0 * FS)
        if n_times < STACK_LEN:
            QtWidgets.QMessageBox.warning(
                self, "Too short",
                f"Recording is {duration:.1f}s — need at least {STACK_SEC}s"
            )
            self.close()
            return

        n_windows = (n_times - STACK_LEN) // stride + 1
        preds = []
        probs_list = []
        times = []
        model.eval()
        with torch.no_grad():
            for i in range(n_windows):
                s = i * stride
                e = s + STACK_LEN
                seg = eeg[:, s:e]
                seg_pp = preprocess_window(seg, norm_mean, norm_std)
                x = torch.from_numpy(seg_pp[None, :, :]).to(device)
                logits = model(x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                preds.append(int(np.argmax(probs)))
                probs_list.append(probs)
                times.append((s + STACK_LEN/2) / FS)

        probs_arr = np.array(probs_list)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(20, 16, 20, 16)
        outer.setSpacing(12)

        # Header card
        header = QtWidgets.QFrame()
        header.setStyleSheet(f"""
            QFrame {{
                background-color: {THEME['surface']};
                border: 1px solid {THEME['border']};
                border-radius: 10px;
            }}
        """)
        h_layout = QtWidgets.QHBoxLayout(header)
        h_layout.setContentsMargins(20, 14, 20, 14)

        title = QtWidgets.QLabel(csv_path.name)
        title.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {THEME['text']};")
        h_layout.addWidget(title)

        m, s_ = int(duration // 60), int(duration % 60)
        info = QtWidgets.QLabel(
            f"  ·  {duration:.1f}s ({m:02d}:{s_:02d})  ·  "
            f"{n_windows} predictions  ·  {len(classes)} classes"
        )
        info.setStyleSheet(f"font-size: 12px; color: {THEME['text_muted']};")
        h_layout.addWidget(info)
        h_layout.addStretch()
        outer.addWidget(header)

        # Plot area
        plot_card = QtWidgets.QFrame()
        plot_card.setStyleSheet(f"""
            QFrame {{
                background-color: {THEME['surface']};
                border: 1px solid {THEME['border']};
                border-radius: 10px;
            }}
        """)
        plot_layout = QtWidgets.QVBoxLayout(plot_card)
        plot_layout.setContentsMargins(16, 14, 16, 14)

        fig = Figure(figsize=(15, 8), facecolor=THEME['surface'], tight_layout=True)
        canvas = FigureCanvas(fig)

        # Top: raw EEG
        ax1 = fig.add_subplot(3, 1, 1)
        ax1.set_facecolor(THEME['surface'])
        t_full = np.arange(n_times) / FS
        eeg_z = (eeg - eeg.mean(axis=1, keepdims=True)) / (eeg.std(axis=1, keepdims=True) + 1e-8)
        for ch in range(14):
            ax1.plot(t_full, eeg_z[ch] + (13-ch)*4, lw=0.6, color=COLORS_HEX[ch])
        ax1.set_yticks([i*4 for i in range(14)])
        ax1.set_yticklabels(CHANNEL_NAMES[::-1], fontsize=8, color=THEME['text_muted'])
        ax1.set_xlim(0, duration)
        ax1.set_title('Raw EEG (z-scored for display)',
                      fontsize=11, color=THEME['text'], pad=6)
        ax1.tick_params(colors=THEME['text_muted'])
        ax1.grid(True, alpha=0.15, color=THEME['border'])
        for spine in ax1.spines.values():
            spine.set_color(THEME['border'])

        # Middle: prediction strip
        ax2 = fig.add_subplot(3, 1, 2, sharex=ax1)
        ax2.set_facecolor(THEME['surface'])
        for i, p in enumerate(preds):
            cls = classes[p]
            color = CLASS_COLORS.get(cls, '#777')
            t_start = i * stride / FS
            t_end = t_start + STACK_SEC
            ax2.axvspan(t_start, t_end, alpha=0.55, color=color, edgecolor='none')
        ax2.set_ylim(0, 1)
        ax2.set_yticks([])
        ax2.set_title('Predicted class per window',
                      fontsize=11, color=THEME['text'], pad=6)
        handles = [Patch(facecolor=CLASS_COLORS[c], alpha=0.7,
                         label=c.replace('_', ' ')) for c in classes]
        ax2.legend(handles=handles, ncol=len(classes), loc='upper center',
                    bbox_to_anchor=(0.5, -0.18), fontsize=8, frameon=False)
        for spine in ax2.spines.values():
            spine.set_color(THEME['border'])
        ax2.tick_params(colors=THEME['text_muted'])

        # Bottom: probabilities
        ax3 = fig.add_subplot(3, 1, 3, sharex=ax1)
        ax3.set_facecolor(THEME['surface'])
        for i, c in enumerate(classes):
            ax3.plot(times, probs_arr[:, i], label=c.replace('_', ' '),
                      color=CLASS_COLORS.get(c, '#777'), lw=1.4)
        ax3.set_ylim(0, 1)
        ax3.set_xlim(0, duration)
        ax3.set_title('Class probabilities over time',
                      fontsize=11, color=THEME['text'], pad=6)
        ax3.set_xlabel('Time (s)', fontsize=10, color=THEME['text_muted'])
        ax3.set_ylabel('Probability', fontsize=10, color=THEME['text_muted'])
        ax3.legend(ncol=len(classes), fontsize=8, loc='upper center',
                    bbox_to_anchor=(0.5, -0.25), frameon=False)
        ax3.grid(True, alpha=0.2, color=THEME['border'])
        ax3.tick_params(colors=THEME['text_muted'])
        for spine in ax3.spines.values():
            spine.set_color(THEME['border'])

        plot_layout.addWidget(canvas)
        outer.addWidget(plot_card, stretch=1)


# ============== RECORDING NAME DIALOG ==============

class RecordingNameDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Name your recording")
        self.setModal(True)
        self.setStyleSheet(GLOBAL_QSS)
        self.setMinimumWidth(420)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(14)

        title = QtWidgets.QLabel("Name your recording")
        title.setStyleSheet(
            f"font-size: 17px; font-weight: 700; color: {THEME['text']};"
        )
        layout.addWidget(title)

        hint = QtWidgets.QLabel(
            "Give it a short, descriptive name. Leave blank for the default."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"font-size: 12px; color: {THEME['text_muted']};")
        layout.addWidget(hint)

        self.input = QtWidgets.QLineEdit()
        self.input.setPlaceholderText("recording")
        self.input.setMinimumHeight(38)
        layout.addWidget(self.input)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.addStretch()

        self.btn_cancel = QtWidgets.QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)

        self.btn_start = QtWidgets.QPushButton("Start recording")
        self.btn_start.setStyleSheet(f"""
            QPushButton {{
                background-color: {THEME['danger']};
                color: white;
                border: 1px solid {THEME['danger']};
                border-radius: 6px;
                padding: 8px 18px;
                font-weight: 600;
            }}
            QPushButton:hover {{ background-color: #ef4444; }}
        """)
        self.btn_start.clicked.connect(self.accept)
        self.btn_start.setDefault(True)
        btn_row.addWidget(self.btn_start)

        layout.addLayout(btn_row)
        self.input.setFocus()

    def get_name(self):
        raw = self.input.text().strip()
        if not raw:
            return ""
        clean = re.sub(r'[^a-zA-Z0-9_-]+', '_', raw)
        clean = re.sub(r'_+', '_', clean).strip('_')
        return clean


# ============== MAIN APP (REDESIGNED) ==============

class LiveClassifierApp(QtWidgets.QMainWindow):
    """
    Live classifier window.

    Can be run standalone (starts its own TCP reader) OR embedded in another
    app by passing `external_buffers` and `external_buffer_lock` — in that case
    it reads from the shared deques instead of starting its own reader thread.
    """

    def __init__(self, external_buffers=None, external_buffer_lock=None,
                 external_connection_ok=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("NeuroLab — Live Artifact Classifier")
        self.setStyleSheet(GLOBAL_QSS)
        self.resize(1700, 980)

        # If called from another app, reuse its buffers instead of our own
        global buffers, buffer_lock, connection_ok
        if external_buffers is not None:
            buffers = external_buffers
        if external_buffer_lock is not None:
            buffer_lock = external_buffer_lock
        if external_connection_ok is not None:
            connection_ok = external_connection_ok

        self._is_embedded = (external_buffers is not None)

        # ---- Load model ----
        self.model = None
        self.classes = None
        self.norm_mean = None
        self.norm_std = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._load_model()

        self.recording_start_time = None
        self.pending_recording_name = ""
        self.last_pred_time = None

        # =========================
        # ROOT LAYOUT
        # =========================
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # =========================
        # HEADER BAR
        # =========================
        header = QtWidgets.QWidget()
        header.setStyleSheet(f"""
            background-color: {THEME['surface']};
            border-bottom: 1px solid {THEME['border']};
        """)
        header.setFixedHeight(64)
        h_layout = QtWidgets.QHBoxLayout(header)
        h_layout.setContentsMargins(24, 0, 24, 0)
        h_layout.setSpacing(14)

        brand_box = QtWidgets.QVBoxLayout()
        brand_box.setSpacing(0)

        brand = QtWidgets.QLabel("NeuroLab")
        brand.setStyleSheet(f"""
            font-size: 18px; font-weight: 700; letter-spacing: -0.3px;
            color: {THEME['text']};
        """)
        brand_box.addWidget(brand)

        sub = QtWidgets.QLabel("Live Artifact Classifier — predictions every second")
        sub.setStyleSheet(f"font-size: 12px; color: {THEME['text_muted']};")
        brand_box.addWidget(sub)

        h_layout.addLayout(brand_box)
        h_layout.addStretch()

        # Connection badge
        conn_box = QtWidgets.QHBoxLayout()
        conn_box.setSpacing(8)

        self.conn_dot = StatusDot(THEME['warning'], size=8, pulse=True)
        conn_box.addWidget(self.conn_dot)

        self.conn_label = QtWidgets.QLabel("Connecting…")
        self.conn_label.setStyleSheet(f"font-size: 12px; color: {THEME['text_muted']};")
        conn_box.addWidget(self.conn_label)

        rate_badge = QtWidgets.QLabel(f"  {FS} Hz  ·  14 ch  ")
        rate_badge.setStyleSheet(f"""
            font-size: 11px; font-weight: 600;
            color: {THEME['primary']};
            background-color: {THEME['primary_bg']};
            border: 1px solid {THEME['primary']};
            border-radius: 12px;
            padding: 5px 10px;
        """)
        conn_box.addWidget(rate_badge)

        if self.model is not None:
            model_badge = QtWidgets.QLabel("  ◆  Model loaded  ")
            model_badge.setStyleSheet(f"""
                font-size: 11px; font-weight: 600;
                color: {THEME['success']};
                background-color: {THEME['success_bg']};
                border: 1px solid {THEME['success']};
                border-radius: 12px;
                padding: 5px 10px;
            """)
        else:
            model_badge = QtWidgets.QLabel("  ◇  No model  ")
            model_badge.setStyleSheet(f"""
                font-size: 11px; font-weight: 600;
                color: {THEME['text_dim']};
                background-color: {THEME['surface_alt']};
                border: 1px solid {THEME['border']};
                border-radius: 12px;
                padding: 5px 10px;
            """)
        conn_box.addWidget(model_badge)

        h_layout.addLayout(conn_box)
        root.addWidget(header)

        # =========================
        # SCROLLABLE CONTENT
        # =========================
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        root.addWidget(scroll, stretch=1)

        content = QtWidgets.QWidget()
        scroll.setWidget(content)
        body = QtWidgets.QVBoxLayout(content)
        body.setContentsMargins(20, 18, 20, 18)
        body.setSpacing(14)

        # =========================
        # BIG PREDICTION BANNER
        # =========================
        self.banner = QtWidgets.QFrame()
        self.banner.setStyleSheet(f"""
            QFrame {{
                background-color: {THEME['surface_alt']};
                border: 1px solid {THEME['border']};
                border-radius: 12px;
            }}
        """)
        self.banner.setMinimumHeight(140)
        banner_layout = QtWidgets.QHBoxLayout(self.banner)
        banner_layout.setContentsMargins(28, 18, 28, 18)
        banner_layout.setSpacing(20)

        self.banner_emoji = QtWidgets.QLabel("⏳")
        self.banner_emoji.setStyleSheet(
            f"font-size: 64px; color: {THEME['text_muted']}; background: transparent;"
        )
        banner_layout.addWidget(self.banner_emoji)

        text_box = QtWidgets.QVBoxLayout()
        text_box.setSpacing(2)

        self.banner_label = QtWidgets.QLabel("CURRENT PREDICTION")
        self.banner_label.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 2px;
            color: {THEME['text_muted']}; background: transparent;
        """)
        text_box.addWidget(self.banner_label)

        self.banner_value = QtWidgets.QLabel("WAITING…")
        self.banner_value.setStyleSheet(f"""
            font-size: 36px; font-weight: 800; letter-spacing: -0.5px;
            color: {THEME['text']}; background: transparent;
        """)
        text_box.addWidget(self.banner_value)

        self.banner_sub = QtWidgets.QLabel(
            "Predictions will appear once the 6-second buffer is full"
        )
        self.banner_sub.setStyleSheet(f"""
            font-size: 13px; color: {THEME['text_muted']}; background: transparent;
        """)
        text_box.addWidget(self.banner_sub)

        banner_layout.addLayout(text_box)
        banner_layout.addStretch()

        body.addWidget(self.banner)

        # =========================
        # MIDDLE ROW: WAVEFORM + PROB BARS
        # =========================
        middle_row = QtWidgets.QHBoxLayout()
        middle_row.setSpacing(14)

        # ---- LEFT: Live waveform ----
        plot_card = QtWidgets.QFrame()
        plot_card.setStyleSheet(f"""
            QFrame {{
                background-color: {THEME['surface']};
                border: 1px solid {THEME['border']};
                border-radius: 10px;
            }}
        """)
        plot_card_layout = QtWidgets.QVBoxLayout(plot_card)
        plot_card_layout.setContentsMargins(16, 14, 16, 14)
        plot_card_layout.setSpacing(8)

        plot_header = QtWidgets.QLabel("LIVE EEG STREAM  ·  14 CHANNELS")
        plot_header.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
            color: {THEME['text_muted']};
        """)
        plot_card_layout.addWidget(plot_header)

        self.plot = pg.PlotWidget()
        self.plot.setBackground(THEME['surface'])
        self.plot.setLabel('bottom', 'Time (s)', color=THEME['text_muted'])
        self.plot.setXRange(0, WINDOW_SEC)
        self.plot.setYRange(-SPACING, 14*SPACING)
        self.plot.showGrid(x=True, y=True, alpha=0.08)
        self.plot.setMinimumHeight(420)

        for ax_name in ('left', 'bottom'):
            ax = self.plot.getAxis(ax_name)
            ax.setPen(pg.mkPen(color=THEME['border']))
            ax.setTextPen(pg.mkPen(color=THEME['text_muted']))

        plot_card_layout.addWidget(self.plot)

        t_axis = np.arange(BUFFER_SIZE) / FS
        self.curves = []
        for ch in range(14):
            pen = pg.mkPen(color=COLORS[ch], width=LINE_WIDTH)
            curve = self.plot.plot(t_axis, np.zeros(BUFFER_SIZE) + (13-ch)*SPACING, pen=pen)
            self.curves.append(curve)
        yaxis = self.plot.getAxis('left')
        yaxis.setTicks([[(i*SPACING, CHANNEL_NAMES[13-i]) for i in range(14)]])

        middle_row.addWidget(plot_card, stretch=3)

        # ---- RIGHT: Probability bars ----
        prob_card = QtWidgets.QFrame()
        prob_card.setStyleSheet(f"""
            QFrame {{
                background-color: {THEME['surface']};
                border: 1px solid {THEME['border']};
                border-radius: 10px;
            }}
        """)
        prob_layout = QtWidgets.QVBoxLayout(prob_card)
        prob_layout.setContentsMargins(20, 14, 20, 14)
        prob_layout.setSpacing(10)

        prob_header = QtWidgets.QLabel("CLASS PROBABILITIES")
        prob_header.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
            color: {THEME['text_muted']};
        """)
        prob_layout.addWidget(prob_header)

        prob_hint = QtWidgets.QLabel("Updated every second")
        prob_hint.setStyleSheet(f"font-size: 11px; color: {THEME['text_dim']};")
        prob_layout.addWidget(prob_hint)

        self.prob_bars = {}
        self.prob_labels = {}
        self.prob_dots = {}
        self.prob_rows = {}

        if self.classes is not None:
            for c in self.classes:
                row_widget = QtWidgets.QFrame()
                row_widget.setStyleSheet(f"""
                    QFrame {{
                        background-color: {THEME['surface_alt']};
                        border: 1px solid {THEME['border']};
                        border-radius: 8px;
                    }}
                """)
                row = QtWidgets.QVBoxLayout(row_widget)
                row.setContentsMargins(12, 8, 12, 8)
                row.setSpacing(4)

                top = QtWidgets.QHBoxLayout()
                top.setSpacing(8)

                dot = QtWidgets.QLabel(" ● ")
                dot.setStyleSheet(
                    f"color: {CLASS_COLORS.get(c, '#777')}; font-size: 14px;"
                )
                top.addWidget(dot)

                name = QtWidgets.QLabel(
                    f"{CLASS_EMOJI.get(c, '')}  {c.replace('_', ' ')}"
                )
                name.setStyleSheet(f"""
                    font-size: 12px; font-weight: 600; color: {THEME['text']};
                """)
                top.addWidget(name)
                top.addStretch()

                pct_label = QtWidgets.QLabel("0%")
                pct_label.setStyleSheet(f"""
                    font-size: 12px; font-weight: 700;
                    color: {THEME['text_muted']};
                    font-family: 'JetBrains Mono', 'Consolas', monospace;
                """)
                pct_label.setMinimumWidth(40)
                pct_label.setAlignment(QtCore.Qt.AlignRight)
                top.addWidget(pct_label)

                row.addLayout(top)

                bar = QtWidgets.QProgressBar()
                bar.setRange(0, 100)
                bar.setValue(0)
                bar.setTextVisible(False)
                bar.setMinimumHeight(8)
                bar.setMaximumHeight(8)
                bar.setStyleSheet(f"""
                    QProgressBar {{
                        background-color: {THEME['surface']};
                        border: 1px solid {THEME['border']};
                        border-radius: 4px;
                    }}
                    QProgressBar::chunk {{
                        background-color: {CLASS_COLORS.get(c, THEME['primary'])};
                        border-radius: 3px;
                    }}
                """)
                row.addWidget(bar)

                prob_layout.addWidget(row_widget)
                self.prob_bars[c] = bar
                self.prob_labels[c] = pct_label
                self.prob_rows[c] = row_widget
        else:
            err = QtWidgets.QLabel("No model loaded — predictions disabled.")
            err.setStyleSheet(f"color: {THEME['warning']}; font-size: 12px;")
            err.setWordWrap(True)
            prob_layout.addWidget(err)

        prob_layout.addStretch()
        middle_row.addWidget(prob_card, stretch=2)

        body.addLayout(middle_row)

        # =========================
        # PREDICTION HISTORY STRIP
        # =========================
        hist_card = QtWidgets.QFrame()
        hist_card.setStyleSheet(f"""
            QFrame {{
                background-color: {THEME['surface']};
                border: 1px solid {THEME['border']};
                border-radius: 10px;
            }}
        """)
        hist_layout = QtWidgets.QVBoxLayout(hist_card)
        hist_layout.setContentsMargins(16, 14, 16, 14)
        hist_layout.setSpacing(8)

        hist_top = QtWidgets.QHBoxLayout()

        hist_header = QtWidgets.QLabel(f"PREDICTION HISTORY  ·  LAST {HISTORY_LEN} SECONDS")
        hist_header.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
            color: {THEME['text_muted']};
        """)
        hist_top.addWidget(hist_header)
        hist_top.addStretch()

        self.btn_clear_history = QtWidgets.QPushButton("Clear")
        self.btn_clear_history.setMaximumHeight(28)
        self.btn_clear_history.setStyleSheet(f"""
            QPushButton {{
                background-color: transparent;
                color: {THEME['text_muted']};
                border: 1px solid {THEME['border']};
                border-radius: 5px;
                padding: 4px 12px;
                font-size: 11px;
            }}
            QPushButton:hover {{
                background-color: {THEME['surface_alt']};
                color: {THEME['text']};
            }}
        """)
        self.btn_clear_history.clicked.connect(lambda: self.history_strip.clear())
        hist_top.addWidget(self.btn_clear_history)

        hist_layout.addLayout(hist_top)

        self.history_strip = HistoryStrip(max_len=HISTORY_LEN)
        hist_layout.addWidget(self.history_strip)

        # Class color legend
        legend = QtWidgets.QHBoxLayout()
        legend.setSpacing(14)
        if self.classes is not None:
            for c in self.classes:
                item = QtWidgets.QHBoxLayout()
                item.setSpacing(5)
                dot = QtWidgets.QLabel(" ● ")
                dot.setStyleSheet(
                    f"color: {CLASS_COLORS.get(c,'#777')}; font-size: 13px;"
                )
                lbl = QtWidgets.QLabel(c.replace('_', ' '))
                lbl.setStyleSheet(f"font-size: 11px; color: {THEME['text_muted']};")
                item.addWidget(dot)
                item.addWidget(lbl)
                legend.addLayout(item)
        legend.addStretch()
        hist_layout.addLayout(legend)

        body.addWidget(hist_card)

        # =========================
        # ACTION BAR (FIXED AT BOTTOM)
        # =========================
        action_bar = QtWidgets.QWidget()
        action_bar.setStyleSheet(f"""
            background-color: {THEME['surface']};
            border-top: 1px solid {THEME['border']};
        """)
        action_bar.setFixedHeight(72)
        action_layout = QtWidgets.QHBoxLayout(action_bar)
        action_layout.setContentsMargins(24, 14, 24, 14)
        action_layout.setSpacing(14)

        self.rec_indicator_dot = StatusDot(THEME['text_dim'], size=8)
        action_layout.addWidget(self.rec_indicator_dot)

        self.rec_indicator_label = QtWidgets.QLabel("Ready")
        self.rec_indicator_label.setStyleSheet(f"""
            font-size: 12px; font-weight: 600; letter-spacing: 0.3px;
            color: {THEME['text_muted']};
        """)
        action_layout.addWidget(self.rec_indicator_label)

        action_layout.addStretch()

        self.btn_start = QtWidgets.QPushButton("●  Start Recording")
        self.btn_start.setStyleSheet(f"""
            QPushButton {{
                background-color: {THEME['danger']};
                color: white;
                border: 1px solid {THEME['danger']};
                border-radius: 6px;
                padding: 10px 20px;
                font-size: 13px;
                font-weight: 600;
            }}
            QPushButton:hover {{ background-color: #ef4444; }}
        """)
        self.btn_start.clicked.connect(self.start_recording)
        action_layout.addWidget(self.btn_start)

        self.btn_stop = QtWidgets.QPushButton("■  Stop & Save")
        self.btn_stop.setStyleSheet(f"""
            QPushButton {{
                background-color: {THEME['surface']};
                color: {THEME['danger']};
                border: 1px solid {THEME['danger']};
                border-radius: 6px;
                padding: 10px 20px;
                font-size: 13px;
                font-weight: 600;
            }}
            QPushButton:hover {{ background-color: {THEME['danger_bg']}; }}
        """)
        self.btn_stop.clicked.connect(self.stop_recording)
        self.btn_stop.hide()
        action_layout.addWidget(self.btn_stop)

        self.btn_test = QtWidgets.QPushButton("📊  Test a Saved File")
        self.btn_test.setStyleSheet(f"""
            QPushButton {{
                background-color: {THEME['surface']};
                color: {THEME['info']};
                border: 1px solid {THEME['info']};
                border-radius: 6px;
                padding: 10px 20px;
                font-size: 13px;
                font-weight: 600;
            }}
            QPushButton:hover {{ background-color: {THEME['info_bg']}; }}
        """)
        self.btn_test.clicked.connect(self.test_file)
        if self.model is None:
            self.btn_test.setEnabled(False)
        action_layout.addWidget(self.btn_test)

        # Hide recording buttons if embedded — parent app handles recording
        if self._is_embedded:
            self.btn_start.hide()
            self.btn_stop.hide()
            self.rec_indicator_label.setText("Embedded mode — use the main window to record")

        root.addWidget(action_bar)

        # =========================
        # TIMERS
        # =========================
        self.plot_timer = QtCore.QTimer()
        self.plot_timer.timeout.connect(self.update_plot)
        self.plot_timer.start(50)

        self.pred_timer = QtCore.QTimer()
        self.pred_timer.timeout.connect(self.run_prediction)
        if self.model is not None:
            self.pred_timer.start(PRED_INTERVAL_MS)

        self.rec_timer = QtCore.QTimer()
        self.rec_timer.timeout.connect(self.update_rec_time)

        QtCore.QTimer.singleShot(2500, self._check_conn)

    # =========================
    # MODEL LOADING
    # =========================
    def _load_model(self):
        try:
            classes_path = MODEL_DIR / "classes.json"
            stats_path = MODEL_DIR / "norm_stats.npz"
            model_path = MODEL_DIR / "model.pt"
            if not (classes_path.exists() and stats_path.exists() and model_path.exists()):
                print(f"⚠ Model files not found in {MODEL_DIR}")
                return
            with open(classes_path) as f:
                self.classes = json.load(f)
            stats = np.load(stats_path)
            self.norm_mean = stats['norm_mean']
            self.norm_std = stats['norm_std']
            self.model = CNNTransformerClassifier(
                n_channels=14, n_samples=STACK_LEN, n_classes=len(self.classes)
            ).to(self.device)
            state = torch.load(model_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            self.model.eval()
            print(f"✓ Model loaded ({len(self.classes)} classes, device={self.device})")
            print(f"  Classes: {self.classes}")
        except Exception as e:
            print(f"⚠ Failed to load model: {e}")
            self.model = None

    # =========================
    # CONNECTION CHECK
    # =========================
    def _check_conn(self):
        if connection_ok[0]:
            self.conn_dot.set_color(THEME['success'], pulse=False)
            self.conn_label.setText("Connected · CyKit @ 127.0.0.1:54123")
        else:
            self.conn_dot.set_color(THEME['danger'], pulse=False)
            self.conn_label.setText("Not connected to CyKit")

    # =========================
    # PLOT UPDATE
    # =========================
    def update_plot(self):
        with buffer_lock:
            data_all = np.array([list(b) for b in buffers])
        data_centered = data_all - np.mean(data_all, axis=1, keepdims=True)
        t_axis = np.arange(BUFFER_SIZE) / FS
        for ch in range(14):
            self.curves[ch].setData(t_axis, data_centered[ch] + (13-ch)*SPACING)

    # =========================
    # PREDICTION
    # =========================
    def run_prediction(self):
        if self.model is None or self.classes is None:
            return
        with buffer_lock:
            arr = np.array([list(b) for b in buffers])
        seg = arr[:, -STACK_LEN:].astype(np.float64)
        if np.all(seg == 0):
            return
        try:
            seg_pp = preprocess_window(seg, self.norm_mean, self.norm_std)
            x = torch.from_numpy(seg_pp[None, :, :]).to(self.device)
            with torch.no_grad():
                logits = self.model(x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            top = int(np.argmax(probs))
            top_cls = self.classes[top]
            top_p = float(probs[top])

            # Update banner
            color = CLASS_COLORS.get(top_cls, THEME['primary'])
            emoji = CLASS_EMOJI.get(top_cls, "🧠")
            self.banner.setStyleSheet(f"""
                QFrame {{
                    background-color: {color};
                    border: 1px solid {color};
                    border-radius: 12px;
                }}
            """)
            self.banner_emoji.setText(emoji)
            self.banner_emoji.setStyleSheet(
                "font-size: 64px; color: white; background: transparent;"
            )
            self.banner_label.setText("CURRENT PREDICTION")
            self.banner_label.setStyleSheet("""
                font-size: 11px; font-weight: 600; letter-spacing: 2px;
                color: rgba(255,255,255,0.75); background: transparent;
            """)
            self.banner_value.setText(top_cls.upper().replace('_', ' '))
            self.banner_value.setStyleSheet("""
                font-size: 36px; font-weight: 800; letter-spacing: -0.5px;
                color: white; background: transparent;
            """)
            self.banner_sub.setText(
                f"confidence: {top_p*100:.0f}%  ·  updated {datetime.now().strftime('%H:%M:%S')}"
            )
            self.banner_sub.setStyleSheet("""
                font-size: 13px; color: rgba(255,255,255,0.85); background: transparent;
            """)

            # Update bars + highlight winner
            for c, p in zip(self.classes, probs):
                pct = int(round(p * 100))
                self.prob_bars[c].setValue(pct)
                self.prob_labels[c].setText(f"{pct}%")
                if c == top_cls:
                    # Highlight the winner row
                    self.prob_rows[c].setStyleSheet(f"""
                        QFrame {{
                            background-color: {CLASS_COLORS.get(c, THEME['primary'])}1A;
                            border: 1px solid {CLASS_COLORS.get(c, THEME['primary'])};
                            border-radius: 8px;
                        }}
                    """)
                    self.prob_labels[c].setStyleSheet(f"""
                        font-size: 12px; font-weight: 700;
                        color: {CLASS_COLORS.get(c, THEME['primary'])};
                        font-family: 'JetBrains Mono', 'Consolas', monospace;
                    """)
                else:
                    self.prob_rows[c].setStyleSheet(f"""
                        QFrame {{
                            background-color: {THEME['surface_alt']};
                            border: 1px solid {THEME['border']};
                            border-radius: 8px;
                        }}
                    """)
                    self.prob_labels[c].setStyleSheet(f"""
                        font-size: 12px; font-weight: 700;
                        color: {THEME['text_muted']};
                        font-family: 'JetBrains Mono', 'Consolas', monospace;
                    """)

            # Push to history
            self.history_strip.push(top_cls, top_p)
            self.last_pred_time = time.time()

        except Exception as e:
            print(f"Prediction error: {e}")

    # =========================
    # RECORDING
    # =========================
    def update_rec_time(self):
        if self.recording_start_time is None:
            return
        el = time.time() - self.recording_start_time
        m, s = int(el // 60), int(el % 60)
        if self.pending_recording_name:
            label = f"RECORDING '{self.pending_recording_name}'  ·  {m:02d}:{s:02d}"
        else:
            label = f"RECORDING  ·  {m:02d}:{s:02d}"
        self.rec_indicator_label.setText(label)
        self.rec_indicator_label.setStyleSheet(
            f"font-size: 12px; font-weight: 700; letter-spacing: 0.8px; color: {THEME['danger']};"
        )

    def start_recording(self):
        dialog = RecordingNameDialog(self)
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return

        self.pending_recording_name = dialog.get_name()

        global is_recording, recorded_data
        with recording_lock:
            if is_recording:
                return
            recorded_data = []
            is_recording = True
        self.recording_start_time = time.time()
        self.update_rec_time()
        self.rec_timer.start(250)
        self.rec_indicator_dot.set_color(THEME['danger'], pulse=True)
        self.btn_start.hide()
        self.btn_stop.show()

        if self.pending_recording_name:
            print(f"● Recording '{self.pending_recording_name}' started")
        else:
            print("● Recording started")

    def stop_recording(self):
        global is_recording
        with recording_lock:
            if not is_recording:
                return
            is_recording = False
            data_to_save = list(recorded_data)
        self.rec_timer.stop()
        self.recording_start_time = None
        self.rec_indicator_dot.set_color(THEME['text_dim'], pulse=False)

        if not data_to_save:
            self.rec_indicator_label.setText("No data captured")
            self.rec_indicator_label.setStyleSheet(
                f"font-size: 12px; font-weight: 600; color: {THEME['warning']};"
            )
            self.btn_stop.hide()
            self.btn_start.show()
            self.pending_recording_name = ""
            return

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        if self.pending_recording_name:
            fname = RECORDINGS_DIR / f"{self.pending_recording_name}_{ts}.csv"
        else:
            fname = RECORDINGS_DIR / f"recording_{ts}.csv"
        with open(fname, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['timestamp'] + CHANNEL_NAMES)
            w.writerows(data_to_save)
        last_saved_file[0] = fname
        duration = len(data_to_save) / FS
        m, s_ = int(duration // 60), int(duration % 60)
        print(f"✓ Saved {len(data_to_save)} samples ({duration:.1f}s) to {fname}")

        self.rec_indicator_label.setText(
            f"Saved '{fname.name}'  ·  {m:02d}:{s_:02d}"
        )
        self.rec_indicator_label.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {THEME['success']};"
        )
        self.pending_recording_name = ""
        self.btn_stop.hide()
        self.btn_start.show()

    # =========================
    # TEST FILE
    # =========================
    def test_file(self):
        if self.model is None:
            QtWidgets.QMessageBox.warning(
                self, "No model",
                "No trained model is loaded.\nRun train_model.py first."
            )
            return
        fname, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Pick a saved CSV", str(RECORDINGS_DIR), "CSV files (*.csv)"
        )
        if not fname:
            return
        path = Path(fname)
        try:
            self.test_window = TestFileWindow(
                path, self.classes, self.norm_mean, self.norm_std,
                self.model, self.device,
            )
            self.test_window.show()
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "Error", f"Failed to test file:\n{e}")


# ====================== EMBED HELPER ======================

def open_live_classifier(external_buffers, external_buffer_lock,
                          external_connection_ok=None, parent=None):
    """Convenience wrapper for opening the classifier embedded in another app."""
    win = LiveClassifierApp(
        external_buffers=external_buffers,
        external_buffer_lock=external_buffer_lock,
        external_connection_ok=external_connection_ok,
        parent=parent,
    )
    win.show()
    return win


# ====================== STARTUP ======================
if __name__ == '__main__':
    print("=" * 60)
    print("NeuroLab — Live Artifact Classifier")
    print("=" * 60)
    print("1) CyKit running on 127.0.0.1:54123 ?")
    print("2) Trained model in", MODEL_DIR, "?")
    print("=" * 60)

    pg.setConfigOption('background', THEME['surface'])
    pg.setConfigOption('foreground', THEME['text_muted'])
    pg.setConfigOption('antialias', False)

    reader_thread = threading.Thread(target=tcp_reader, daemon=True)
    reader_thread.start()

    app = QtWidgets.QApplication([])
    app.setStyleSheet(GLOBAL_QSS)

    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.Window, QtGui.QColor(THEME['bg']))
    palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor(THEME['text']))
    palette.setColor(QtGui.QPalette.Base, QtGui.QColor(THEME['surface']))
    palette.setColor(QtGui.QPalette.Text, QtGui.QColor(THEME['text']))
    palette.setColor(QtGui.QPalette.Button, QtGui.QColor(THEME['surface']))
    palette.setColor(QtGui.QPalette.ButtonText, QtGui.QColor(THEME['text']))
    app.setPalette(palette)

    window = LiveClassifierApp()
    window.show()
    app.exec_()