"""
classify_recording.py
=====================
All classification-related code for the NeuroLab live EEG app.

Exports:
    - TORCH_AVAILABLE          (bool)
    - load_classifier_model()  (returns (model, classes, device) or (None, None, None))
    - ClassifyRecordingWindow  (the 5-stage QMainWindow)

This module is imported by live_eeg_qt.py — keep theme constants, channel names
and config at the top of this file in sync with the main app.
"""

# ============================================================
# DLL FIX FOR TORCH ON WINDOWS UNDER VS CODE DEBUGGER
# (also done in live_eeg_qt.py, but harmless to repeat here in case
#  this module is imported standalone)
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
import json
from collections import Counter
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
import matplotlib.pyplot as plt
import pywt
from matplotlib.patches import Patch
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PyQt5 import QtWidgets, QtCore, QtGui

# Torch is optional — only needed for classification.
TORCH_AVAILABLE = False
torch = None
nn = None
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception as e:
    print(f"⚠ PyTorch could not be loaded — Classify Recording will be disabled.")
    print(f"   Reason: {e}")


# ============================================================
# Config / constants (must match live_eeg_qt.py and train_model.py)
# ============================================================
FS = 256
STACK_SEC = 6.0
STACK_LEN = int(STACK_SEC * FS)        # 1536
WIN_STRIDE_SEC = 2.0
WIN_STRIDE = int(WIN_STRIDE_SEC * FS)  # 512

CHANNEL_NAMES = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
                 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']

# Channels that are most relevant to each class — used for window thumbnails
# in Stage 5. Index into CHANNEL_NAMES.
CLASS_RELEVANT_CHANNELS = {
    'baseline':         ['O1', 'O2'],                   # occipital — background alpha
    'blink':            ['AF3', 'AF4'],                 # frontal — vertical eye movement
    'head_movement':    CHANNEL_NAMES,                  # whole-head motion
    'jaw_clench':       ['T7', 'T8', 'FC5', 'FC6'],     # temporal/jaw muscles
    'eyebrow_movement': ['AF3', 'AF4', 'FC5', 'FC6'],   # frontal muscles
    'eye_movement':     ['F7', 'F8'],                   # lateral — horizontal eye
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

# Theme palette (mirror of live_eeg_qt.py — must stay in sync)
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

# Channel colors as hex (matplotlib)
COLORS = [
    (39, 39, 42),      # AF3
    (16, 185, 129),    # F7
    (14, 165, 233),    # F3
    (217, 119, 6),     # FC5
    (220, 38, 38),     # T7
    (5, 150, 105),     # P7
    (180, 83, 9),      # O1
    (219, 39, 119),    # O2
    (13, 148, 136),    # P8
    (101, 163, 13),    # T8
    (37, 99, 235),     # FC6
    (147, 51, 234),    # F4
    (234, 88, 12),     # F8
    (124, 58, 237),    # AF4
]
COLORS_HEX = ['#%02x%02x%02x' % c for c in COLORS]


# ============================================================
# Preprocessing (axis convention: (n_channels, n_times))
# ============================================================

def pipe_bandpass(data, fs=FS, low=0.5, high=40.0):
    sos_hp = scipy_signal.butter(4, low, btype='highpass', fs=fs, output='sos')
    sos_lp = scipy_signal.butter(4, high, btype='lowpass', fs=fs, output='sos')
    out = scipy_signal.sosfiltfilt(sos_hp, data, axis=1)
    out = scipy_signal.sosfiltfilt(sos_lp, out, axis=1)
    return out

def pipe_notch(data, fs=FS, freq=50.0):
    b, a = scipy_signal.iirnotch(freq, Q=30, fs=fs)
    return scipy_signal.filtfilt(b, a, data, axis=1)

def pipe_avg_ref(data):
    return data - data.mean(axis=0, keepdims=True)

def pipe_asr(data, fs=FS, z_thresh=5.0, win_sec=1.0):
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

def pipe_wavelet(data, wavelet='db4', level=3):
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

def pipe_full_clean(data, fs=FS):
    """Complete cleanup: bandpass → notch → CAR → ASR → wavelet (no normalization)."""
    x = pipe_bandpass(data, fs)
    x = pipe_notch(x, fs)
    x = pipe_avg_ref(x)
    x = pipe_asr(x, fs)
    x = pipe_wavelet(x)
    return x

def pipe_zscore_window(window):
    """Per-window z-score on a (n_ch, n_times) window."""
    m = window.mean(axis=1, keepdims=True)
    sd = window.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (window - m) / sd


# ============================================================
# CNN-Transformer model (must match train_model.py)
# ============================================================

if TORCH_AVAILABLE:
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


# ============================================================
# Public loader function — used by live_eeg_qt.py at startup
# ============================================================

def load_classifier_model(model_dir):
    """
    Try to load model.pt, classes.json, norm_stats.npz from `model_dir`.
    Returns (model, classes, device) on success, (None, None, None) on failure.
    """
    if not TORCH_AVAILABLE:
        return None, None, None

    model_dir = Path(model_dir)
    try:
        model_path = model_dir / "model.pt"
        classes_path = model_dir / "classes.json"
        stats_path = model_dir / "norm_stats.npz"

        if not (model_path.exists() and classes_path.exists() and stats_path.exists()):
            print(f"⚠ Classifier model files not found in {model_dir}")
            return None, None, None

        with open(classes_path) as f:
            classes = json.load(f)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = CNNTransformerClassifier(
            n_channels=14, n_samples=STACK_LEN, n_classes=len(classes)
        ).to(device)
        state = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()

        print(f"✓ Classifier model loaded ({len(classes)} classes, device={device})")
        print(f"  Classes: {classes}")
        return model, classes, device
    except Exception as e:
        print(f"⚠ Failed to load classifier model: {e}")
        return None, None, None


# ============================================================
# UI helpers (same look as the rest of the app)
# ============================================================

def make_stage_card(badge_text, title_text, subtitle_text, body_text):
    frame = QtWidgets.QFrame()
    frame.setStyleSheet(f"""
        QFrame {{
            background-color: {THEME['surface']};
            border: 1px solid {THEME['border']};
            border-radius: 10px;
        }}
    """)
    outer = QtWidgets.QVBoxLayout(frame)
    outer.setContentsMargins(20, 16, 20, 16)
    outer.setSpacing(10)

    top_row = QtWidgets.QHBoxLayout()
    top_row.setSpacing(12)

    badge = QtWidgets.QLabel(badge_text)
    badge.setStyleSheet(f"""
        font-size: 10px; font-weight: 700; letter-spacing: 1.5px;
        color: {THEME['primary']};
        background-color: {THEME['primary_bg']};
        border: 1px solid {THEME['primary']};
        border-radius: 12px;
        padding: 4px 10px;
    """)
    badge.setFixedHeight(24)
    top_row.addWidget(badge)

    title = QtWidgets.QLabel(title_text)
    title.setStyleSheet(f"""
        font-size: 16px; font-weight: 700; color: {THEME['text']};
        letter-spacing: -0.2px;
    """)
    top_row.addWidget(title)
    top_row.addStretch()
    outer.addLayout(top_row)

    if subtitle_text:
        subtitle = QtWidgets.QLabel(subtitle_text)
        subtitle.setStyleSheet(f"""
            font-size: 12px; color: {THEME['primary']};
            font-weight: 500; font-family: 'JetBrains Mono', 'Consolas', monospace;
        """)
        outer.addWidget(subtitle)

    if body_text:
        body = QtWidgets.QLabel(body_text)
        body.setWordWrap(True)
        body.setStyleSheet(f"""
            font-size: 13px; color: {THEME['text']};
            line-height: 1.5;
        """)
        outer.addWidget(body)

    return frame


def make_stat_chip(label, value, color=None):
    color = color or THEME['text']
    chip = QtWidgets.QFrame()
    chip.setStyleSheet(f"""
        QFrame {{
            background-color: {THEME['surface_alt']};
            border: 1px solid {THEME['border']};
            border-radius: 6px;
        }}
    """)
    layout = QtWidgets.QVBoxLayout(chip)
    layout.setContentsMargins(12, 8, 12, 8)
    layout.setSpacing(2)

    lbl = QtWidgets.QLabel(label.upper())
    lbl.setStyleSheet(f"""
        font-size: 10px; font-weight: 600; letter-spacing: 1.2px;
        color: {THEME['text_muted']};
    """)
    layout.addWidget(lbl)

    val = QtWidgets.QLabel(str(value))
    val.setStyleSheet(f"""
        font-size: 14px; font-weight: 700; color: {color};
        font-family: 'JetBrains Mono', 'Consolas', monospace;
    """)
    layout.addWidget(val)
    return chip


# ============================================================
# Expandable per-class section (Stage 5)
# ============================================================

class ClassDistributionRow(QtWidgets.QFrame):
    """
    A row for one class showing:
      - color dot + emoji + class name
      - progress bar with the class's percentage
      - count and avg confidence labels
      - expand/collapse button
    Click anywhere on the header → expands to show all windows of that class.
    """

    def __init__(self, cls_name, cls_idx, n_windows_total, counts, probs_arr,
                 windows_for_class, window_indices, window_starts_sec, parent=None):
        """
        cls_name             — string class name
        cls_idx              — index in classes list
        n_windows_total      — total number of windows across all classes
        counts               — Counter of pred indices
        probs_arr            — full (n_windows, n_classes) probability array
        windows_for_class    — list of np.ndarray (n_ch, STACK_LEN) windows that were predicted as this class
        window_indices       — list of original window indices for those windows
        window_starts_sec    — full list of all window-start times
        """
        super().__init__(parent)
        self.cls_name = cls_name
        self.cls_idx = cls_idx
        self.windows_for_class = windows_for_class
        self.window_indices = window_indices
        self.window_starts_sec = window_starts_sec
        self.probs_arr = probs_arr
        self.is_expanded = False
        self._body_built = False

        n = counts.get(cls_idx, 0)
        pct = n / max(n_windows_total, 1) * 100
        avg_conf = float(np.mean(probs_arr[:, cls_idx])) * 100
        self.n_class_windows = n

        self.setStyleSheet(f"""
            ClassDistributionRow {{
                background-color: {THEME['surface']};
                border: 1px solid {THEME['border']};
                border-radius: 8px;
            }}
        """)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- Header (clickable) ----
        self.header = QtWidgets.QWidget()
        self.header.setCursor(QtCore.Qt.PointingHandCursor)
        header_layout = QtWidgets.QHBoxLayout(self.header)
        header_layout.setContentsMargins(14, 10, 14, 10)
        header_layout.setSpacing(10)

        # Color dot
        dot = QtWidgets.QLabel(" ● ")
        dot.setStyleSheet(f"color: {CLASS_COLORS.get(cls_name, '#777')}; font-size: 18px;")
        header_layout.addWidget(dot)

        # Class name
        cls_label = QtWidgets.QLabel(f"{CLASS_EMOJI.get(cls_name,'')}  {cls_name.replace('_',' ')}")
        cls_label.setStyleSheet(f"font-size: 13px; color: {THEME['text']}; font-weight: 600;")
        cls_label.setMinimumWidth(180)
        header_layout.addWidget(cls_label)

        # Progress bar
        bar = QtWidgets.QProgressBar()
        bar.setRange(0, 100)
        bar.setValue(int(round(pct)))
        bar.setTextVisible(False)
        bar.setMinimumHeight(12)
        bar.setStyleSheet(f"""
            QProgressBar {{
                background-color: {THEME['surface_alt']};
                border: 1px solid {THEME['border']};
                border-radius: 6px;
            }}
            QProgressBar::chunk {{
                background-color: {CLASS_COLORS.get(cls_name, THEME['primary'])};
                border-radius: 5px;
            }}
        """)
        header_layout.addWidget(bar, stretch=1)

        # Count label
        count_label = QtWidgets.QLabel(f"{n} windows · {pct:.0f}%")
        count_label.setStyleSheet(
            f"font-size: 11px; color: {THEME['text_muted']}; font-family: 'JetBrains Mono', monospace;"
        )
        count_label.setMinimumWidth(140)
        header_layout.addWidget(count_label)

        # Avg conf label
        conf_label = QtWidgets.QLabel(f"avg conf: {avg_conf:.0f}%")
        conf_label.setStyleSheet(
            f"font-size: 11px; color: {THEME['text_muted']}; font-family: 'JetBrains Mono', monospace;"
        )
        conf_label.setMinimumWidth(110)
        header_layout.addWidget(conf_label)

        # Expand caret
        self.caret = QtWidgets.QLabel("▾" if n > 0 else "—")
        if n > 0:
            self.caret.setStyleSheet(f"font-size: 14px; color: {THEME['text_muted']}; padding: 0 8px;")
        else:
            self.caret.setStyleSheet(f"font-size: 14px; color: {THEME['text_dim']}; padding: 0 8px;")
        self.caret.setFixedWidth(28)
        self.caret.setAlignment(QtCore.Qt.AlignCenter)
        header_layout.addWidget(self.caret)

        # Make header clickable
        self.header.mousePressEvent = self._on_header_click

        outer.addWidget(self.header)

        # ---- Body (built on first expand) ----
        self.body = QtWidgets.QWidget()
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(14, 0, 14, 14)
        self.body_layout.setSpacing(8)
        self.body.hide()
        outer.addWidget(self.body)

    def _on_header_click(self, event):
        if self.n_class_windows == 0:
            return
        if not self._body_built:
            self._build_body()
            self._body_built = True
        self.is_expanded = not self.is_expanded
        if self.is_expanded:
            self.body.show()
            self.caret.setText("▴")
        else:
            self.body.hide()
            self.caret.setText("▾")

    def _build_body(self):
        """Render the windows that were predicted as this class."""
        relevant_chs = CLASS_RELEVANT_CHANNELS.get(self.cls_name, CHANNEL_NAMES)
        relevant_ch_indices = [CHANNEL_NAMES.index(ch) for ch in relevant_chs if ch in CHANNEL_NAMES]

        # Heading explaining what's shown
        heading = QtWidgets.QLabel(
            f"<b>{self.n_class_windows} window{'s' if self.n_class_windows != 1 else ''}</b> "
            f"classified as <b style='color:{CLASS_COLORS.get(self.cls_name, '#777')}'>"
            f"{self.cls_name.replace('_', ' ')}</b>  ·  "
            f"showing channel{'s' if len(relevant_chs) > 1 else ''}: "
            f"<span style='font-family: monospace;'>{', '.join(relevant_chs)}</span>  "
            f"<span style='color:{THEME['text_muted']}'>({len(relevant_chs)} of 14)</span>"
        )
        heading.setStyleSheet(f"font-size: 11px; color: {THEME['text_muted']}; padding: 4px 0;")
        heading.setWordWrap(True)
        self.body_layout.addWidget(heading)

        # Plot all windows for this class — one figure with each window stacked vertically
        n_win = len(self.windows_for_class)
        n_ch = len(relevant_ch_indices)

        # Figure height scales with number of windows
        fig_h = max(2.5, min(0.9 * n_win + 1.0, 14))
        fig = Figure(figsize=(13, fig_h), facecolor=THEME['surface'])
        canvas = FigureCanvas(fig)
        canvas.setMinimumHeight(int(fig_h * 80))

        # Use a grid: one row per window
        for w_idx, (window_data, orig_idx) in enumerate(
                zip(self.windows_for_class, self.window_indices)):
            ax = fig.add_subplot(n_win, 1, w_idx + 1)
            ax.set_facecolor(THEME['surface'])
            t = np.arange(window_data.shape[1]) / FS

            # Stack the relevant channels with light spacing so they're all readable
            spacing = 4
            for plot_idx, ch_idx in enumerate(relevant_ch_indices):
                # Z-score per channel for visual stacking (window data is already z-scored,
                # but using std=1 baseline keeps things consistent)
                ch_data = window_data[ch_idx]
                # Plot with the channel-specific color
                ax.plot(t, ch_data + (n_ch - 1 - plot_idx) * spacing,
                        color=COLORS_HEX[ch_idx], linewidth=0.8,
                        label=CHANNEL_NAMES[ch_idx])

            ax.set_yticks([(n_ch - 1 - i) * spacing for i in range(n_ch)])
            ax.set_yticklabels(relevant_chs, fontsize=8, color=THEME['text_muted'])
            ax.set_xlim(0, STACK_SEC)
            ax.set_ylim(-spacing, n_ch * spacing)

            # Title for each window
            t_start = self.window_starts_sec[orig_idx]
            t_end = t_start + STACK_SEC
            conf = self.probs_arr[orig_idx, self.cls_idx] * 100
            ax.set_title(
                f"Window #{orig_idx + 1}  ·  t = {t_start:.1f}s – {t_end:.1f}s  ·  confidence: {conf:.0f}%",
                fontsize=9, color=THEME['text'], loc='left', pad=4,
            )

            # Only bottom-most subplot gets x label
            if w_idx == n_win - 1:
                ax.set_xlabel('Time (s)', fontsize=9, color=THEME['text_muted'])
            else:
                ax.set_xticklabels([])

            ax.grid(True, alpha=0.12, color=THEME['border'])
            ax.tick_params(colors=THEME['text_muted'], labelsize=8)
            for spine in ax.spines.values():
                spine.set_color(THEME['border'])
                spine.set_linewidth(0.5)

        fig.tight_layout(h_pad=1.5)
        self.body_layout.addWidget(canvas)


# ============================================================
# Main classification window
# ============================================================

class ClassifyRecordingWindow(QtWidgets.QMainWindow):
    """
    The 5-stage educational classification pipeline window.

    Tabs:
      1. 📂 Loading        — show the raw recording, basic info
      2. 🧼 Preprocessing  — show before/after the full pipeline
      3. 🪟 Windowing      — visualize 6s sliding windows on the timeline
      4. 📐 Normalization  — show one example window before/after z-scoring
      5. 🧠 Classification — predictions + expandable per-class window viewer
    """

    def __init__(self, model, classes, device, recordings_dir, model_dir,
                 global_qss="", on_open_live_classifier=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("NeuroLab — Classify Recording")
        if global_qss:
            self.setStyleSheet(global_qss)
        self.resize(1700, 980)

        self.model = model
        self.classes = classes
        self.device = device
        self.recordings_dir = Path(recordings_dir)
        self.model_dir = Path(model_dir)
        self.current_csv = None
        self.on_open_live_classifier = on_open_live_classifier  # parent's callback

        plt.style.use('default')

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- Header bar ----
        header = QtWidgets.QWidget()
        header.setStyleSheet(f"""
            background-color: {THEME['surface']};
            border-bottom: 1px solid {THEME['border']};
        """)
        header.setMinimumHeight(280)
        header_layout = QtWidgets.QVBoxLayout(header)
        header_layout.setContentsMargins(20, 16, 20, 16)
        header_layout.setSpacing(10)

        title_row = QtWidgets.QHBoxLayout()
        title_row.setSpacing(12)

        title = QtWidgets.QLabel("Classify Recording")
        title.setStyleSheet(f"""
            font-size: 18px; font-weight: 700; color: {THEME['text']};
            letter-spacing: -0.3px;
        """)
        title_row.addWidget(title)

        subtitle = QtWidgets.QLabel("Pick a saved recording. The pipeline runs in 5 stages, each explained as you go.")
        subtitle.setStyleSheet(f"font-size: 12px; color: {THEME['text_muted']};")
        title_row.addWidget(subtitle)
        title_row.addStretch()

        self.btn_change_folder = QtWidgets.QPushButton("Open another folder…")
        self.btn_change_folder.clicked.connect(self.change_folder)
        title_row.addWidget(self.btn_change_folder)

        # Live Classifier button — only shown if parent app provides a callback
        self.btn_live_classifier = QtWidgets.QPushButton("🔴  Live Classifier")
        self.btn_live_classifier.setStyleSheet(f"""
            QPushButton {{
                background-color: {THEME['primary']};
                color: white;
                border: 1px solid {THEME['primary']};
                border-radius: 6px;
                padding: 9px 18px;
                font-size: 13px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background-color: {THEME['primary_dim']};
            }}
            QPushButton:disabled {{
                background-color: {THEME['surface_alt']};
                color: {THEME['text_dim']};
                border-color: {THEME['border']};
            }}
        """)
        self.btn_live_classifier.clicked.connect(self._on_live_classifier_clicked)
        title_row.addWidget(self.btn_live_classifier)

        # Hide the live-classifier button if no callback was provided
        if on_open_live_classifier is None:
            self.btn_live_classifier.hide()

        self.btn_run = QtWidgets.QPushButton("▶  Classify this recording")
        self.btn_run.setStyleSheet(f"""
            QPushButton {{
                background-color: {THEME['success']};
                color: white;
                border: 1px solid {THEME['success']};
                border-radius: 6px;
                padding: 9px 18px;
                font-size: 13px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background-color: #059669;
            }}
            QPushButton:disabled {{
                background-color: {THEME['surface_alt']};
                color: {THEME['text_dim']};
                border-color: {THEME['border']};
            }}
        """)
        self.btn_run.clicked.connect(self.run_classification)
        title_row.addWidget(self.btn_run)
        header_layout.addLayout(title_row)

        # File list
        self.file_list = QtWidgets.QListWidget()
        self.file_list.setMinimumHeight(180)
        self.file_list.itemSelectionChanged.connect(self._on_selection_changed)
        header_layout.addWidget(self.file_list)
        outer.addWidget(header)

        # ---- Stage tabs (placeholder) ----
        self.tabs = QtWidgets.QTabWidget()
        outer.addWidget(self.tabs, stretch=1)

        self.placeholder = QtWidgets.QLabel(
            "Pick a recording above and click 'Classify this recording' to start."
        )
        self.placeholder.setAlignment(QtCore.Qt.AlignCenter)
        self.placeholder.setStyleSheet(f"""
            font-size: 14px; color: {THEME['text_muted']};
            background-color: {THEME['bg']};
        """)
        self.tabs.addTab(self.placeholder, "  Ready  ")

        # ---- Status bar ----
        self.status_label = QtWidgets.QLabel("Select a recording to begin.")
        self.status_label.setStyleSheet(f"""
            background-color: {THEME['surface']};
            border-top: 1px solid {THEME['border']};
            color: {THEME['text_muted']};
            padding: 10px 20px;
            font-size: 12px;
        """)
        outer.addWidget(self.status_label)

        # Initialize
        self.current_dir = Path(self.recordings_dir)
        self.refresh_file_list()

    def change_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Pick a folder containing CSV recordings", str(self.current_dir)
        )
        if folder:
            self.current_dir = Path(folder)
            self.refresh_file_list()

    def _on_live_classifier_clicked(self):
        """Delegate to the parent app's callback."""
        if self.on_open_live_classifier is None:
            QtWidgets.QMessageBox.information(
                self, "Live Classifier",
                "The Live Classifier can only be opened from the main app window."
            )
            return
        self.on_open_live_classifier()

    def refresh_file_list(self):
        self.file_list.clear()
        if not self.current_dir.exists():
            self.btn_run.setEnabled(False)
            self.status_label.setText(f"Folder not found: {self.current_dir}")
            return

        csvs = sorted(self.current_dir.glob("*.csv"),
                      key=lambda p: p.stat().st_mtime, reverse=True)
        if not csvs:
            self.btn_run.setEnabled(False)
            self.status_label.setText(f"No CSV files in {self.current_dir}")
            return

        for path in csvs:
            try:
                with open(path, 'r') as f:
                    n_lines = sum(1 for _ in f) - 1
                duration = max(0, n_lines) / FS
                size_kb = path.stat().st_size / 1024
                mtime = datetime.fromtimestamp(path.stat().st_mtime)
                date_str = mtime.strftime("%Y-%m-%d %H:%M")
                m, s = int(duration // 60), int(duration % 60)
                dur_str = f"{m:02d}:{s:02d}"
                label = f"{path.name}      ⏱ {dur_str}      📅 {date_str}      💾 {size_kb:.0f} KB"
            except Exception:
                label = path.name

            item = QtWidgets.QListWidgetItem(label)
            item.setData(QtCore.Qt.UserRole, str(path))
            self.file_list.addItem(item)

        self.file_list.setCurrentRow(0)
        self.btn_run.setEnabled(True)
        self.status_label.setText(f"{len(csvs)} recording(s) in {self.current_dir}")

    def _on_selection_changed(self):
        items = self.file_list.selectedItems()
        if items:
            path = items[0].data(QtCore.Qt.UserRole)
            self.current_csv = Path(path)
            self.status_label.setText(f"Selected: {self.current_csv.name}")

    def run_classification(self):
        if self.current_csv is None or not self.current_csv.exists():
            QtWidgets.QMessageBox.warning(self, "No file", "Please pick a recording first.")
            return
        if self.model is None:
            QtWidgets.QMessageBox.warning(
                self, "No model",
                "No trained model loaded.\n\n"
                "Make sure model.pt, classes.json, and norm_stats.npz exist in:\n"
                f"{self.model_dir}\n\n"
                "Run train_model.py to train a model first."
            )
            return

        self.status_label.setText("Loading recording…")
        QtWidgets.QApplication.processEvents()

        try:
            df = pd.read_csv(self.current_csv)
            eeg_raw = df[CHANNEL_NAMES].values.T.astype(np.float64)
            n_times = eeg_raw.shape[1]
            duration = n_times / FS

            if n_times < STACK_LEN:
                QtWidgets.QMessageBox.warning(
                    self, "Too short",
                    f"Recording is {duration:.1f}s — need at least {STACK_SEC}s."
                )
                self.status_label.setText("Recording too short.")
                return

            self.status_label.setText("Running preprocessing pipeline…")
            QtWidgets.QApplication.processEvents()
            eeg_clean = pipe_full_clean(eeg_raw)

            self.status_label.setText("Creating windows…")
            QtWidgets.QApplication.processEvents()

            n_windows = (n_times - STACK_LEN) // WIN_STRIDE + 1
            windows = np.zeros((n_windows, 14, STACK_LEN), dtype=np.float32)
            window_starts_sec = []

            for i in range(n_windows):
                s = i * WIN_STRIDE
                w = eeg_clean[:, s:s + STACK_LEN]
                w_norm = pipe_zscore_window(w)
                windows[i] = w_norm.astype(np.float32)
                window_starts_sec.append(s / FS)

            self.status_label.setText(f"Running model on {n_windows} windows…")
            QtWidgets.QApplication.processEvents()

            preds = []
            probs_all = []
            self.model.eval()
            with torch.no_grad():
                batch_size = 32
                for start in range(0, n_windows, batch_size):
                    end = min(start + batch_size, n_windows)
                    batch = torch.from_numpy(windows[start:end]).to(self.device)
                    logits = self.model(batch)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()
                    preds.extend(np.argmax(probs, axis=1).tolist())
                    probs_all.append(probs)

            probs_arr = np.concatenate(probs_all, axis=0)
            preds = np.array(preds)

            self.status_label.setText("Building visualizations…")
            QtWidgets.QApplication.processEvents()

            self._build_stage_tabs(
                eeg_raw=eeg_raw,
                eeg_clean=eeg_clean,
                windows=windows,
                window_starts_sec=window_starts_sec,
                preds=preds,
                probs_arr=probs_arr,
                duration=duration,
                n_times=n_times,
                n_windows=n_windows,
            )

            self.status_label.setText(
                f"✓ Done — {n_windows} predictions on {self.current_csv.name} ({duration:.1f}s)"
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            QtWidgets.QMessageBox.critical(
                self, "Error during classification",
                f"Something went wrong:\n\n{e}\n\nSee the console for details."
            )
            self.status_label.setText(f"Error: {e}")

    def _build_stage_tabs(self, eeg_raw, eeg_clean, windows, window_starts_sec,
                          preds, probs_arr, duration, n_times, n_windows):
        while self.tabs.count() > 0:
            self.tabs.removeTab(0)

        self.tabs.addTab(self._build_stage1_loading(eeg_raw, duration, n_times),
                         "  📂  1. Loading  ")
        self.tabs.addTab(self._build_stage2_preprocessing(eeg_raw, eeg_clean),
                         "  🧼  2. Preprocessing  ")
        self.tabs.addTab(self._build_stage3_windowing(eeg_clean, window_starts_sec, duration),
                         "  🪟  3. Windowing  ")
        self.tabs.addTab(self._build_stage4_normalization(eeg_clean, windows, window_starts_sec),
                         "  📐  4. Normalization  ")
        self.tabs.addTab(self._build_stage5_classification(
                            eeg_raw, windows, preds, probs_arr, window_starts_sec, duration),
                         "  🧠  5. Classification  ")
        self.tabs.setCurrentIndex(4)

    def _make_scroll_tab(self, info_card, content_widgets):
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)

        container = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(14)

        layout.addWidget(info_card)
        for w in content_widgets:
            layout.addWidget(w)
        layout.addStretch()

        scroll.setWidget(container)
        return scroll

    # ============== STAGE 1: LOADING ==============
    def _build_stage1_loading(self, eeg_raw, duration, n_times):
        info = make_stage_card(
            badge_text="STAGE 1 OF 5",
            title_text="Loading the Recording",
            subtitle_text=f"{self.current_csv.name}  ·  {duration:.1f}s  ·  {n_times} samples",
            body_text=(
                "This is what came off the headset, untouched. The signal carries everything: "
                "real brain activity, eye blinks, muscle noise, electrode drift, and powerline "
                "interference at 50 Hz. Before the model can make sense of it, we need to clean it up — "
                "but first, let's just look at the raw shape."
            ),
        )

        stats_widget = QtWidgets.QWidget()
        stats_layout = QtWidgets.QHBoxLayout(stats_widget)
        stats_layout.setSpacing(10)
        stats_layout.setContentsMargins(0, 0, 0, 0)

        m, s = int(duration // 60), int(duration % 60)
        dur_str = f"{m:02d}:{s:02d}"

        stats_layout.addWidget(make_stat_chip("Channels", "14"))
        stats_layout.addWidget(make_stat_chip("Sampling rate", f"{FS} Hz"))
        stats_layout.addWidget(make_stat_chip("Duration", dur_str))
        stats_layout.addWidget(make_stat_chip("Total samples", f"{n_times:,}"))
        stats_layout.addWidget(make_stat_chip(
            "Voltage range",
            f"{eeg_raw.min():.0f} → {eeg_raw.max():.0f} μV",
            color=THEME['primary'],
        ))
        stats_layout.addStretch()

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

        header = QtWidgets.QLabel("RAW EEG (14 channels)")
        header.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
            color: {THEME['text_muted']};
            margin-bottom: 8px;
        """)
        plot_layout.addWidget(header)

        fig = Figure(figsize=(14, 7), facecolor=THEME['surface'])
        canvas = FigureCanvas(fig)
        canvas.setMinimumHeight(450)
        ax = fig.add_subplot(111)
        self._plot_stacked(ax, eeg_raw, duration, normalize_for_display=True)
        ax.set_title('Raw signal (z-scored only for visual stacking)',
                     fontsize=11, color=THEME['text'], pad=8)
        fig.tight_layout()
        plot_layout.addWidget(canvas)

        return self._make_scroll_tab(info, [stats_widget, plot_card])

    # ============== STAGE 2: PREPROCESSING ==============
    def _build_stage2_preprocessing(self, eeg_raw, eeg_clean):
        info = make_stage_card(
            badge_text="STAGE 2 OF 5",
            title_text="Preprocessing Pipeline",
            subtitle_text="Bandpass → Notch → CAR → ASR → Wavelet",
            body_text=(
                "Each stage targets a different kind of contamination. Bandpass keeps the 0.5–40 Hz "
                "range that contains real EEG. Notch kills 50 Hz powerline hum. Common Average Reference "
                "(CAR) subtracts the mean across all electrodes, removing global noise. ASR (Artifact "
                "Subspace Reconstruction) attenuates extreme bursts like blinks or jaw clenches. "
                "Wavelet denoising removes random high-frequency jitter while preserving sharp peaks."
            ),
        )

        rms_raw = float(np.sqrt(np.mean(eeg_raw ** 2)))
        rms_clean = float(np.sqrt(np.mean(eeg_clean ** 2)))
        reduction = (1 - rms_clean / max(rms_raw, 1e-6)) * 100

        stats_widget = QtWidgets.QWidget()
        stats_layout = QtWidgets.QHBoxLayout(stats_widget)
        stats_layout.setSpacing(10)
        stats_layout.setContentsMargins(0, 0, 0, 0)

        stats_layout.addWidget(make_stat_chip("Raw RMS", f"{rms_raw:.1f} μV"))
        stats_layout.addWidget(make_stat_chip("Cleaned RMS", f"{rms_clean:.1f} μV", color=THEME['success']))
        stats_layout.addWidget(make_stat_chip(
            "Noise reduction",
            f"{reduction:+.1f} %",
            color=THEME['success'] if reduction > 0 else THEME['danger'],
        ))
        stats_layout.addWidget(make_stat_chip("Stages applied", "5"))
        stats_layout.addStretch()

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

        header = QtWidgets.QLabel("BEFORE (raw)  vs.  AFTER (full pipeline)")
        header.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
            color: {THEME['text_muted']};
            margin-bottom: 8px;
        """)
        plot_layout.addWidget(header)

        fig = Figure(figsize=(16, 7), facecolor=THEME['surface'])
        canvas = FigureCanvas(fig)
        canvas.setMinimumHeight(500)
        ax_b = fig.add_subplot(1, 2, 1)
        ax_a = fig.add_subplot(1, 2, 2, sharex=ax_b)

        duration = eeg_raw.shape[1] / FS
        self._plot_stacked(ax_b, eeg_raw, duration, normalize_for_display=True)
        ax_b.set_title("BEFORE — Raw signal", fontsize=11, fontweight='bold',
                       color=THEME['text'], pad=8)

        self._plot_stacked(ax_a, eeg_clean, duration, normalize_for_display=True)
        ax_a.set_title("AFTER — Bandpass + Notch + CAR + ASR + Wavelet",
                       fontsize=11, fontweight='bold', color=THEME['primary'], pad=8)

        fig.tight_layout()
        plot_layout.addWidget(canvas)

        return self._make_scroll_tab(info, [stats_widget, plot_card])

    # ============== STAGE 3: WINDOWING ==============
    def _build_stage3_windowing(self, eeg_clean, window_starts_sec, duration):
        n_windows = len(window_starts_sec)
        overlap_pct = (1 - WIN_STRIDE_SEC / STACK_SEC) * 100

        info = make_stage_card(
            badge_text="STAGE 3 OF 5",
            title_text="Sliding Windows",
            subtitle_text=f"{STACK_SEC:.0f}s windows  ·  {WIN_STRIDE_SEC:.0f}s stride  ·  {overlap_pct:.0f}% overlap",
            body_text=(
                f"The model expects fixed-length input. We slice the cleaned signal into "
                f"{STACK_SEC:.0f}-second chunks ({STACK_LEN} samples each), advancing by {WIN_STRIDE_SEC:.0f} "
                f"seconds between windows. This {overlap_pct:.0f}% overlap means each second of recording "
                f"is seen by multiple windows, giving smoother predictions and reducing the chance of "
                f"missing a brief event right at a window boundary."
            ),
        )

        stats_widget = QtWidgets.QWidget()
        stats_layout = QtWidgets.QHBoxLayout(stats_widget)
        stats_layout.setSpacing(10)
        stats_layout.setContentsMargins(0, 0, 0, 0)

        stats_layout.addWidget(make_stat_chip("Window length", f"{STACK_SEC:.0f} s"))
        stats_layout.addWidget(make_stat_chip("Window samples", f"{STACK_LEN}"))
        stats_layout.addWidget(make_stat_chip("Stride", f"{WIN_STRIDE_SEC:.0f} s"))
        stats_layout.addWidget(make_stat_chip("Overlap", f"{overlap_pct:.0f} %"))
        stats_layout.addWidget(make_stat_chip(
            "Total windows", f"{n_windows}", color=THEME['primary'],
        ))
        stats_layout.addStretch()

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

        header = QtWidgets.QLabel("CLEANED SIGNAL with WINDOW POSITIONS")
        header.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
            color: {THEME['text_muted']};
            margin-bottom: 8px;
        """)
        plot_layout.addWidget(header)

        fig = Figure(figsize=(14, 7), facecolor=THEME['surface'])
        canvas = FigureCanvas(fig)
        canvas.setMinimumHeight(500)

        ax_top = fig.add_subplot(2, 1, 1)
        self._plot_stacked(ax_top, eeg_clean, duration, normalize_for_display=True)
        ax_top.set_title('Cleaned signal', fontsize=11, color=THEME['text'], pad=6)
        ax_top.set_xlabel('')

        ax_bot = fig.add_subplot(2, 1, 2, sharex=ax_top)
        ax_bot.set_facecolor(THEME['surface'])

        for i, start in enumerate(window_starts_sec):
            end = start + STACK_SEC
            color = THEME['primary'] if i % 2 == 0 else THEME['primary_dim']
            ax_bot.axvspan(start, end, ymin=0.1, ymax=0.9,
                           alpha=0.35, color=color, edgecolor='none')
            mid = start + STACK_SEC / 2
            ax_bot.text(mid, 0.5, f"#{i+1}", fontsize=8, ha='center', va='center',
                        color=THEME['text'])

        ax_bot.set_xlim(0, duration)
        ax_bot.set_ylim(0, 1)
        ax_bot.set_yticks([])
        ax_bot.set_xlabel('Time (s)', fontsize=10, color=THEME['text_muted'])
        ax_bot.set_title(f"{n_windows} sliding windows (alternating colors show overlap)",
                          fontsize=10, color=THEME['text_muted'], pad=6)
        for spine in ax_bot.spines.values():
            spine.set_color(THEME['border'])
        ax_bot.tick_params(colors=THEME['text_muted'])

        fig.tight_layout()
        plot_layout.addWidget(canvas)

        return self._make_scroll_tab(info, [stats_widget, plot_card])

    # ============== STAGE 4: NORMALIZATION ==============
    def _build_stage4_normalization(self, eeg_clean, windows, window_starts_sec):
        idx = len(windows) // 2
        normalized_window = windows[idx]
        s = idx * WIN_STRIDE
        raw_window = eeg_clean[:, s:s + STACK_LEN]

        win_mean = raw_window.mean(axis=1)
        win_std = raw_window.std(axis=1)

        info = make_stage_card(
            badge_text="STAGE 4 OF 5",
            title_text="Per-Window Z-Score Normalization",
            subtitle_text="(x − μ_window) / σ_window  ·  every window gets its own stats",
            body_text=(
                "Each window is normalized using only its own mean and standard deviation — not "
                "global stats from the training set. Why? This makes the model robust to drift: "
                "if your electrode contact changes mid-session, or if the next person wearing "
                "the headset has different baseline impedance, every window still arrives at the "
                "model with mean ≈ 0 and std ≈ 1. The live classifier does the exact same thing, "
                "so there's no train/inference mismatch."
            ),
        )

        stats_widget = QtWidgets.QWidget()
        stats_layout = QtWidgets.QHBoxLayout(stats_widget)
        stats_layout.setSpacing(10)
        stats_layout.setContentsMargins(0, 0, 0, 0)

        stats_layout.addWidget(make_stat_chip(
            f"Showing window #{idx+1} of {len(windows)}",
            f"t = {window_starts_sec[idx]:.1f} s",
        ))
        stats_layout.addWidget(make_stat_chip(
            "Mean (before)", f"{win_mean.mean():.2f} μV",
        ))
        stats_layout.addWidget(make_stat_chip(
            "Std (before)", f"{win_std.mean():.2f} μV",
        ))
        stats_layout.addWidget(make_stat_chip(
            "Mean (after)", f"{normalized_window.mean():.4f}", color=THEME['success'],
        ))
        stats_layout.addWidget(make_stat_chip(
            "Std (after)", f"{normalized_window.std():.4f}", color=THEME['success'],
        ))
        stats_layout.addStretch()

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

        header = QtWidgets.QLabel(f"EXAMPLE WINDOW #{idx+1}  ·  BEFORE z-score  vs.  AFTER z-score")
        header.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
            color: {THEME['text_muted']};
            margin-bottom: 8px;
        """)
        plot_layout.addWidget(header)

        fig = Figure(figsize=(16, 7), facecolor=THEME['surface'])
        canvas = FigureCanvas(fig)
        canvas.setMinimumHeight(500)
        ax_b = fig.add_subplot(1, 2, 1)
        ax_a = fig.add_subplot(1, 2, 2)

        t_win = np.arange(STACK_LEN) / FS

        spacing_b = 4 * win_std.mean() if win_std.mean() > 0 else 50
        for ch in range(14):
            ax_b.plot(t_win, raw_window[ch] - raw_window[ch].mean() + (13-ch)*spacing_b,
                       color=COLORS_HEX[ch], linewidth=0.7)
        ax_b.set_yticks([i*spacing_b for i in range(14)])
        ax_b.set_yticklabels(CHANNEL_NAMES[::-1], fontsize=8, color=THEME['text_muted'])
        ax_b.set_xlim(0, STACK_SEC)
        ax_b.set_xlabel('Time (s)', fontsize=10, color=THEME['text_muted'])
        ax_b.set_title('BEFORE — μV scale (varies per channel)',
                        fontsize=11, fontweight='bold', color=THEME['text'], pad=8)
        ax_b.grid(True, alpha=0.15, color=THEME['border'])
        for spine in ax_b.spines.values():
            spine.set_color(THEME['border'])
        ax_b.tick_params(colors=THEME['text_muted'])

        spacing_a = 5
        for ch in range(14):
            ax_a.plot(t_win, normalized_window[ch] + (13-ch)*spacing_a,
                       color=COLORS_HEX[ch], linewidth=0.7)
        ax_a.set_yticks([i*spacing_a for i in range(14)])
        ax_a.set_yticklabels(CHANNEL_NAMES[::-1], fontsize=8, color=THEME['text_muted'])
        ax_a.set_xlim(0, STACK_SEC)
        ax_a.set_xlabel('Time (s)', fontsize=10, color=THEME['text_muted'])
        ax_a.set_title('AFTER — z-score units (mean=0, std=1)',
                        fontsize=11, fontweight='bold', color=THEME['primary'], pad=8)
        ax_a.grid(True, alpha=0.15, color=THEME['border'])
        for spine in ax_a.spines.values():
            spine.set_color(THEME['border'])
        ax_a.tick_params(colors=THEME['text_muted'])

        fig.tight_layout()
        plot_layout.addWidget(canvas)

        return self._make_scroll_tab(info, [stats_widget, plot_card])

    # ============== STAGE 5: CLASSIFICATION (NEW LAYOUT) ==============
    def _build_stage5_classification(self, eeg_raw, windows, preds, probs_arr,
                                      window_starts_sec, duration):
        n_windows = len(preds)
        counts = Counter(preds.tolist())
        most_common_idx = counts.most_common(1)[0][0]
        most_common_cls = self.classes[most_common_idx]
        most_common_pct = counts[most_common_idx] / n_windows * 100

        avg_top_conf = float(np.mean(np.max(probs_arr, axis=1)))
        most_conf_idx = int(np.argmax(np.max(probs_arr, axis=1)))
        least_conf_idx = int(np.argmin(np.max(probs_arr, axis=1)))
        most_conf_t = window_starts_sec[most_conf_idx] + STACK_SEC / 2
        least_conf_t = window_starts_sec[least_conf_idx] + STACK_SEC / 2
        most_conf_cls = self.classes[preds[most_conf_idx]]
        most_conf_p = probs_arr[most_conf_idx, preds[most_conf_idx]] * 100
        least_conf_cls = self.classes[preds[least_conf_idx]]
        least_conf_p = probs_arr[least_conf_idx, preds[least_conf_idx]] * 100

        info = make_stage_card(
            badge_text="STAGE 5 OF 5",
            title_text="Model Predictions",
            subtitle_text=f"CNN-Transformer  ·  {n_windows} predictions  ·  {len(self.classes)} classes",
            body_text=(
                f"The model saw this recording as mostly <b>{most_common_cls}</b> "
                f"({most_common_pct:.0f}% of windows). It was most confident at "
                f"second {most_conf_t:.1f} ({most_conf_cls}, {most_conf_p:.0f}%), "
                f"and least confident at second {least_conf_t:.1f} "
                f"({least_conf_cls}, {least_conf_p:.0f}%). Average top-class "
                f"confidence across all windows: {avg_top_conf*100:.0f}%. "
                f"<br><br><i>Click any class row below to see the actual EEG windows the model "
                f"classified as that class — only the channels relevant to that class are shown.</i>"
            ),
        )

        # ---- BIG RESULT BANNER ----
        result_card = QtWidgets.QFrame()
        result_card.setStyleSheet(f"""
            QFrame {{
                background-color: {CLASS_COLORS.get(most_common_cls, THEME['primary'])};
                border-radius: 12px;
            }}
        """)
        result_card.setMinimumHeight(110)
        result_layout = QtWidgets.QHBoxLayout(result_card)
        result_layout.setContentsMargins(28, 18, 28, 18)

        emoji = CLASS_EMOJI.get(most_common_cls, "🧠")
        emoji_lbl = QtWidgets.QLabel(emoji)
        emoji_lbl.setStyleSheet("font-size: 56px; color: white; background: transparent;")
        result_layout.addWidget(emoji_lbl)

        text_box = QtWidgets.QVBoxLayout()
        text_box.setSpacing(2)

        verdict_label = QtWidgets.QLabel("DOMINANT CLASS")
        verdict_label.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 2px;
            color: rgba(255,255,255,0.75); background: transparent;
        """)
        text_box.addWidget(verdict_label)

        verdict_value = QtWidgets.QLabel(most_common_cls.upper().replace('_', ' '))
        verdict_value.setStyleSheet(f"""
            font-size: 32px; font-weight: 800; color: white; background: transparent;
            letter-spacing: -0.5px;
        """)
        text_box.addWidget(verdict_value)

        verdict_sub = QtWidgets.QLabel(
            f"{most_common_pct:.0f}% of windows  ·  {avg_top_conf*100:.0f}% average confidence"
        )
        verdict_sub.setStyleSheet(f"""
            font-size: 13px; color: rgba(255,255,255,0.85); background: transparent;
        """)
        text_box.addWidget(verdict_sub)

        result_layout.addLayout(text_box)
        result_layout.addStretch()

        # ---- SUMMARY STATS ROW ----
        stats_widget = QtWidgets.QWidget()
        stats_layout = QtWidgets.QHBoxLayout(stats_widget)
        stats_layout.setSpacing(10)
        stats_layout.setContentsMargins(0, 0, 0, 0)

        stats_layout.addWidget(make_stat_chip("Total predictions", f"{n_windows}"))
        stats_layout.addWidget(make_stat_chip("Avg top confidence", f"{avg_top_conf*100:.1f} %",
                                              color=THEME['success']))
        stats_layout.addWidget(make_stat_chip(
            "Peak confidence",
            f"{most_conf_p:.0f}% @ {most_conf_t:.1f}s",
            color=THEME['success'],
        ))
        stats_layout.addWidget(make_stat_chip(
            "Lowest confidence",
            f"{least_conf_p:.0f}% @ {least_conf_t:.1f}s",
            color=THEME['warning'],
        ))
        stats_layout.addStretch()

        # ---- EXPANDABLE CLASS DISTRIBUTION ----
        dist_card = QtWidgets.QFrame()
        dist_card.setStyleSheet(f"""
            QFrame {{
                background-color: {THEME['surface']};
                border: 1px solid {THEME['border']};
                border-radius: 10px;
            }}
        """)
        dist_layout = QtWidgets.QVBoxLayout(dist_card)
        dist_layout.setContentsMargins(20, 14, 20, 14)
        dist_layout.setSpacing(10)

        dist_header = QtWidgets.QLabel("CLASS DISTRIBUTION  ·  click a class to see its windows")
        dist_header.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
            color: {THEME['text_muted']};
        """)
        dist_layout.addWidget(dist_header)

        # Build expandable rows
        for cls in self.classes:
            cls_idx = self.classes.index(cls)
            # Find which windows were predicted as this class
            window_indices = [i for i, p in enumerate(preds) if p == cls_idx]
            windows_for_class = [windows[i] for i in window_indices]

            row = ClassDistributionRow(
                cls_name=cls,
                cls_idx=cls_idx,
                n_windows_total=n_windows,
                counts=counts,
                probs_arr=probs_arr,
                windows_for_class=windows_for_class,
                window_indices=window_indices,
                window_starts_sec=window_starts_sec,
            )
            dist_layout.addWidget(row)

        # ---- TIMELINE PLOT (raw signal + prediction strip — NO probabilities anymore) ----
        timeline_card = QtWidgets.QFrame()
        timeline_card.setStyleSheet(f"""
            QFrame {{
                background-color: {THEME['surface']};
                border: 1px solid {THEME['border']};
                border-radius: 10px;
            }}
        """)
        timeline_layout = QtWidgets.QVBoxLayout(timeline_card)
        timeline_layout.setContentsMargins(16, 14, 16, 14)

        timeline_header = QtWidgets.QLabel("PREDICTION TIMELINE")
        timeline_header.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
            color: {THEME['text_muted']};
            margin-bottom: 6px;
        """)
        timeline_layout.addWidget(timeline_header)

        fig = Figure(figsize=(16, 6), facecolor=THEME['surface'])
        canvas = FigureCanvas(fig)
        canvas.setMinimumHeight(420)

        # 2 stacked subplots: raw signal, prediction strip
        ax1 = fig.add_subplot(2, 1, 1)
        self._plot_stacked(ax1, eeg_raw, duration, normalize_for_display=True)
        ax1.set_title('Raw signal', fontsize=10, color=THEME['text_muted'], pad=4)
        ax1.set_xlabel('')

        ax2 = fig.add_subplot(2, 1, 2, sharex=ax1)
        ax2.set_facecolor(THEME['surface'])
        for i, p in enumerate(preds):
            cls = self.classes[p]
            color = CLASS_COLORS.get(cls, '#777')
            t_start = window_starts_sec[i]
            t_end = t_start + STACK_SEC
            ax2.axvspan(t_start, t_end, alpha=0.55, color=color, edgecolor='none')
        ax2.set_ylim(0, 1)
        ax2.set_yticks([])
        ax2.set_xlim(0, duration)
        ax2.set_xlabel('Time (s)', fontsize=10, color=THEME['text_muted'])
        ax2.set_title('Predicted class per window (color-coded)',
                      fontsize=10, color=THEME['text_muted'], pad=4)
        for spine in ax2.spines.values():
            spine.set_color(THEME['border'])
        ax2.tick_params(colors=THEME['text_muted'])

        # Legend below
        handles = [Patch(facecolor=CLASS_COLORS[c], alpha=0.7, label=c.replace('_',' '))
                   for c in self.classes]
        ax2.legend(handles=handles, ncol=len(self.classes), loc='upper center',
                   bbox_to_anchor=(0.5, -0.18), fontsize=8, frameon=False)

        fig.tight_layout()
        timeline_layout.addWidget(canvas)

        return self._make_scroll_tab(info, [result_card, stats_widget, dist_card, timeline_card])

    def _plot_stacked(self, ax, data, duration, normalize_for_display=True, spacing=4):
        ax.set_facecolor(THEME['surface'])
        n_times = data.shape[1]
        t = np.arange(n_times) / FS

        if normalize_for_display:
            std_per_ch = np.std(data, axis=1, keepdims=True)
            std_per_ch[std_per_ch == 0] = 1.0
            display = (data - data.mean(axis=1, keepdims=True)) / std_per_ch
        else:
            display = data

        for ch in range(14):
            ax.plot(t, display[ch] + (13 - ch) * spacing,
                    color=COLORS_HEX[ch], linewidth=0.6)

        ax.set_yticks([i * spacing for i in range(14)])
        ax.set_yticklabels(CHANNEL_NAMES[::-1], fontsize=8, color=THEME['text_muted'])
        ax.set_xlim(0, duration)
        ax.set_ylim(-spacing, 14 * spacing)
        ax.set_xlabel('Time (s)', fontsize=10, color=THEME['text_muted'])
        ax.grid(True, alpha=0.15, color=THEME['border'])
        ax.tick_params(colors=THEME['text_muted'])
        for spine in ax.spines.values():
            spine.set_color(THEME['border'])
            spine.set_linewidth(0.6)