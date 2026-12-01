"""
LIVE EEG APP for EPOC+ — Light Professional Theme
Tabs: Live Stream + 7 preprocessing comparison tabs (each with educational info card)
Plus: Record (with naming) → Analyze preprocessing → Classify recording (5-stage walkthrough)

Classification code lives in classify_recording.py — this file just imports
ClassifyRecordingWindow and load_classifier_model from it.
"""

# ============================================================
# DLL FIX FOR TORCH ON WINDOWS UNDER VS CODE DEBUGGER
# This MUST run before any other import. Don't move it.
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
    _python_root = os.path.dirname(sys.executable)
    if _python_root not in os.environ.get('PATH', ''):
        os.environ['PATH'] = _python_root + os.pathsep + os.environ.get('PATH', '')

# ============================================================
# Now do the rest of the imports
# ============================================================
import socket
import threading
import time
import csv
import struct
import re
from collections import deque
from pathlib import Path
from datetime import datetime

import numpy as np
from scipy import signal as scipy_signal
import matplotlib.pyplot as plt
import pywt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from PyQt5 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg

# ---- Classification module (separate file) ----
from classify_recording import (
    TORCH_AVAILABLE,
    load_classifier_model,
    ClassifyRecordingWindow,
)

# ---- Live classifier (separate file, can be embedded with shared buffer) ----
try:
    from live_classifier import open_live_classifier
    LIVE_CLASSIFIER_AVAILABLE = True
except Exception as e:
    print(f"⚠ live_classifier.py could not be imported: {e}")
    LIVE_CLASSIFIER_AVAILABLE = False
    open_live_classifier = None

# ==================== CONFIG ====================
RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"
MODEL_DIR = Path(__file__).resolve().parent / 'trained_model'

OFFLINE = '--offline' in sys.argv
HOST = '127.0.0.1'
PORT = 54123
FS = 256
WINDOW_SEC = 15
BUFFER_SIZE = FS * WINDOW_SEC

CHANNEL_NAMES = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
                 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']

ELECTRODE_POSITIONS = {
    'AF3': (-0.30,  0.85), 'AF4': ( 0.30,  0.85),
    'F7':  (-0.70,  0.55), 'F3':  (-0.35,  0.50),
    'F4':  ( 0.35,  0.50), 'F8':  ( 0.70,  0.55),
    'FC5': (-0.55,  0.20), 'FC6': ( 0.55,  0.20),
    'T7':  (-0.85,  0.00), 'T8':  ( 0.85,  0.00),
    'P7':  (-0.70, -0.55), 'P8':  ( 0.70, -0.55),
    'O1':  (-0.30, -0.85), 'O2':  ( 0.30, -0.85),
}

CHANNEL_INFO = {
    'AF3': {'region': 'Anterior Frontal Left',  'function': 'Eye blinks, vertical eye movement, frontal cognition', 'test': 'Blink 3 times — this should spike'},
    'AF4': {'region': 'Anterior Frontal Right', 'function': 'Eye blinks, vertical eye movement, frontal cognition', 'test': 'Blink 3 times — this should spike'},
    'F7':  {'region': 'Frontal Lateral Left',   'function': 'Horizontal eye movement (looking left/right), language', 'test': 'Look hard left, then hard right'},
    'F8':  {'region': 'Frontal Lateral Right',  'function': 'Horizontal eye movement, frontal-right cognition', 'test': 'Look hard left, then hard right'},
    'F3':  {'region': 'Frontal Central Left',   'function': 'Cognitive load, working memory, motor planning (right side)', 'test': 'Do mental math — count back from 100 by 7s'},
    'F4':  {'region': 'Frontal Central Right',  'function': 'Cognitive load, working memory, motor planning (left side)', 'test': 'Do mental math — count back from 100 by 7s'},
    'FC5': {'region': 'Fronto-Central Left',    'function': 'Forehead muscles, jaw clench, motor cortex (right side)', 'test': 'Clench your jaw or raise eyebrows'},
    'FC6': {'region': 'Fronto-Central Right',   'function': 'Forehead muscles, jaw clench, motor cortex (left side)', 'test': 'Clench your jaw or raise eyebrows'},
    'T7':  {'region': 'Temporal Left',          'function': 'Jaw clench, chewing, hearing (left side)', 'test': 'Clench teeth hard for 2 seconds'},
    'T8':  {'region': 'Temporal Right',         'function': 'Jaw clench, chewing, hearing (right side)', 'test': 'Clench teeth hard for 2 seconds'},
    'P7':  {'region': 'Parietal-Temporal Left', 'function': 'Visual attention, spatial awareness (right side)', 'test': 'Track a moving finger with your eyes'},
    'P8':  {'region': 'Parietal-Temporal Right','function': 'Visual attention, spatial awareness (left side)', 'test': 'Track a moving finger with your eyes'},
    'O1':  {'region': 'Occipital Left',         'function': 'Vision, alpha rhythm when eyes closed', 'test': 'Close your eyes for 5 seconds — alpha waves appear'},
    'O2':  {'region': 'Occipital Right',        'function': 'Vision, alpha rhythm when eyes closed', 'test': 'Close your eyes for 5 seconds — alpha waves appear'},
}

CYKIT_TO_EMOTIV = [2, 3, 0, 1, 4, 5, 6, 7, 8, 9, 12, 13, 10, 11]


# ==================== FILTER METADATA ====================
FILTER_MODES = [
    {
        'mode_key':  'Filter only (0.5–40 Hz)',
        'tab_name':  'Bandpass',
        'full_name': 'Bandpass Filter',
        'subtitle':  'Butterworth band-pass · 0.5 – 40 Hz',
        'purpose':   'Keeps only the EEG-relevant frequency range. Removes very slow drifts (sweat, electrode polarization) below 0.5 Hz and high-frequency electrical noise above 40 Hz.',
        'params':    [('Type', 'Butterworth'), ('Order', '4'), ('Low cut', '0.5 Hz'), ('High cut', '40 Hz'), ('Method', 'Zero-phase (sosfiltfilt)')],
        'removes':   'DC drift · Low-frequency artifacts · High-frequency noise',
        'keeps':     'All EEG bands: Delta, Theta, Alpha, Beta, Low Gamma',
    },
    {
        'mode_key':  'Notch only (50 Hz)',
        'tab_name':  'Notch',
        'full_name': 'Notch Filter',
        'subtitle':  'IIR notch · 50 Hz center',
        'purpose':   'Removes powerline interference at 50 Hz (Europe/Asia). Targets a very narrow frequency band, so brain signals stay intact.',
        'params':    [('Type', 'IIR notch'), ('Center freq', '50 Hz'), ('Q factor', '30'), ('Bandwidth', '~1.7 Hz')],
        'removes':   'Powerline (mains) hum at 50 Hz',
        'keeps':     'Everything else — only a narrow slice around 50 Hz is attenuated',
    },
    {
        'mode_key':  'ASR only',
        'tab_name':  'ASR',
        'full_name': 'Artifact Subspace Reconstruction',
        'subtitle':  'Adaptive amplitude attenuation',
        'purpose':   'Detects high-amplitude bursts (blinks, jaw clenches, movement) per channel using a robust statistical baseline, and attenuates them. Restores artifact segments toward "normal" RMS.',
        'params':    [('Window', '1.0 s'), ('Z-threshold', '5.0'), ('Statistic', 'Robust median + MAD'), ('Action', 'Per-window scaling')],
        'removes':   'High-amplitude bursts · Blinks · Muscle spikes · Movement artifacts',
        'keeps':     'Baseline brain activity in artifact-free segments',
    },
    {
        'mode_key':  'Wavelet only',
        'tab_name':  'Wavelet',
        'full_name': 'Wavelet Denoising',
        'subtitle':  'Daubechies-4 · Soft thresholding',
        'purpose':   'Decomposes the signal into wavelet coefficients at multiple scales, then suppresses small (noise-like) coefficients while preserving large (signal-like) ones. Excellent for removing random noise without distorting peaks.',
        'params':    [('Wavelet', 'Daubechies-4 (db4)'), ('Levels', '3'), ('Threshold', 'Universal (sigma · √(2·ln N))'), ('Mode', 'Soft thresholding')],
        'removes':   'Random / Gaussian noise · Small high-freq jitter',
        'keeps':     'Sharp peaks · Transient events · Signal morphology',
    },
    {
        'mode_key':  'Normalize only (z-score)',
        'tab_name':  'Z-Score',
        'full_name': 'Z-Score Normalization',
        'subtitle':  'Per-channel standardization',
        'purpose':   'Subtracts each channel\'s mean and divides by its standard deviation. Result: every channel has mean 0 and std 1, making cross-channel comparisons fair regardless of impedance differences.',
        'params':    [('Operation', '(x − μ) / σ'), ('Per-channel', 'Yes'), ('Output mean', '0'), ('Output std', '1')],
        'removes':   'Inter-channel amplitude differences · Baseline offsets',
        'keeps':     'Signal shape and timing — only the scale changes',
    },
    {
        'mode_key':  'Filter + Notch',
        'tab_name':  'Bandpass + Notch',
        'full_name': 'Bandpass + Notch (Standard Cleanup)',
        'subtitle':  '0.5 – 40 Hz + 50 Hz notch',
        'purpose':   'The typical first-pass cleanup for EEG: keeps the brain frequency range AND kills powerline interference. This is what most clinical and research papers use as a baseline preprocessing step.',
        'params':    [('Stage 1', 'Butterworth 0.5–40 Hz'), ('Stage 2', 'IIR notch 50 Hz, Q=30'), ('Order', 'Sequential')],
        'removes':   'DC drift + Powerline + High-freq noise',
        'keeps':     'EEG frequency bands intact',
    },
    {
        'mode_key':  'Filter + Notch + ASR + Wav + Norm',
        'tab_name':  'Full Pipeline',
        'full_name': 'Full Preprocessing Pipeline',
        'subtitle':  'Bandpass → Notch → ASR → Wavelet → Z-Score',
        'purpose':   'Complete cascade applied in research-grade pipelines. Each stage targets a different artifact type. The final z-score makes the output ready for ML models or cross-subject comparisons.',
        'params':    [('Stage 1', 'Bandpass 0.5–40 Hz'), ('Stage 2', 'Notch 50 Hz'), ('Stage 3', 'ASR (z=5, win=1s)'), ('Stage 4', 'Wavelet db4 (3 levels)'), ('Stage 5', 'Z-score per channel')],
        'removes':   'Drift + Powerline + Bursts + Noise + Scale differences',
        'keeps':     'Clean, normalized neural signal',
    },
]

LIVE_FILTER_MODES = [m['mode_key'] for m in FILTER_MODES]


# ==================== LIGHT THEME PALETTE ====================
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

SPACING = 200
SPACING_NORM = 5
LINE_WIDTH = 1.8

os.makedirs(RECORDINGS_DIR, exist_ok=True)

buffers = [deque([0.0] * BUFFER_SIZE, maxlen=BUFFER_SIZE) for _ in range(14)]
buffer_lock = threading.Lock()

is_recording = False
recorded_data = []
recording_lock = threading.Lock()
last_saved_file = [None]
connection_ok = [False]  # shared with embedded live_classifier


# ==================== GLOBAL STYLESHEET ====================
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

QTabWidget::pane {{
    border: none;
    background-color: {THEME['bg']};
    top: -1px;
}}

QTabWidget::tab-bar {{
    alignment: left;
}}

QTabBar {{
    background-color: {THEME['bg']};
    border-bottom: 1px solid {THEME['border']};
}}

QTabBar::tab {{
    background: transparent;
    color: {THEME['text_muted']};
    padding: 11px 18px;
    border: none;
    border-bottom: 2px solid transparent;
    font-size: 13px;
    font-weight: 500;
    margin-right: 2px;
}}

QTabBar::tab:hover {{
    color: {THEME['text']};
}}

QTabBar::tab:selected {{
    color: {THEME['primary']};
    border-bottom: 2px solid {THEME['primary']};
    font-weight: 600;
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

QPushButton:pressed {{
    background-color: {THEME['border']};
}}

QPushButton:disabled {{
    color: {THEME['text_dim']};
    background-color: {THEME['surface_alt']};
}}

QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: {THEME['border_strong']};
    border-radius: 5px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{
    background: {THEME['text_dim']};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 0;
}}
QScrollBar::handle:horizontal {{
    background: {THEME['border_strong']};
    border-radius: 5px;
    min-width: 30px;
}}

QToolTip {{
    background-color: {THEME['text']};
    color: {THEME['surface']};
    border: none;
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 12px;
}}

QScrollArea {{
    border: none;
    background-color: {THEME['bg']};
}}

QListWidget {{
    background-color: {THEME['surface']};
    border: 1px solid {THEME['border']};
    border-radius: 8px;
    padding: 4px;
}}

QListWidget::item {{
    padding: 10px 12px;
    border-radius: 6px;
    color: {THEME['text']};
}}

QListWidget::item:selected {{
    background-color: {THEME['primary_bg']};
    color: {THEME['primary']};
}}

QListWidget::item:hover {{
    background-color: {THEME['surface_alt']};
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
"""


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
        print("✗ Could not connect to CyKit. Make sure it's running.")
        return

    BYTES_PER_SAMPLE = 14 * 4
    buffer = b''

    while True:
        try:
            data = sock.recv(4096)
            if not data:
                break
            buffer += data

            while len(buffer) >= BYTES_PER_SAMPLE:
                sample_bytes = buffer[:BYTES_PER_SAMPLE]
                buffer = buffer[BYTES_PER_SAMPLE:]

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


# ==================== PREPROCESSING (live tab axis convention: (n_samples, n_channels)) ====================

def apply_filter(eeg):
    sos_hp = scipy_signal.butter(4, 0.5, btype='highpass', fs=FS, output='sos')
    sos_lp = scipy_signal.butter(4, 40, btype='lowpass', fs=FS, output='sos')
    out = scipy_signal.sosfiltfilt(sos_hp, eeg, axis=0)
    out = scipy_signal.sosfiltfilt(sos_lp, out, axis=0)
    return out

def apply_notch(eeg):
    b, a = scipy_signal.iirnotch(50, Q=30, fs=FS)
    return scipy_signal.filtfilt(b, a, eeg, axis=0)

def apply_asr(eeg, z_thresh=5.0, win_sec=1.0):
    out = eeg.copy()
    n_samples, n_channels = eeg.shape
    win_len = int(win_sec * FS)
    if win_len <= 0 or win_len > n_samples:
        return out
    n_win = n_samples // win_len
    if n_win < 2:
        return out

    for ch in range(n_channels):
        x = eeg[:, ch]
        rms_vals = np.array([
            np.sqrt(np.mean(x[w * win_len:(w + 1) * win_len] ** 2))
            for w in range(n_win)
        ])
        median_rms = np.median(rms_vals)
        mad_rms = np.median(np.abs(rms_vals - median_rms)) + 1e-8
        z_scores = (rms_vals - median_rms) / mad_rms

        for w in range(n_win):
            if z_scores[w] > z_thresh:
                start = w * win_len
                end = (w + 1) * win_len
                factor = median_rms / (rms_vals[w] + 1e-8)
                out[start:end, ch] = x[start:end] * factor
    return out

def apply_wavelet(eeg, wavelet='db4', level=3):
    n_samples, n_channels = eeg.shape
    out = np.zeros_like(eeg)
    for ch in range(n_channels):
        x = eeg[:, ch]
        coeffs = pywt.wavedec(x, wavelet, level=level)
        detail = coeffs[-1]
        sigma = np.median(np.abs(detail)) / 0.6745 if detail.size > 0 else 0.0
        if sigma == 0:
            out[:, ch] = x
            continue
        uth = sigma * np.sqrt(2 * np.log(len(x)))
        new_coeffs = [coeffs[0]] + [pywt.threshold(c, value=uth, mode='soft')
                                    for c in coeffs[1:]]
        x_rec = pywt.waverec(new_coeffs, wavelet)
        out[:, ch] = x_rec[:n_samples]
    return out

def apply_norm(eeg):
    mean = eeg.mean(axis=0, keepdims=True)
    std = eeg.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (eeg - mean) / std

def apply_mode(eeg, mode):
    if mode == 'Filter only (0.5–40 Hz)':
        return apply_filter(eeg)
    elif mode == 'Notch only (50 Hz)':
        return apply_notch(eeg)
    elif mode == 'ASR only':
        return apply_asr(eeg)
    elif mode == 'Wavelet only':
        return apply_wavelet(eeg)
    elif mode == 'Normalize only (z-score)':
        return apply_norm(eeg)
    elif mode == 'Filter + Notch':
        return apply_notch(apply_filter(eeg))
    elif mode == 'Filter + Notch + ASR + Wav + Norm':
        out = apply_filter(eeg)
        out = apply_notch(out)
        out = apply_asr(out)
        out = apply_wavelet(out)
        out = apply_norm(out)
        return out
    else:
        return eeg


def compute_alpha_power(data, fs=FS):
    """Compute alpha (8-12 Hz) power on already-filtered occipital data."""
    n_samples = data.shape[0]
    if n_samples < fs:
        return 0.0
    freqs, psd = scipy_signal.welch(data, fs=fs, nperseg=min(fs*2, n_samples), axis=0)
    psd_avg = psd.mean(axis=1) if psd.ndim > 1 else psd
    mask = (freqs >= 8) & (freqs <= 12)
    if not mask.any():
        return 0.0
    integrate = getattr(np, 'trapezoid', None) or np.trapz
    return float(integrate(psd_avg[mask], freqs[mask]))


# ==================== STATUS DOT ====================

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


# ==================== HEAD HEATMAP ====================

class HeadHeatmapWidget(QtWidgets.QWidget):
    electrodeClicked = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(280)
        self.setMinimumWidth(300)
        self.setMouseTracking(True)
        self.activities = {name: 0.0 for name in CHANNEL_NAMES}
        self.electrode_screen_positions = {}
        self.electrode_radius_px = 22
        self.hovered_electrode = None

    def set_activities(self, activities):
        self.activities = activities
        self.update()

    def mouseMoveEvent(self, event):
        mx, my = event.x(), event.y()
        hovered = None
        for name, (sx, sy) in self.electrode_screen_positions.items():
            dx = mx - sx
            dy = my - sy
            if (dx * dx + dy * dy) <= (self.electrode_radius_px ** 2):
                hovered = name
                break

        if hovered != self.hovered_electrode:
            self.hovered_electrode = hovered
            if hovered:
                info = CHANNEL_INFO.get(hovered, {})
                tooltip = (f"<b>{hovered}</b> — {info.get('region','')}<br>"
                           f"{info.get('function','')}<br>"
                           f"<i>🧪 {info.get('test','')}</i>")
                QtWidgets.QToolTip.showText(event.globalPos(), tooltip, self)
            else:
                QtWidgets.QToolTip.hideText()
            self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if self.hovered_electrode:
            self.electrodeClicked.emit(self.hovered_electrode)
        super().mousePressEvent(event)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)

        w = self.width()
        h = self.height()
        cx = w / 2
        cy = h / 2
        radius = min(w, h) / 2 - 30

        painter.setPen(QtGui.QPen(QtGui.QColor(THEME['border_strong']), 1.5))
        painter.setBrush(QtGui.QBrush(QtGui.QColor(THEME['surface_alt'])))
        painter.drawEllipse(int(cx - radius), int(cy - radius),
                            int(radius * 2), int(radius * 2))

        nose_pts = [
            QtCore.QPointF(cx, cy - radius - 18),
            QtCore.QPointF(cx - 12, cy - radius + 2),
            QtCore.QPointF(cx + 12, cy - radius + 2),
        ]
        painter.setBrush(QtGui.QBrush(QtGui.QColor(THEME['border'])))
        painter.setPen(QtGui.QPen(QtGui.QColor(THEME['border_strong']), 1))
        painter.drawPolygon(QtGui.QPolygonF(nose_pts))

        painter.setPen(QtGui.QColor(THEME['text_dim']))
        font = QtGui.QFont('Inter', 8)
        font.setBold(True)
        font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 1.0)
        painter.setFont(font)
        painter.drawText(int(cx - 22), int(cy - radius - 24), "FRONT")

        electrode_radius = max(18, int(radius * 0.13))
        self.electrode_radius_px = electrode_radius
        font = QtGui.QFont('Inter', 9)
        font.setBold(True)
        painter.setFont(font)

        self.electrode_screen_positions = {}

        for name in CHANNEL_NAMES:
            ex, ey = ELECTRODE_POSITIONS[name]
            screen_x = cx + ex * radius * 0.85
            screen_y = cy - ey * radius * 0.85
            self.electrode_screen_positions[name] = (screen_x, screen_y)

            activity = self.activities.get(name, 0.0)
            activity = max(0.0, min(1.0, activity))
            color = self._activity_to_color(activity)

            if activity > 0.4:
                glow_size = electrode_radius + int(activity * 10)
                glow_color = QtGui.QColor(color)
                glow_color.setAlpha(int(70 * activity))
                painter.setBrush(QtGui.QBrush(glow_color))
                painter.setPen(QtCore.Qt.NoPen)
                painter.drawEllipse(
                    int(screen_x - glow_size), int(screen_y - glow_size),
                    glow_size * 2, glow_size * 2
                )

            if self.hovered_electrode == name:
                ring_size = electrode_radius + 5
                painter.setBrush(QtCore.Qt.NoBrush)
                painter.setPen(QtGui.QPen(QtGui.QColor(THEME['primary']), 2))
                painter.drawEllipse(
                    int(screen_x - ring_size), int(screen_y - ring_size),
                    ring_size * 2, ring_size * 2
                )

            painter.setPen(QtGui.QPen(QtGui.QColor(THEME['border_strong']), 1.2))
            painter.setBrush(QtGui.QBrush(color))
            painter.drawEllipse(
                int(screen_x - electrode_radius),
                int(screen_y - electrode_radius),
                electrode_radius * 2, electrode_radius * 2
            )

            text_color = QtGui.QColor('white') if activity > 0.45 else QtGui.QColor(THEME['text'])
            painter.setPen(text_color)
            text_rect = QtCore.QRectF(
                screen_x - electrode_radius, screen_y - electrode_radius,
                electrode_radius * 2, electrode_radius * 2
            )
            painter.drawText(text_rect, QtCore.Qt.AlignCenter, name)

    def _activity_to_color(self, a):
        if a < 0.25:
            t = a / 0.25
            r = int(203 * (1 - t) + 165 * t)
            g = int(213 * (1 - t) + 220 * t)
            b = int(225 * (1 - t) + 235 * t)
        elif a < 0.5:
            t = (a - 0.25) / 0.25
            r = int(165 * (1 - t) + 110 * t)
            g = int(220 * (1 - t) + 220 * t)
            b = int(235 * (1 - t) + 140 * t)
        elif a < 0.75:
            t = (a - 0.5) / 0.25
            r = int(110 * (1 - t) + 245 * t)
            g = int(220 * (1 - t) + 200 * t)
            b = int(140 * (1 - t) + 80 * t)
        else:
            t = (a - 0.75) / 0.25
            r = int(245 * (1 - t) + 220 * t)
            g = int(200 * (1 - t) + 60 * t)
            b = int(80 * (1 - t) + 60 * t)
        return QtGui.QColor(r, g, b)


# ==================== TAB WIDGETS ====================

class GradientBar(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(8)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        gradient = QtGui.QLinearGradient(0, 0, self.width(), 0)
        gradient.setColorAt(0.0,  QtGui.QColor(203, 213, 225))
        gradient.setColorAt(0.25, QtGui.QColor(110, 220, 235))
        gradient.setColorAt(0.5,  QtGui.QColor(110, 220, 140))
        gradient.setColorAt(0.75, QtGui.QColor(245, 200, 80))
        gradient.setColorAt(1.0,  QtGui.QColor(220, 60, 60))
        painter.setBrush(QtGui.QBrush(gradient))
        painter.setPen(QtCore.Qt.NoPen)
        painter.drawRoundedRect(0, 0, self.width(), self.height(), 4, 4)


class FilterInfoCard(QtWidgets.QFrame):
    """Educational header card shown at the top of each filter comparison tab."""

    def __init__(self, filter_meta):
        super().__init__()
        self.filter_meta = filter_meta
        self.is_expanded = True

        self.setStyleSheet(f"""
            FilterInfoCard {{
                background-color: {THEME['surface']};
                border: 1px solid {THEME['border']};
                border-radius: 10px;
            }}
        """)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(20, 16, 20, 16)
        outer.setSpacing(10)

        title_row = QtWidgets.QHBoxLayout()
        title_row.setSpacing(10)

        title_box = QtWidgets.QVBoxLayout()
        title_box.setSpacing(2)

        title = QtWidgets.QLabel(filter_meta['full_name'])
        title.setStyleSheet(f"""
            font-size: 16px; font-weight: 700; color: {THEME['text']};
            letter-spacing: -0.2px;
        """)
        title_box.addWidget(title)

        subtitle = QtWidgets.QLabel(filter_meta['subtitle'])
        subtitle.setStyleSheet(f"""
            font-size: 12px; color: {THEME['primary']};
            font-weight: 500; font-family: 'JetBrains Mono', 'Consolas', monospace;
        """)
        title_box.addWidget(subtitle)

        title_row.addLayout(title_box)
        title_row.addStretch()

        self.btn_toggle = QtWidgets.QPushButton("Hide details ▴")
        self.btn_toggle.setStyleSheet(f"""
            QPushButton {{
                background-color: transparent;
                color: {THEME['text_muted']};
                border: 1px solid {THEME['border']};
                border-radius: 5px;
                padding: 6px 12px;
                font-size: 11px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {THEME['surface_alt']};
                color: {THEME['text']};
            }}
        """)
        self.btn_toggle.setMaximumHeight(30)
        self.btn_toggle.clicked.connect(self.toggle_details)
        title_row.addWidget(self.btn_toggle)

        outer.addLayout(title_row)

        self.body = QtWidgets.QWidget()
        body_layout = QtWidgets.QVBoxLayout(self.body)
        body_layout.setContentsMargins(0, 4, 0, 0)
        body_layout.setSpacing(12)

        purpose = QtWidgets.QLabel(filter_meta['purpose'])
        purpose.setWordWrap(True)
        purpose.setStyleSheet(f"""
            font-size: 13px; color: {THEME['text']};
            line-height: 1.5;
        """)
        body_layout.addWidget(purpose)

        cols_row = QtWidgets.QHBoxLayout()
        cols_row.setSpacing(16)

        params_col = self._make_section("PARAMETERS", THEME['text_muted'])
        for label, value in filter_meta['params']:
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(8)

            lbl = QtWidgets.QLabel(label)
            lbl.setStyleSheet(f"font-size: 11px; color: {THEME['text_muted']};")
            lbl.setFixedWidth(85)

            val = QtWidgets.QLabel(value)
            val.setStyleSheet(f"""
                font-size: 11px; color: {THEME['text']};
                font-family: 'JetBrains Mono', 'Consolas', monospace;
                font-weight: 500;
            """)
            val.setWordWrap(True)

            row.addWidget(lbl)
            row.addWidget(val, stretch=1)
            params_col['layout'].addLayout(row)

        cols_row.addWidget(params_col['frame'], stretch=2)

        removes_col = self._make_section("REMOVES", THEME['danger'])
        for chip_text in filter_meta['removes'].split(' · '):
            chip = QtWidgets.QLabel(f"  ✕  {chip_text.strip()}  ")
            chip.setStyleSheet(f"""
                font-size: 11px; color: {THEME['danger']};
                background-color: {THEME['danger_bg']};
                border: 1px solid {THEME['danger']};
                border-radius: 10px;
                padding: 3px 8px;
                margin-bottom: 3px;
            """)
            chip.setAlignment(QtCore.Qt.AlignLeft)
            removes_col['layout'].addWidget(chip)
        removes_col['layout'].addStretch()
        cols_row.addWidget(removes_col['frame'], stretch=1)

        keeps_col = self._make_section("PRESERVES", THEME['success'])
        for chip_text in filter_meta['keeps'].split(' · '):
            chip = QtWidgets.QLabel(f"  ✓  {chip_text.strip()}  ")
            chip.setStyleSheet(f"""
                font-size: 11px; color: {THEME['success']};
                background-color: {THEME['success_bg']};
                border: 1px solid {THEME['success']};
                border-radius: 10px;
                padding: 3px 8px;
                margin-bottom: 3px;
            """)
            chip.setAlignment(QtCore.Qt.AlignLeft)
            keeps_col['layout'].addWidget(chip)
        keeps_col['layout'].addStretch()
        cols_row.addWidget(keeps_col['frame'], stretch=1)

        body_layout.addLayout(cols_row)
        outer.addWidget(self.body)

    def _make_section(self, header_text, accent_color):
        frame = QtWidgets.QFrame()
        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        header = QtWidgets.QLabel(header_text)
        header.setStyleSheet(f"""
            font-size: 10px; font-weight: 700; letter-spacing: 1.5px;
            color: {accent_color};
            border-bottom: 1px solid {THEME['border']};
            padding-bottom: 4px; padding-top: 0;
        """)
        layout.addWidget(header)

        return {'frame': frame, 'layout': layout}

    def toggle_details(self):
        if self.is_expanded:
            self.body.hide()
            self.btn_toggle.setText("Show details ▾")
            self.is_expanded = False
        else:
            self.body.show()
            self.btn_toggle.setText("Hide details ▴")
            self.is_expanded = True


# ==================== LIVE TABS ====================

class LiveRawTab(QtWidgets.QWidget):
    """Live raw waveform + eyes/blinks + heatmap."""

    BLINK_DETECT_WIN_SEC = 1.0
    BLINK_REFRACTORY_SEC = 0.3

    EYES_WINDOW_SEC = 3.0
    EYES_CALIBRATION_SEC = 8.0
    EYES_THRESHOLD_RATIO = 2.5
    EYES_MIN_ALPHA = 1.5

    def __init__(self):
        super().__init__()

        self.last_metric_compute = 0.0
        self.total_blinks = 0
        self.last_blink_time = 0.0
        self.session_start_time = time.time()
        self.activity_smooth = np.zeros(14)

        self.eyes_baseline_alpha = None
        self.eyes_calibration_samples = []
        self.eyes_app_start_time = time.time()
        self.eyes_smooth_alpha = None
        self.eyes_state = "OPEN"
        self.eyes_state_changed_at = time.time()

        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setSpacing(16)
        main_layout.setContentsMargins(20, 20, 20, 20)

        top_row = QtWidgets.QHBoxLayout()
        top_row.setSpacing(12)

        self.eyes_label = self._make_metric_card("EYES", "Calibrating…", "👁")
        top_row.addWidget(self.eyes_label['frame'], stretch=1)

        self.blink_label = self._make_metric_card("BLINKS", "0", "👀")
        top_row.addWidget(self.blink_label['frame'], stretch=1)

        btn_box = QtWidgets.QVBoxLayout()
        btn_box.setSpacing(6)

        self.btn_reset_blinks = QtWidgets.QPushButton("Reset blinks")
        self.btn_reset_blinks.setMaximumHeight(34)
        self.btn_reset_blinks.clicked.connect(self.reset_blink_count)
        btn_box.addWidget(self.btn_reset_blinks)

        self.btn_recalibrate = QtWidgets.QPushButton("Recalibrate eyes")
        self.btn_recalibrate.setMaximumHeight(34)
        self.btn_recalibrate.setStyleSheet(f"""
            QPushButton {{
                background-color: {THEME['primary_bg']};
                color: {THEME['primary']};
                border: 1px solid {THEME['primary']};
                border-radius: 6px;
                padding: 6px 12px;
                font-size: 12px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background-color: {THEME['primary']};
                color: white;
            }}
        """)
        self.btn_recalibrate.clicked.connect(self.recalibrate_eyes)
        btn_box.addWidget(self.btn_recalibrate)

        btn_widget = QtWidgets.QWidget()
        btn_widget.setLayout(btn_box)
        btn_widget.setMaximumWidth(140)
        top_row.addWidget(btn_widget)

        main_layout.addLayout(top_row)

        self.info_banner = QtWidgets.QLabel("")
        self.info_banner.setAlignment(QtCore.Qt.AlignCenter)
        self.info_banner.setStyleSheet(f"""
            font-size: 13px; padding: 14px 18px;
            background-color: {THEME['primary_bg']};
            border: 1px solid {THEME['primary']};
            border-radius: 8px;
            color: {THEME['text']};
        """)
        self.info_banner.setWordWrap(True)
        self.info_banner.hide()
        main_layout.addWidget(self.info_banner)

        middle_row = QtWidgets.QHBoxLayout()
        middle_row.setSpacing(16)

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

        plot_header = QtWidgets.QLabel("LIVE EEG STREAM")
        plot_header.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
            color: {THEME['text_muted']};
        """)
        plot_card_layout.addWidget(plot_header)

        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setBackground(THEME['surface'])
        self.plot_widget.setLabel('bottom', 'Time (s)', color=THEME['text_muted'])
        self.plot_widget.setXRange(0, WINDOW_SEC)
        self.plot_widget.setYRange(-SPACING, 14 * SPACING)
        self.plot_widget.showGrid(x=True, y=True, alpha=0.08)

        for ax_name in ('left', 'bottom'):
            ax = self.plot_widget.getAxis(ax_name)
            ax.setPen(pg.mkPen(color=THEME['border']))
            ax.setTextPen(pg.mkPen(color=THEME['text_muted']))

        plot_card_layout.addWidget(self.plot_widget)
        middle_row.addWidget(plot_card, stretch=3)

        t_axis = np.arange(BUFFER_SIZE) / FS
        self.curves = []
        for ch in range(14):
            pen = pg.mkPen(color=COLORS[ch], width=LINE_WIDTH)
            curve = self.plot_widget.plot(t_axis, np.zeros(BUFFER_SIZE) + (13-ch)*SPACING, pen=pen)
            self.curves.append(curve)

        yaxis = self.plot_widget.getAxis('left')
        ticks = [(i * SPACING, CHANNEL_NAMES[13 - i]) for i in range(14)]
        yaxis.setTicks([ticks])

        heatmap_card = QtWidgets.QFrame()
        heatmap_card.setStyleSheet(f"""
            QFrame {{
                background-color: {THEME['surface']};
                border: 1px solid {THEME['border']};
                border-radius: 10px;
            }}
        """)
        heatmap_box = QtWidgets.QVBoxLayout(heatmap_card)
        heatmap_box.setSpacing(6)
        heatmap_box.setContentsMargins(16, 14, 16, 14)

        heatmap_title = QtWidgets.QLabel("BRAIN ACTIVITY")
        heatmap_title.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 1.5px;
            color: {THEME['text_muted']};
        """)
        heatmap_box.addWidget(heatmap_title)

        hint = QtWidgets.QLabel("Hover electrodes to learn what they detect")
        hint.setStyleSheet(f"font-size: 11px; color: {THEME['text_dim']};")
        heatmap_box.addWidget(hint)

        self.heatmap = HeadHeatmapWidget()
        self.heatmap.electrodeClicked.connect(self._on_electrode_clicked)
        heatmap_box.addWidget(self.heatmap, stretch=1)

        legend_container = QtWidgets.QWidget()
        legend_layout = QtWidgets.QVBoxLayout(legend_container)
        legend_layout.setContentsMargins(0, 4, 0, 0)
        legend_layout.setSpacing(4)

        self.gradient_bar = GradientBar()
        legend_layout.addWidget(self.gradient_bar)

        legend_text = QtWidgets.QHBoxLayout()
        lbl_lo = QtWidgets.QLabel("QUIET")
        lbl_lo.setStyleSheet(f"font-size: 10px; color: {THEME['text_dim']}; letter-spacing: 1.2px; font-weight: 500;")
        lbl_hi = QtWidgets.QLabel("ACTIVE")
        lbl_hi.setStyleSheet(f"font-size: 10px; color: {THEME['text_dim']}; letter-spacing: 1.2px; font-weight: 500;")
        lbl_hi.setAlignment(QtCore.Qt.AlignRight)
        legend_text.addWidget(lbl_lo)
        legend_text.addWidget(lbl_hi)
        legend_layout.addLayout(legend_text)

        heatmap_box.addWidget(legend_container)
        middle_row.addWidget(heatmap_card, stretch=2)

        main_layout.addLayout(middle_row, stretch=1)

    def _make_metric_card(self, label, value, icon):
        frame = QtWidgets.QFrame()
        frame.setStyleSheet(f"""
            QFrame {{
                background-color: {THEME['surface']};
                border: 1px solid {THEME['border']};
                border-radius: 10px;
            }}
        """)
        frame.setMaximumHeight(76)

        layout = QtWidgets.QHBoxLayout(frame)
        layout.setContentsMargins(20, 12, 20, 12)
        layout.setSpacing(14)

        icon_lbl = QtWidgets.QLabel(icon)
        icon_lbl.setStyleSheet(f"font-size: 28px; color: {THEME['primary']};")
        layout.addWidget(icon_lbl)

        text_box = QtWidgets.QVBoxLayout()
        text_box.setSpacing(2)

        lbl = QtWidgets.QLabel(label)
        lbl.setStyleSheet(f"""
            font-size: 10px; font-weight: 600; letter-spacing: 1.5px;
            color: {THEME['text_muted']};
        """)
        text_box.addWidget(lbl)

        val = QtWidgets.QLabel(value)
        val.setStyleSheet(f"""
            font-size: 22px; font-weight: 700;
            color: {THEME['text']};
        """)
        text_box.addWidget(val)

        layout.addLayout(text_box)
        layout.addStretch()

        return {'frame': frame, 'icon': icon_lbl, 'label': lbl, 'value': val}

    def _on_electrode_clicked(self, name):
        info = CHANNEL_INFO.get(name)
        if not info:
            return
        self.info_banner.setText(
            f"<b style='color:{THEME['primary']};font-size:14px;'>{name}</b> "
            f"<span style='color:{THEME['text_muted']};'>— {info['region']}</span><br>"
            f"<span style='color:{THEME['text']};'>{info['function']}</span><br>"
            f"<span style='color:{THEME['warning']};'>🧪 {info['test']}</span>"
        )
        self.info_banner.show()
        QtCore.QTimer.singleShot(5000, self.info_banner.hide)

    def reset_blink_count(self):
        self.total_blinks = 0
        self.session_start_time = time.time()
        self.blink_label['value'].setText("0")

    def recalibrate_eyes(self):
        self.eyes_baseline_alpha = None
        self.eyes_calibration_samples = []
        self.eyes_app_start_time = time.time()
        self.eyes_smooth_alpha = None
        self.eyes_state = "OPEN"
        self._set_eyes_label("Calibrating…", THEME['text_muted'])
        print("→ Eyes recalibration started — keep eyes OPEN for 8 seconds")

    def _set_eyes_label(self, text, color):
        self.eyes_label['value'].setText(text)
        self.eyes_label['value'].setStyleSheet(
            f"font-size: 22px; font-weight: 700; color: {color};"
        )

    def detect_new_blink(self, data_full_buffer):
        n_samples = int(2.0 * FS)
        if data_full_buffer.shape[1] < n_samples:
            return False

        recent = data_full_buffer[:, -n_samples:]
        af = (recent[0] + recent[13]) / 2.0

        try:
            sos_hp = scipy_signal.butter(2, 1.0, btype='highpass', fs=FS, output='sos')
            sos_lp = scipy_signal.butter(2, 15, btype='lowpass', fs=FS, output='sos')
            af_filt = scipy_signal.sosfiltfilt(sos_hp, af)
            af_filt = scipy_signal.sosfiltfilt(sos_lp, af_filt)
        except Exception:
            return False

        median = np.median(af_filt)
        mad = np.median(np.abs(af_filt - median)) + 1e-6
        threshold = median - 4.0 * mad
        abs_threshold = max(30.0, abs(threshold - median))

        inverted = -af_filt + median
        peaks, props = scipy_signal.find_peaks(
            inverted,
            height=abs_threshold,
            distance=int(0.25 * FS),
            prominence=abs_threshold * 0.5
        )

        if len(peaks) == 0:
            return False

        latest_peak_idx = peaks[-1]
        seconds_ago = (n_samples - latest_peak_idx) / FS
        peak_timestamp = time.time() - seconds_ago

        if seconds_ago > 0.5:
            return False

        if peak_timestamp - self.last_blink_time > self.BLINK_REFRACTORY_SEC:
            self.last_blink_time = peak_timestamp
            return True
        return False

    def _update_eyes(self, data_full_buffer):
        n_samples = int(self.EYES_WINDOW_SEC * FS)
        if data_full_buffer.shape[1] < n_samples:
            return

        recent = data_full_buffer[:, -n_samples:].T
        try:
            recent_filt = apply_filter(recent)
        except Exception:
            return

        occ = recent_filt[:, [6, 7]]
        alpha_power = compute_alpha_power(occ, fs=FS)

        if self.eyes_smooth_alpha is None:
            self.eyes_smooth_alpha = alpha_power
        else:
            self.eyes_smooth_alpha = 0.7 * self.eyes_smooth_alpha + 0.3 * alpha_power

        smoothed = self.eyes_smooth_alpha
        elapsed_since_start = time.time() - self.eyes_app_start_time

        if self.eyes_baseline_alpha is None:
            remaining = max(0, int(self.EYES_CALIBRATION_SEC - elapsed_since_start))
            self._set_eyes_label(f"Calibrating ({remaining}s)", THEME['warning'])

            if elapsed_since_start > 1.0:
                self.eyes_calibration_samples.append(smoothed)

            if elapsed_since_start >= self.EYES_CALIBRATION_SEC:
                if len(self.eyes_calibration_samples) > 0:
                    self.eyes_baseline_alpha = float(np.median(self.eyes_calibration_samples))
                    print(f"✓ Eyes baseline calibrated: alpha = {self.eyes_baseline_alpha:.3f}")
                else:
                    self.eyes_baseline_alpha = max(smoothed, 0.5)
                self.eyes_state = "OPEN"
                self._set_eyes_label("OPEN", THEME['success'])
                self.eyes_state_changed_at = time.time()
            return

        ratio = smoothed / max(self.eyes_baseline_alpha, 0.1)

        wants_closed = (
            ratio >= self.EYES_THRESHOLD_RATIO
            and smoothed >= self.EYES_MIN_ALPHA
        )

        time_since_change = time.time() - self.eyes_state_changed_at
        new_state = "CLOSED" if wants_closed else "OPEN"

        if new_state != self.eyes_state and time_since_change >= 0.8:
            self.eyes_state = new_state
            self.eyes_state_changed_at = time.time()

        if self.eyes_state == "CLOSED":
            self._set_eyes_label("CLOSED", THEME['info'])
        else:
            self._set_eyes_label("OPEN", THEME['success'])

    def update_plot(self, data_centered, data_full_buffer):
        t_axis = np.arange(BUFFER_SIZE) / FS
        for ch in range(14):
            self.curves[ch].setData(t_axis, data_centered[ch] + (13-ch)*SPACING)

        if self.detect_new_blink(data_full_buffer):
            self.total_blinks += 1
            self.blink_label['value'].setText(str(self.total_blinks))

        now = time.time()
        if (now - self.last_metric_compute) < 0.1:
            return
        self.last_metric_compute = now

        n_samples = int(1.0 * FS)
        recent = data_full_buffer[:, -n_samples:].T
        try:
            recent_filt = apply_filter(recent)
        except Exception:
            recent_filt = recent - np.mean(recent, axis=0, keepdims=True)

        rms_per_ch = np.sqrt(np.mean(recent_filt ** 2, axis=0))
        normalized = np.clip(rms_per_ch / 50.0, 0.0, 1.0)
        alpha_smooth = 0.3
        self.activity_smooth = (1 - alpha_smooth) * self.activity_smooth + alpha_smooth * normalized
        activities = {CHANNEL_NAMES[i]: float(self.activity_smooth[i]) for i in range(14)}
        self.heatmap.set_activities(activities)

        self._update_eyes(data_full_buffer)

    def set_recording_title(self, recording, time_str=""):
        pass


class LiveCompareTab(QtWidgets.QWidget):
    """Live BEFORE vs AFTER + filter info card at top."""

    ROW_HEIGHT = 90

    def __init__(self, filter_meta):
        super().__init__()
        self.filter_meta = filter_meta
        self.mode_name = filter_meta['mode_key']
        self.is_normalized = 'Normalize' in self.mode_name or 'Norm' in self.mode_name

        self.is_throttled = ('ASR' in self.mode_name) or ('Filter + Notch + ASR' in self.mode_name)
        self.last_filt_compute = 0.0
        self.cached_filt = None

        total_height = self.ROW_HEIGHT * 14 + 60

        outer_layout = QtWidgets.QVBoxLayout(self)
        outer_layout.setContentsMargins(20, 16, 20, 16)
        outer_layout.setSpacing(12)

        self.info_card = FilterInfoCard(filter_meta)
        outer_layout.addWidget(self.info_card)

        title_row = QtWidgets.QHBoxLayout()
        title_row.setSpacing(16)

        self.title_before = QtWidgets.QLabel('BEFORE  ·  Raw Signal')
        self.title_before.setAlignment(QtCore.Qt.AlignCenter)
        self.title_before.setStyleSheet(f"""
            font-size: 12px; font-weight: 600; letter-spacing: 1.2px;
            padding: 12px 18px;
            background-color: {THEME['surface']};
            border: 1px solid {THEME['border']};
            border-radius: 8px;
            color: {THEME['text_muted']};
        """)
        title_row.addWidget(self.title_before)

        if self.is_throttled:
            after_text = f'AFTER  ·  {filter_meta["full_name"].upper()}  ·  4×/sec'
        else:
            after_text = f'AFTER  ·  {filter_meta["full_name"].upper()}'

        self.title_after = QtWidgets.QLabel(after_text)
        self.title_after.setAlignment(QtCore.Qt.AlignCenter)
        self.title_after.setStyleSheet(f"""
            font-size: 12px; font-weight: 600; letter-spacing: 1.2px;
            padding: 12px 18px;
            background-color: {THEME['primary_bg']};
            border: 1px solid {THEME['primary']};
            border-radius: 8px;
            color: {THEME['primary']};
        """)
        title_row.addWidget(self.title_after)

        outer_layout.addLayout(title_row)

        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)

        scroll_content = QtWidgets.QWidget()
        scroll_content.setStyleSheet(f"background-color: {THEME['bg']};")
        plots_row = QtWidgets.QHBoxLayout(scroll_content)
        plots_row.setSpacing(16)
        plots_row.setContentsMargins(0, 0, 0, 0)

        self.gl_before = pg.GraphicsLayoutWidget()
        self.gl_before.setBackground(THEME['surface'])
        self.gl_before.ci.layout.setContentsMargins(8, 8, 8, 8)
        self.gl_before.ci.layout.setSpacing(4)
        self.gl_before.setMinimumHeight(total_height)
        self.gl_before.setStyleSheet(f"border: 1px solid {THEME['border']}; border-radius: 10px;")
        plots_row.addWidget(self.gl_before)

        self.gl_after = pg.GraphicsLayoutWidget()
        self.gl_after.setBackground(THEME['surface'])
        self.gl_after.ci.layout.setContentsMargins(8, 8, 8, 8)
        self.gl_after.ci.layout.setSpacing(4)
        self.gl_after.setMinimumHeight(total_height)
        self.gl_after.setStyleSheet(f"border: 1px solid {THEME['border']}; border-radius: 10px;")
        plots_row.addWidget(self.gl_after)

        scroll_area.setWidget(scroll_content)
        outer_layout.addWidget(scroll_area, stretch=1)

        self.plots_before = []
        self.curves_before = []
        self.plots_after = []
        self.curves_after = []

        t_axis = np.arange(BUFFER_SIZE) / FS

        for ch in range(14):
            p_b = self.gl_before.addPlot(row=ch, col=0)
            p_b.setMinimumHeight(self.ROW_HEIGHT)
            self._style_mini_plot(p_b, ch, is_last=(ch == 13))
            curve_b = p_b.plot(t_axis, np.zeros(BUFFER_SIZE),
                               pen=pg.mkPen(color=COLORS[ch], width=1.7))
            self.plots_before.append(p_b)
            self.curves_before.append(curve_b)

            p_a = self.gl_after.addPlot(row=ch, col=0)
            p_a.setMinimumHeight(self.ROW_HEIGHT)
            self._style_mini_plot(p_a, ch, is_last=(ch == 13))
            curve_a = p_a.plot(t_axis, np.zeros(BUFFER_SIZE),
                               pen=pg.mkPen(color=COLORS[ch], width=1.7))
            self.plots_after.append(p_a)
            self.curves_after.append(curve_a)

        for ch in range(1, 14):
            self.plots_before[ch].setXLink(self.plots_before[0])
            self.plots_after[ch].setXLink(self.plots_after[0])
        self.plots_after[0].setXLink(self.plots_before[0])

    def _style_mini_plot(self, plot_item, ch_idx, is_last=False):
        plot_item.setXRange(0, WINDOW_SEC, padding=0)
        plot_item.showGrid(x=False, y=True, alpha=0.07)
        plot_item.setMouseEnabled(x=True, y=False)
        plot_item.hideButtons()

        plot_item.setTitle(
            f'<span style="color:{THEME["text"]}; font-size:10pt; font-weight:600;">{CHANNEL_NAMES[ch_idx]}</span>'
        )

        for ax_name in ('left', 'bottom'):
            ax = plot_item.getAxis(ax_name)
            ax.setPen(pg.mkPen(color=THEME['border']))
            ax.setTextPen(pg.mkPen(color=THEME['text_muted']))

        left_axis = plot_item.getAxis('left')
        left_axis.setStyle(showValues=False, tickLength=0)
        left_axis.setWidth(20)

        if is_last:
            plot_item.setLabel('bottom', 'Time (s)', color=THEME['text_muted'])
        else:
            plot_item.getAxis('bottom').setStyle(showValues=False, tickLength=0)
            plot_item.setLabel('bottom', '')

        plot_item.getViewBox().setDefaultPadding(0.02)

    def update_plot(self, data_raw_centered, data_full_buffer):
        t_axis = np.arange(BUFFER_SIZE) / FS

        for ch in range(14):
            ch_data = data_raw_centered[ch]
            self.curves_before[ch].setData(t_axis, ch_data)
            ymax = float(np.max(np.abs(ch_data))) + 1e-6
            self.plots_before[ch].setYRange(-ymax * 1.1, ymax * 1.1, padding=0)

        now = time.time()
        if self.is_throttled:
            if (now - self.last_filt_compute) >= 0.25 or self.cached_filt is None:
                try:
                    data_filt = apply_mode(data_full_buffer.T, self.mode_name)
                    if not self.is_normalized:
                        data_filt = data_filt - np.mean(data_filt, axis=0, keepdims=True)
                    self.cached_filt = data_filt
                    self.last_filt_compute = now
                except Exception as e:
                    print(f"[{self.mode_name}] preprocessing error: {e}")
                    return
            data_filt = self.cached_filt
        else:
            try:
                data_filt = apply_mode(data_full_buffer.T, self.mode_name)
                if not self.is_normalized:
                    data_filt = data_filt - np.mean(data_filt, axis=0, keepdims=True)
            except Exception as e:
                print(f"[{self.mode_name}] preprocessing error: {e}")
                return

        if data_filt is None:
            return

        for ch in range(14):
            ch_data = data_filt[:, ch]
            self.curves_after[ch].setData(t_axis, ch_data)
            ymax = float(np.max(np.abs(ch_data))) + 1e-6
            self.plots_after[ch].setYRange(-ymax * 1.1, ymax * 1.1, padding=0)

    def set_recording_title(self, recording, time_str=""):
        if recording:
            self.title_before.setStyleSheet(f"""
                font-size: 12px; font-weight: 600; letter-spacing: 1.2px;
                padding: 12px 18px;
                background-color: {THEME['danger_bg']};
                border: 1px solid {THEME['danger']};
                border-radius: 8px;
                color: {THEME['danger']};
            """)
            self.title_before.setText(f'BEFORE  ·  Raw Signal  ·  ● REC {time_str}')
        else:
            self.title_before.setStyleSheet(f"""
                font-size: 12px; font-weight: 600; letter-spacing: 1.2px;
                padding: 12px 18px;
                background-color: {THEME['surface']};
                border: 1px solid {THEME['border']};
                border-radius: 8px;
                color: {THEME['text_muted']};
            """)
            self.title_before.setText('BEFORE  ·  Raw Signal')


# ==================== ANALYZE WINDOW ====================

class ComparisonWindow(QtWidgets.QMainWindow):
    COLORS_MPL = ['#27272a', '#10b981', '#0ea5e9', '#d97706', '#dc2626',
                  '#059669', '#b45309', '#db2777', '#0d9488', '#65a30d',
                  '#2563eb', '#9333ea', '#ea580c', '#7c3aed']

    def __init__(self, eeg_raw, variants, fs, channel_names, filename):
        super().__init__()
        self.setWindowTitle(f"Preprocessing Comparison – {filename}")
        self.setStyleSheet(GLOBAL_QSS)
        self.resize(1600, 900)

        self.eeg_raw = eeg_raw
        self.fs = fs
        self.channel_names = channel_names

        plt.style.use('default')

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        header = QtWidgets.QLabel(
            f'<span style="color:{THEME["primary"]}; font-weight:700;">{filename}</span>'
            f'<span style="color:{THEME["text_muted"]};">  ·  BEFORE / AFTER comparison across preprocessing modes</span>'
        )
        header.setStyleSheet(f"""
            font-size: 13px; padding: 14px 18px;
            background-color: {THEME['surface']};
            border: 1px solid {THEME['border']};
            border-radius: 8px;
        """)
        layout.addWidget(header)

        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs)

        mode_to_tabname = {m['mode_key']: m['tab_name'] for m in FILTER_MODES}

        for mode_name, eeg_processed in variants.items():
            tab = self._make_compare_tab(eeg_raw, eeg_processed, mode_name)
            short_name = mode_to_tabname.get(mode_name, mode_name)
            self.tabs.addTab(tab, short_name)

    def _make_compare_tab(self, eeg_before, eeg_after, mode_name):
        widget = QtWidgets.QWidget()
        v_layout = QtWidgets.QVBoxLayout(widget)

        fig = Figure(figsize=(16, 8), facecolor=THEME['surface'])
        canvas = FigureCanvas(fig)
        toolbar = NavigationToolbar(canvas, widget)

        ax_before = fig.add_subplot(1, 2, 1)
        ax_after = fig.add_subplot(1, 2, 2, sharex=ax_before)

        t = np.arange(eeg_before.shape[0]) / self.fs

        self._plot_panel(ax_before, t, eeg_before, "BEFORE (Raw)", is_zscore=False)
        is_zscore = 'Normalize' in mode_name
        self._plot_panel(ax_after, t, eeg_after, f"AFTER – {mode_name}", is_zscore=is_zscore)

        fig.tight_layout()
        v_layout.addWidget(toolbar)
        v_layout.addWidget(canvas)
        return widget

    def _plot_panel(self, ax, t, eeg, title, is_zscore=False):
        ax.set_facecolor(THEME['surface'])
        spacing = 5
        if is_zscore:
            display_data = eeg
        else:
            std_per_ch = np.std(eeg, axis=0, keepdims=True)
            std_per_ch[std_per_ch == 0] = 1.0
            display_data = eeg / std_per_ch

        for ch in range(14):
            ax.plot(t, display_data[:, ch] + (13 - ch) * spacing,
                    color=self.COLORS_MPL[ch], linewidth=0.7)

        ax.set_yticks([i * spacing for i in range(14)])
        ax.set_yticklabels(self.channel_names[::-1], fontsize=9, color=THEME['text_muted'])
        ax.yaxis.tick_right()
        ax.set_xlabel('Time (s)', fontsize=10, color=THEME['text_muted'])
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10, color=THEME['text'])
        ax.grid(True, alpha=0.15, linewidth=0.5, color=THEME['border'])
        ax.set_ylim([-spacing, 14 * spacing])
        ax.tick_params(colors=THEME['text_muted'])
        for spine in ax.spines.values():
            spine.set_color(THEME['border'])
            spine.set_linewidth(0.6)


# ==================== RECORDING NAME DIALOG ====================

class RecordingNameDialog(QtWidgets.QDialog):
    """Tiny dialog asking the user to name the recording before starting."""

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
        title.setStyleSheet(f"""
            font-size: 17px; font-weight: 700; color: {THEME['text']};
            letter-spacing: -0.3px;
        """)
        layout.addWidget(title)

        hint = QtWidgets.QLabel(
            "Give it a short, descriptive name (e.g. <i>blink_test</i>, <i>jaw_clench</i>, <i>baseline</i>). "
            "Leave blank to use the default name."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"font-size: 12px; color: {THEME['text_muted']};")
        layout.addWidget(hint)

        self.input = QtWidgets.QLineEdit()
        self.input.setPlaceholderText("recording")
        self.input.setMinimumHeight(38)
        layout.addWidget(self.input)

        # Buttons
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
            QPushButton:hover {{
                background-color: #ef4444;
            }}
        """)
        self.btn_start.clicked.connect(self.accept)
        self.btn_start.setDefault(True)
        btn_row.addWidget(self.btn_start)

        layout.addLayout(btn_row)

        self.input.setFocus()

    def get_name(self):
        """Return the sanitized recording name (or empty string)."""
        raw = self.input.text().strip()
        if not raw:
            return ""
        clean = re.sub(r'[^a-zA-Z0-9_-]+', '_', raw)
        clean = re.sub(r'_+', '_', clean).strip('_')
        return clean


# ==================== MAIN WINDOW ====================

class EEGApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NeuroLab — EPOC+ Live EEG")
        self.resize(1700, 950)

        self.recording_start_time = None
        self.pending_recording_name = ""

        # ---- Try to load the trained model (delegated to classify_recording.py) ----
        self.cls_model, self.cls_classes, self.cls_device = load_classifier_model(MODEL_DIR)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer_layout = QtWidgets.QVBoxLayout(central)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        header = QtWidgets.QWidget()
        header.setStyleSheet(f"""
            background-color: {THEME['surface']};
            border-bottom: 1px solid {THEME['border']};
        """)
        header.setFixedHeight(64)
        header_layout = QtWidgets.QHBoxLayout(header)
        header_layout.setContentsMargins(24, 0, 24, 0)
        header_layout.setSpacing(14)

        brand_box = QtWidgets.QVBoxLayout()
        brand_box.setSpacing(0)

        brand = QtWidgets.QLabel("NeuroLab")
        brand.setStyleSheet(f"""
            font-size: 18px; font-weight: 700; letter-spacing: -0.3px;
            color: {THEME['text']};
        """)
        brand_box.addWidget(brand)

        subtitle = QtWidgets.QLabel("Live EEG Visualization, Preprocessing & Classification")
        subtitle.setStyleSheet(f"font-size: 12px; color: {THEME['text_muted']};")
        brand_box.addWidget(subtitle)

        header_layout.addLayout(brand_box)
        header_layout.addStretch()

        conn_box = QtWidgets.QHBoxLayout()
        conn_box.setSpacing(8)

        self.conn_dot = StatusDot(THEME['warning'], size=8, pulse=True)
        conn_box.addWidget(self.conn_dot)

        self.conn_label = QtWidgets.QLabel("Offline · no headset" if OFFLINE else "Not connected to CyKit")
        self.conn_label.setStyleSheet(f"font-size: 12px; color: {THEME['text_muted']};")
        conn_box.addWidget(self.conn_label)

        rate_badge = QtWidgets.QLabel(f"  {FS} Hz  ·  14 ch  ")
        rate_badge.setStyleSheet(f"""
            font-size: 11px; font-weight: 600; letter-spacing: 0.3px;
            color: {THEME['primary']};
            background-color: {THEME['primary_bg']};
            border: 1px solid {THEME['primary']};
            border-radius: 12px;
            padding: 5px 10px;
        """)
        conn_box.addWidget(rate_badge)

        # Model status badge
        if self.cls_model is not None:
            model_badge = QtWidgets.QLabel(f"  ◆  Model loaded  ")
            model_badge.setStyleSheet(f"""
                font-size: 11px; font-weight: 600; letter-spacing: 0.3px;
                color: {THEME['success']};
                background-color: {THEME['success_bg']};
                border: 1px solid {THEME['success']};
                border-radius: 12px;
                padding: 5px 10px;
            """)
            conn_box.addWidget(model_badge)
        else:
            model_badge = QtWidgets.QLabel(f"  ◇  No model  ")
            model_badge.setStyleSheet(f"""
                font-size: 11px; font-weight: 600; letter-spacing: 0.3px;
                color: {THEME['text_dim']};
                background-color: {THEME['surface_alt']};
                border: 1px solid {THEME['border']};
                border-radius: 12px;
                padding: 5px 10px;
            """)
            conn_box.addWidget(model_badge)

        header_layout.addLayout(conn_box)
        outer_layout.addWidget(header)

        self.tabs = QtWidgets.QTabWidget()
        outer_layout.addWidget(self.tabs)

        self.tab_raw = LiveRawTab()
        self.tabs.addTab(self.tab_raw, "  Live Stream  ")

        self.compare_tabs = []
        for filter_meta in FILTER_MODES:
            tab = LiveCompareTab(filter_meta)
            self.tabs.addTab(tab, f"  {filter_meta['tab_name']}  ")
            self.compare_tabs.append(tab)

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
            QPushButton:hover {{
                background-color: #ef4444;
                border-color: #ef4444;
            }}
            QPushButton:pressed {{
                background-color: #b91c1c;
            }}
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
            QPushButton:hover {{
                background-color: {THEME['danger_bg']};
            }}
        """)
        self.btn_stop.clicked.connect(self.stop_recording)
        action_layout.addWidget(self.btn_stop)

        self.btn_analyze = QtWidgets.QPushButton("◆  Analyze Recording")
        self.btn_analyze.setStyleSheet(f"""
            QPushButton {{
                background-color: {THEME['surface']};
                color: {THEME['info']};
                border: 1px solid {THEME['info']};
                border-radius: 6px;
                padding: 10px 20px;
                font-size: 13px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background-color: {THEME['info_bg']};
            }}
        """)
        self.btn_analyze.clicked.connect(self.analyze_recording)
        action_layout.addWidget(self.btn_analyze)

        self.btn_classify = QtWidgets.QPushButton("🧠  Classify Recording")
        self.btn_classify.setStyleSheet(f"""
            QPushButton {{
                background-color: {THEME['success']};
                color: white;
                border: 1px solid {THEME['success']};
                border-radius: 6px;
                padding: 10px 20px;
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
        self.btn_classify.clicked.connect(self.classify_recording)
        if self.cls_model is None:
            self.btn_classify.setEnabled(False)
            self.btn_classify.setToolTip(
                f"No trained model found in {MODEL_DIR}\n"
                "Run train_model.py to train one."
            )
        action_layout.addWidget(self.btn_classify)

        # ---- Live Classifier button ----
        self.btn_live_classifier = QtWidgets.QPushButton("🔴  Live Classifier")
        self.btn_live_classifier.setStyleSheet(f"""
            QPushButton {{
                background-color: {THEME['primary']};
                color: white;
                border: 1px solid {THEME['primary']};
                border-radius: 6px;
                padding: 10px 20px;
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
        self.btn_live_classifier.clicked.connect(self.open_live_classifier)
        if not LIVE_CLASSIFIER_AVAILABLE or self.cls_model is None:
            self.btn_live_classifier.setEnabled(False)
            if not LIVE_CLASSIFIER_AVAILABLE:
                self.btn_live_classifier.setToolTip(
                    "live_classifier.py is not available — make sure it's in the same folder"
                )
            else:
                self.btn_live_classifier.setToolTip(
                    f"No trained model found in {MODEL_DIR}"
                )
        action_layout.addWidget(self.btn_live_classifier)

        outer_layout.addWidget(action_bar)

        self.btn_stop.hide()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_plot)
        self.timer.start(33)

        self.rec_timer = QtCore.QTimer()
        self.rec_timer.timeout.connect(self.update_recording_time)

        self.frame_count = 0

    def update_plot(self):
        with buffer_lock:
            data_all = np.array([list(buf) for buf in buffers])

        data_centered = data_all - np.mean(data_all, axis=1, keepdims=True)

        current_idx = self.tabs.currentIndex()

        if current_idx == 0:
            self.tab_raw.update_plot(data_centered, data_all)
        else:
            tab = self.compare_tabs[current_idx - 1]
            tab.update_plot(data_centered, data_all)

        self.frame_count += 1
        if self.frame_count % 20 == 0:
            self.conn_dot.set_color(THEME['success'] if connection_ok[0] else THEME['warning'], pulse=False)
            self.conn_label.setText("Connected · CyKit @ 127.0.0.1:54123" if connection_ok[0]
                                    else ("Offline · no headset" if OFFLINE else "Not connected to CyKit"))

    def update_recording_time(self):
        if self.recording_start_time is None:
            return
        elapsed = time.time() - self.recording_start_time
        minutes = int(elapsed // 60)
        seconds = int(elapsed % 60)
        time_str = f"{minutes:02d}:{seconds:02d}"

        if self.pending_recording_name:
            label_text = f"RECORDING '{self.pending_recording_name}'  ·  {time_str}"
        else:
            label_text = f"RECORDING  ·  {time_str}"

        self.rec_indicator_label.setText(label_text)
        self.rec_indicator_label.setStyleSheet(f"""
            font-size: 12px; font-weight: 700; letter-spacing: 0.8px;
            color: {THEME['danger']};
        """)

        self.tab_raw.set_recording_title(True, time_str)
        for tab in self.compare_tabs:
            tab.set_recording_title(True, time_str)

    def start_recording(self):
        dialog = RecordingNameDialog(self)
        result = dialog.exec_()
        if result != QtWidgets.QDialog.Accepted:
            return

        self.pending_recording_name = dialog.get_name()

        global is_recording, recorded_data
        with recording_lock:
            if is_recording:
                return
            recorded_data = []
            is_recording = True
        self.recording_start_time = time.time()
        self.update_recording_time()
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
        self.tab_raw.set_recording_title(False)
        for tab in self.compare_tabs:
            tab.set_recording_title(False)

        self.rec_indicator_dot.set_color(THEME['text_dim'], pulse=False)

        if len(data_to_save) == 0:
            self.rec_indicator_label.setText("No data captured")
            self.rec_indicator_label.setStyleSheet(
                f"font-size: 12px; font-weight: 600; color: {THEME['warning']};"
            )
            self.btn_stop.hide()
            self.btn_start.show()
            self.pending_recording_name = ""
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if self.pending_recording_name:
            filename = os.path.join(RECORDINGS_DIR,
                                    f"{self.pending_recording_name}_{timestamp}.csv")
        else:
            filename = os.path.join(RECORDINGS_DIR, f"recording_{timestamp}.csv")

        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp'] + CHANNEL_NAMES)
            writer.writerows(data_to_save)
        last_saved_file[0] = filename
        duration = len(data_to_save) / FS
        minutes = int(duration // 60)
        seconds = int(duration % 60)
        time_str = f"{minutes:02d}:{seconds:02d}"
        print(f"✓ Saved {len(data_to_save)} samples ({duration:.1f}s) to: {filename}")

        display_name = os.path.basename(filename)
        self.rec_indicator_label.setText(f"Saved '{display_name}'  ·  {time_str}")
        self.rec_indicator_label.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {THEME['success']};"
        )

        self.pending_recording_name = ""
        self.btn_stop.hide()
        self.btn_start.show()

    def analyze_recording(self):
        recordings_dir = Path(RECORDINGS_DIR)
        csvs = sorted(recordings_dir.glob("*.csv"),
                      key=lambda p: p.stat().st_mtime, reverse=True)

        if not csvs:
            QtWidgets.QMessageBox.information(
                self, "No recordings",
                f"No CSV files found in:\n{RECORDINGS_DIR}\n\nRecord something first."
            )
            return

        default_path = str(csvs[0])
        fname, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Pick a recording to analyze",
            default_path, "CSV files (*.csv)"
        )
        if not fname:
            return

        filename = fname
        try:
            data = np.loadtxt(filename, delimiter=',', skiprows=1)
            eeg_raw = data[:, 1:15]
            eeg_raw = eeg_raw - np.mean(eeg_raw, axis=0)
            variants = {}
            variants['Filter only (0.5–40 Hz)'] = apply_filter(eeg_raw)
            variants['Notch only (50 Hz)'] = apply_notch(eeg_raw)
            variants['ASR only'] = apply_asr(eeg_raw)
            variants['Wavelet only'] = apply_wavelet(eeg_raw)
            variants['Normalize only (z-score)'] = apply_norm(eeg_raw)
            fn = apply_filter(eeg_raw)
            fn = apply_notch(fn)
            variants['Filter + Notch'] = fn
            full = apply_filter(eeg_raw)
            full = apply_notch(full)
            full = apply_asr(full)
            full = apply_wavelet(full)
            full = apply_norm(full)
            variants['Filter + Notch + ASR + Wav + Norm'] = full
            self.compare_window = ComparisonWindow(
                eeg_raw, variants, FS, CHANNEL_NAMES, os.path.basename(filename)
            )
            self.compare_window.show()
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "Error",
                f"Failed to analyze recording:\n\n{e}"
            )

    def classify_recording(self):
        """Open the 5-stage classification window (defined in classify_recording.py)."""
        if self.cls_model is None:
            QtWidgets.QMessageBox.warning(
                self, "No model loaded",
                f"No trained model files found in:\n{MODEL_DIR}\n\n"
                "Required files:\n"
                "  • model.pt\n"
                "  • classes.json\n"
                "  • norm_stats.npz\n\n"
                "Run train_model.py to train a model first."
            )
            return

        self.classify_window = ClassifyRecordingWindow(
            model=self.cls_model,
            classes=self.cls_classes,
            device=self.cls_device,
            recordings_dir=RECORDINGS_DIR,
            model_dir=MODEL_DIR,
            global_qss=GLOBAL_QSS,
            on_open_live_classifier=self.open_live_classifier,
            parent=self,
        )
        self.classify_window.show()

    def open_live_classifier(self):
        """Open the live classifier window — shares the TCP buffer with this app."""
        if not LIVE_CLASSIFIER_AVAILABLE:
            QtWidgets.QMessageBox.warning(
                self, "Live Classifier unavailable",
                "Could not import live_classifier.py — make sure it's in the "
                "same folder as live_eeg_qt.py."
            )
            return
        if self.cls_model is None:
            QtWidgets.QMessageBox.warning(
                self, "No model loaded",
                f"No trained model found in:\n{MODEL_DIR}"
            )
            return

        self.live_classifier_window = open_live_classifier(
            external_buffers=buffers,
            external_buffer_lock=buffer_lock,
            external_connection_ok=connection_ok,
            parent=self,
        )


# ==================== STARTUP ====================
print("=" * 60)
print("NeuroLab — EPOC+ Live EEG")
print("=" * 60)
print("Offline mode" if OFFLINE else "Make sure CyKit is running manually in another window!")
print(f"Recordings folder: {RECORDINGS_DIR}")
print(f"Trained model folder: {MODEL_DIR}")
print("=" * 60)

pg.setConfigOption('background', THEME['surface'])
pg.setConfigOption('foreground', THEME['text_muted'])
pg.setConfigOption('antialias', False)

if not OFFLINE:
    reader_thread = threading.Thread(target=tcp_reader, daemon=True)
    reader_thread.start()
else:
    print("Offline mode: CyKit connection disabled.")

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

window = EEGApp()
window.show()
app.exec_()