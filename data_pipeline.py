"""
DATA PIPELINE for EPOC+ artifact classification.

Loads all collection CSVs, applies the filter_notch_asr_wav_norm pipeline
(adapted from preprocess_data.py), creates 6s sliding-stacked windows
(2s base + 6s stack, stride 2s), and saves to a single .npz file.

Output: dataset.npz with:
    X: (n_windows, 14, 1536)  float32   <- 6s @ 256Hz = 1536 samples
    y: (n_windows,)           int64     <- class index 0..5
    classes: list of class name strings (index -> name)
    norm_mean: (14,) float32   <- per-channel mean used for z-score
    norm_std:  (14,) float32   <- per-channel std  used for z-score

Run this once after data collection. Re-run if you add more CSVs.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
import pywt

# ====================== CONFIG ======================
# Folder with the recorded CSVs from the data collector
DATASET_DIR = Path(__file__).resolve().parent / 'recordings' / 'dataset'

# Where to save the preprocessed data
OUTPUT_PATH = Path(__file__).resolve().parent / 'trained_model' / 'dataset.npz'

# Class order MUST match the data collector
CLASSES = [
    'baseline',
    'blink',
    'head_movement',
    'jaw_clench',
    'eyebrow_movement',
    'eye_movement',
]

CHANNEL_NAMES = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2',
                 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']

FS = 256              # sampling rate
LOWCUT = 0.5          # band-pass low
HIGHCUT = 40.0        # band-pass high
NOTCH_FREQ = 50.0     # power-line frequency (Europe)

WIN_SEC = 2.0         # base window length (seconds)
STACK_SEC = 6.0       # full stacked window length (seconds)
WIN_LEN = int(WIN_SEC * FS)      # 512 samples
STACK_LEN = int(STACK_SEC * FS)  # 1536 samples
STRIDE = WIN_LEN                  # 2s stride between consecutive 6s windows

# ASR config
ASR_Z_THRESH = 5.0
ASR_WIN_SEC = 1.0

# Wavelet config
WAVELET_NAME = "db4"
WAVELET_LEVEL = 3
# ====================================================


# =============== PREPROCESSING FUNCTIONS ===============
# Direct ports of the filter_notch_asr_wav_norm pipeline from preprocess_data.py,
# adapted to operate on plain NumPy arrays of shape (n_channels, n_times).

def apply_bandpass(data: np.ndarray, fs: float = FS,
                   low: float = LOWCUT, high: float = HIGHCUT) -> np.ndarray:
    """Band-pass filter 0.5–40 Hz (zero-phase Butterworth)."""
    sos_hp = scipy_signal.butter(4, low, btype='highpass', fs=fs, output='sos')
    sos_lp = scipy_signal.butter(4, high, btype='lowpass', fs=fs, output='sos')
    out = scipy_signal.sosfiltfilt(sos_hp, data, axis=1)
    out = scipy_signal.sosfiltfilt(sos_lp, out, axis=1)
    return out


def apply_notch(data: np.ndarray, fs: float = FS,
                freq: float = NOTCH_FREQ) -> np.ndarray:
    """Notch at 50 Hz."""
    b, a = scipy_signal.iirnotch(freq, Q=30, fs=fs)
    return scipy_signal.filtfilt(b, a, data, axis=1)


def apply_average_reference(data: np.ndarray) -> np.ndarray:
    """Subtract the across-channel mean (CAR)."""
    return data - data.mean(axis=0, keepdims=True)


def apply_asr(data: np.ndarray, fs: float = FS,
              z_thresh: float = ASR_Z_THRESH,
              win_sec: float = ASR_WIN_SEC) -> np.ndarray:
    """
    Simple Autoreject/ASR-like artifact attenuation.
    Detects high-RMS windows per channel and scales them down toward median RMS.
    Direct port of autoreject_asr_raw() from preprocess_data.py.
    """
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
            np.sqrt(np.mean(x[w * win_len:(w + 1) * win_len] ** 2))
            for w in range(n_win)
        ])
        median_rms = np.median(rms_vals)
        mad_rms = np.median(np.abs(rms_vals - median_rms)) + 1e-8
        z_scores = (rms_vals - median_rms) / mad_rms

        for w in range(n_win):
            if z_scores[w] > z_thresh:
                start, end = w * win_len, (w + 1) * win_len
                factor = median_rms / (rms_vals[w] + 1e-8)
                cleaned[ch, start:end] = x[start:end] * factor
    return cleaned


def apply_wavelet(data: np.ndarray, wavelet: str = WAVELET_NAME,
                  level: int = WAVELET_LEVEL) -> np.ndarray:
    """Channel-wise soft-threshold wavelet denoising (db4, level 3)."""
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


def apply_zscore(data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-channel z-score normalization. Returns (data, mean, std)."""
    mean = data.mean(axis=1, keepdims=True)
    std = data.std(axis=1, keepdims=True)
    std[std == 0] = 1.0
    return (data - mean) / std, mean.squeeze(), std.squeeze()


def filter_notch_asr_wav_norm(data: np.ndarray, fs: float = FS):
    """
    Full pipeline: filter -> notch -> average ref -> ASR -> wavelet -> norm.
    Input/output: (n_channels, n_times).
    Returns (cleaned_data, mean_per_channel, std_per_channel).
    """
    x = apply_bandpass(data, fs)
    x = apply_notch(x, fs)
    x = apply_average_reference(x)
    x = apply_asr(x, fs)
    x = apply_wavelet(x)
    x, mean, std = apply_zscore(x)
    return x, mean, std


# =============== WINDOWING ===============

def make_stacked_windows(data: np.ndarray, label: int,
                         stack_len: int = STACK_LEN,
                         stride: int = STRIDE):
    """
    Slide a 6s window over the data with stride 2s.

    Input:
      data:  (n_channels, n_times) — already preprocessed, single class
      label: int class index for ALL windows from this segment
      stack_len: full stacked window length in samples (6s = 1536)
      stride: hop between consecutive stacked windows in samples (2s = 512)

    Output:
      X_win: (n_windows, n_channels, stack_len)
      y_win: (n_windows,) all set to `label`
    """
    n_channels, n_times = data.shape
    if n_times < stack_len:
        return np.empty((0, n_channels, stack_len), dtype=np.float32), \
               np.empty((0,), dtype=np.int64)

    n_windows = (n_times - stack_len) // stride + 1
    X_win = np.zeros((n_windows, n_channels, stack_len), dtype=np.float32)
    for i in range(n_windows):
        s = i * stride
        X_win[i] = data[:, s:s + stack_len]
    y_win = np.full(n_windows, label, dtype=np.int64)
    return X_win, y_win


# =============== MAIN ===============

def load_csv(path: Path) -> tuple[np.ndarray, str]:
    """Load one collection CSV. Returns (eeg_data (14, n_times), class_name)."""
    df = pd.read_csv(path)
    classes_in_file = df['class'].unique()
    if len(classes_in_file) != 1:
        # If a file accidentally contains multiple classes, we'd need
        # to handle it segment-by-segment. For now, warn and use the
        # majority class.
        majority = df['class'].value_counts().idxmax()
        print(f"  WARNING: {path.name} has {len(classes_in_file)} classes "
              f"{list(classes_in_file)} — using majority '{majority}'.")
        df = df[df['class'] == majority]
        cls = majority
    else:
        cls = classes_in_file[0]

    eeg = df[CHANNEL_NAMES].values.T.astype(np.float64)  # (14, n_times)
    return eeg, cls


def parse_subject_id(filename: str) -> str:
    """
    Extract subject ID from a CSV filename.

    The data collector saves files as: <subject_id>_<timestamp>.csv
        e.g. 'sub01_20260425_222549.csv' -> 'sub01'
        e.g. 'rawan_session2_20260426_103015.csv' -> 'rawan_session2'

    We treat everything before the first 8-digit date block (YYYYMMDD) as the
    subject ID. If no date block is found, we use the filename stem.
    """
    import re
    stem = Path(filename).stem
    m = re.search(r"_(\d{8}_\d{6})$", stem)
    if m:
        return stem[:m.start()]
    # fallback: strip a trailing _<digits> if present
    m2 = re.match(r"^(.*?)_\d+$", stem)
    return m2.group(1) if m2 else stem


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(DATASET_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSVs found in {DATASET_DIR}. "
            f"Run the data collector first."
        )
    print(f"Found {len(csv_files)} CSV files in {DATASET_DIR}")

    # ---- 1) Group raw data per (subject, class) so we can later split by subject ----
    # Key: (subject_id, class_name) -> list of np arrays (each (14, n_times))
    per_sc_raw = {}

    for f in csv_files:
        eeg, cls = load_csv(f)
        if cls not in CLASSES:
            print(f"  Skipping {f.name}: unknown class '{cls}'")
            continue
        sub = parse_subject_id(f.name)
        key = (sub, cls)
        per_sc_raw.setdefault(key, []).append(eeg)
        print(f"  {f.name}: subject={sub}, class={cls}, "
              f"samples={eeg.shape[1]} ({eeg.shape[1]/FS:.1f}s)")

    subjects = sorted({s for (s, _) in per_sc_raw.keys()})
    print(f"\nDetected {len(subjects)} subject(s): {subjects}")

    # ---- 2) Preprocess each (subject, class) block separately ----
    print("\nApplying preprocessing pipeline (filter → notch → CAR → ASR → wav)...")
    print("  Per-block, then global z-score across all data.")
    per_sc_clean = {}
    for key, eeg_list in per_sc_raw.items():
        block = np.concatenate(eeg_list, axis=1)
        x = apply_bandpass(block)
        x = apply_notch(x)
        x = apply_average_reference(x)
        x = apply_asr(x)
        x = apply_wavelet(x)
        per_sc_clean[key] = x
        sub, cls = key
        print(f"  ✓ {sub}/{cls}: cleaned shape {x.shape}")

    # ---- 3) Compute per-subject stats just for reporting (not used in training) ----
    # KEY DESIGN DECISION: training will use PER-WINDOW adaptive z-score,
    # computed from each individual 6s window's own statistics. This matches
    # exactly what the live classifier does, so there's no train/live mismatch.
    # We still report per-subject stats here for diagnostic purposes.
    print("\nDiagnostic: per-subject z-score stats (NOT used in training):")
    for sub in subjects:
        sub_data = np.concatenate(
            [per_sc_clean[(s, c)] for (s, c) in per_sc_clean if s == sub], axis=1
        )
        m = sub_data.mean(axis=1)
        sd = sub_data.std(axis=1)
        print(f"  {sub}: mean range [{m.min():.2f}, {m.max():.2f}], "
              f"std range [{sd.min():.2f}, {sd.max():.2f}]")

    # Save a "fallback" global mean/std (live classifier may use it as a safety net,
    # though by default it computes adaptive z-score from each window).
    all_clean = np.concatenate(list(per_sc_clean.values()), axis=1)
    norm_mean = all_clean.mean(axis=1)
    norm_std = all_clean.std(axis=1)
    norm_std[norm_std == 0] = 1.0

    # ---- 4) Window each (subject, class) block with PER-WINDOW adaptive z-score ----
    print("\nCreating stacked windows (6s @ 256Hz = 1536 samples, stride 2s = 512 samples)...")
    print("  Using per-window adaptive z-score (each window normalized by its own stats).")
    X_all, y_all, s_all = [], [], []

    subject_to_idx = {s: i for i, s in enumerate(subjects)}

    for (sub, cls), block in per_sc_clean.items():
        label_idx = CLASSES.index(cls)
        # Make windows from raw cleaned (un-normalized) block
        Xw, yw = make_stacked_windows(block, label_idx)
        if Xw.shape[0] == 0:
            print(f"  WARNING: {sub}/{cls} too short, no windows produced")
            continue
        # Apply per-window z-score: each window normalized by its own stats
        for i in range(Xw.shape[0]):
            wm = Xw[i].mean(axis=1, keepdims=True)
            wsd = Xw[i].std(axis=1, keepdims=True)
            wsd[wsd == 0] = 1.0
            Xw[i] = (Xw[i] - wm) / wsd
        sw = np.full(Xw.shape[0], subject_to_idx[sub], dtype=np.int64)
        X_all.append(Xw)
        y_all.append(yw)
        s_all.append(sw)

    X = np.concatenate(X_all, axis=0).astype(np.float32)
    y = np.concatenate(y_all, axis=0).astype(np.int64)
    s = np.concatenate(s_all, axis=0).astype(np.int64)

    print(f"\nFinal dataset:")
    print(f"  X.shape = {X.shape}    (n_windows, n_channels, samples)")
    print(f"  y.shape = {y.shape}")
    print(f"  s.shape = {s.shape}    (subject index per window)")
    print(f"  Class distribution:")
    for i, c in enumerate(CLASSES):
        n = int((y == i).sum())
        if n > 0:
            print(f"    {i}: {c:<20} {n:5d} windows ({100*n/len(y):.1f}%)")
    print(f"  Subject distribution:")
    for sub_name, sub_idx in subject_to_idx.items():
        n = int((s == sub_idx).sum())
        print(f"    {sub_idx}: {sub_name:<20} {n:5d} windows")

    # ---- 5) Save ----
    np.savez_compressed(
        OUTPUT_PATH,
        X=X, y=y, s=s,
        classes=np.array(CLASSES),
        subjects=np.array(subjects),
        norm_mean=norm_mean.astype(np.float32),
        norm_std=norm_std.astype(np.float32),
    )
    print(f"\n✓ Saved dataset to: {OUTPUT_PATH}")
    print(f"  File size: {OUTPUT_PATH.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()