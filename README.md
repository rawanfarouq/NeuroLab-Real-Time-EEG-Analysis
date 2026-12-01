# NeuroLab — Real-Time EEG Analysis Framework

**An interactive Python desktop application for real-time EEG acquisition, signal processing, visualization, recording and AI-based classification using the Emotiv EPOC+ headset.**

![Python](https://img.shields.io/badge/Python-3.11-blue) ![PyQt5](https://img.shields.io/badge/GUI-PyQt5%20%2B%20PyQtGraph-green) ![PyTorch](https://img.shields.io/badge/PyTorch-CNN%20Transformer-EE4C2C) ![EEG](https://img.shields.io/badge/EEG-14%20channels%20%7C%20256%20Hz-5271A3)

Developed by **Rawan Farouk** as the real-time proof-of-concept extension of her Master's research at the German International University in Berlin.

**[Watch the live headset demonstration (Google Drive)](https://drive.google.com/file/d/1sgOcWXUPLLUaaNALkbcQf7pjvQ3iLtXr/view?usp=sharing)** · [Read the full Master's thesis](https://drive.google.com/file/d/1z7PXx4vxOxxD242a45IicDrXkjJJFR9u/view?usp=sharing) · [Offline seizure-detection research framework](https://github.com/rawanfarouq/Automated-EEG-Seizure-Detection-Framework)

## Overview

NeuroLab brings the stages of an EEG analysis framework into one interactive desktop interface. The application receives 14-channel signals from an Emotiv EPOC+ headset via the CyKit TCP bridge, displays the stream, exposes the effect of each preprocessing operation, saves recordings and runs a CNN–Transformer for live or recorded classification. The network is retrained for the EPOC+ montage and six cued baseline/artifact classes; it is **not a real-time clinical seizure detector**.

![NeuroLab live EEG interface](assets/screenshots/live-stream.png)

*Live stream, electrode activity display, eye-state estimate and blink counter (thesis Fig. 4.18).*

## System architecture

```mermaid
flowchart LR
    A[Emotiv EPOC+] --> B[USB dongle / CyKit]
    B --> C[TCP 127.0.0.1:54123]
    C --> D[NeuroLab shared EEG buffer]
    D --> E[Live visualization]
    D --> F[Preprocessing comparison]
    D --> G[CSV recording]
    D --> H[Live classifier]
    G --> I[Offline analysis and classification]
    H --> J[CNN-Transformer]
    I --> J
```

The configured stream uses 14 channels at 256 Hz. The client decodes big-endian float32 samples and remaps them into the EPOC+ channel order. The application uses PyQt5, PyQtGraph, NumPy, SciPy, PyWavelets, Matplotlib and PyTorch.

## Main application features

| Feature | Implementation |
|---|---|
| Live Stream | Raw waveform display, electrode activity map, heuristic eye-state and blink indicators |
| Preprocessing | Seven comparison tabs: bandpass, notch, ASR-like attenuation, wavelet, Z-score, bandpass + notch, full pipeline |
| Recording | Named, timestamped CSV capture |
| Analyze Recording | Reopen saved CSVs and inspect processing comparisons |
| Live Classifier | Six-class predictions, confidence bars and a 60-second prediction history |
| Classify Recording | Five-stage walkthrough with signal plots, prediction summaries and class drilldowns |

### Signal preprocessing and visualization

![Bandpass and notch comparison](assets/screenshots/bandpass-notch.png)

![Full pipeline](assets/screenshots/full-pipeline.png)

The EPOC+ classifier uses a 0.5–40 Hz Butterworth bandpass, 50 Hz notch, average reference, ASR-like amplitude attenuation, db4 wavelet denoising and per-window Z-score standardization. The desktop comparison tabs expose the effects of selected operations. The ASR-like operation is a heuristic, not standard covariance-based ASR.

### Real-time AI classification

![Live classifier](assets/screenshots/live-classifier.png)

A compact CNN–Transformer accepts a 14 × 1,536 sample input (six seconds at 256 Hz), with convolutional blocks of 24, 48 and 64 channels, one four-head Transformer encoder, temporal pooling and a six-output classifier. The live interface updates the prediction approximately once per second. The recorded classifier advances in two-second strides.

| Class | Cued activity |
|---|---|
| `baseline` | Resting, eyes open |
| `blink` | Eye blinks |
| `head_movement` | Head movement |
| `jaw_clench` | Jaw clenching |
| `eyebrow_movement` | Eyebrow movement |
| `eye_movement` | Eye movement |

### Offline five-stage classification

1. **Loading:** raw recording and metadata.
2. **Preprocessing:** before/after EEG traces.
3. **Windowing:** six-second windows with two-second stride and four-second overlap.
4. **Normalization:** per-window, per-channel Z-score.
5. **Classification:** class distribution, confidence, per-window channel drilldowns and a prediction timeline.

![Classification summary](assets/screenshots/stage-5-summary.png)

![Prediction timeline](assets/screenshots/prediction-timeline.png)

See the [complete application walkthrough](docs/application.md) for recording, every analysis stage and the companion data-collection interface.

## Getting started

Use Windows and Python 3.11 as the suggested application environment. The separate CyKit server was run using Python 3.9.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Without a headset:**

```powershell
.\.venv\Scripts\python.exe live_eeg_qt.py --offline
```

This opens the GUI without attempting to connect to CyKit. Live signals require a connected headset; offline analysis requires a compatible CSV. An optional [synthetic CSV generator](INSTALLATION.md#offline-demo) lets you explore the recording-analysis interface without sharing real EEG data.

**With the headset:** start the configured CyKit server in Command Prompt, then run `python live_eeg_qt.py` in the application environment. The original CyKit command and setup steps are in [INSTALLATION.md](INSTALLATION.md).

## Repository structure

```text
NeuroLab-Real-Time-EEG-Analysis/
├── live_eeg_qt.py          # Main desktop application
├── live_classifier.py      # Live inference interface
├── classify_recording.py   # Five-stage offline analysis
├── data_pipeline.py        # Labelled CSV to windowed training data
├── train_model.py          # CNN–Transformer training and evaluation
├── test_cykit.py           # TCP connection diagnostic
├── tools/                 # Synthetic demonstration CSV generator
├── trained_model/         # Prototype checkpoint and evaluation artifacts
├── assets/screenshots/    # Thesis application screenshots
├── docs/                  # Application, model and reproducibility notes
├── INSTALLATION.md
├── requirements.txt
└── README.md
```

## Research and model status

This is a research and software-integration prototype. The supplied checkpoint performs six-class artifact/baseline classification, not seizure detection. The revised thesis describes a single-subject proof of concept with cued labels and no independent EPOC+ clinical validation. The supplied development metrics use four filename-derived IDs; these are not established to be four independent wearers. See [model development and limitations](docs/model.md) for the original saved metrics, variation and interpretation.

Raw participant recordings and the generated training dataset are deliberately excluded. The companion collection GUI is documented but its source was not present in the supplied project. CyKit must be obtained separately. The supplied checkpoint and figures should be published only if their release is permitted.

For full research methodology and results, consult the [Master's thesis](https://drive.google.com/file/d/1z7PXx4vxOxxD242a45IicDrXkjJJFR9u/view?usp=sharing).
