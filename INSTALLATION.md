# Installation and operation

## 1. Application environment (Windows)

Open this repository in VS Code. Suggested Python: 3.11 (not a locked reconstruction of the original environment). Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

CPU inference is supported by the model loader. GPU use is optional; choose the PyTorch build appropriate to your system if needed. The CyKit interpreter is separate.

## 2. Without headset

```powershell
.\.venv\Scripts\python.exe live_eeg_qt.py --offline
```

The interface opens with an empty live buffer; there is no simulated live stream. For a saved recording, put your own authorized compatible CSV in `recordings/` and choose **Analyze Recording** or **Classify Recording**. The included model loads from `trained_model/`.

### Offline demo

Generate a synthetic numerical test recording (not physiological EEG):

```powershell
.\.venv\Scripts\python.exe tools\make_demo_recording.py
.\.venv\Scripts\python.exe live_eeg_qt.py --offline
```

Select `recordings/synthetic_demo.csv`. The generator provides a deterministic file for testing the GUI and pipeline; predicted labels and confidence on synthetic data have no scientific meaning. Do not use this file to train or evaluate the model.

## 3. With Emotiv EPOC+ and CyKit

Hardware: EPOC+ headset, USB dongle, prepared electrodes and a working CyKit installation. Configure the device for 256 Hz. CyKit is an external dependency; it is not included in the repository. The following is the original configuration supplied by the author, for **Windows Command Prompt (cmd.exe)**, not PowerShell:

```cmd
cd C:\Users\Work\emotiv\CyKit\Py3
set PYTHONIOENCODING=utf-8
"C:\Program Files\Python39\python.exe" CyKIT.py 127.0.0.1 54123 6 outputdata+openvibe+generic+nocounter+noheader+nobattery
```

Change the installation paths if yours differ. Keep the CyKit terminal open. In a separate VS Code PowerShell terminal at the repository root, launch the app:

```powershell
.\.venv\Scripts\python.exe live_eeg_qt.py
```

The client expects the local TCP endpoint above and 14 big-endian 32-bit floats per sample, without extra header/counter/battery fields. The device, CyKit version and configuration must actually supply that format. Verify the physical channel order and sampling rate before using recorded output. A socket connection alone is not verification of a valid EEG stream.

Optional connectivity diagnostic (run only when the GUI is closed if your server supports one client):

```powershell
.\.venv\Scripts\python.exe test_cykit.py
```

If no connection is available, restart the app after starting CyKit, or use `--offline`. The app attempts initial connection up to 15 times; automatic reconnection after stream loss is not implemented.

## 4. Recording format

The main GUI saves timestamped CSV files with `timestamp` followed by these 14 channels in order:

```text
AF3,F7,F3,FC5,T7,P7,O1,O2,P8,T8,FC6,F4,F8,AF4
```

For offline analysis use numeric values, header names above, 256 Hz and at least six seconds of data for classification. For the comparison window, the timestamp must be the first column and the channels must be in the expected order. Use only recordings you are authorized to process.

## 5. Retraining (optional)

Place authorized labelled collection CSVs under `recordings/dataset/`. The training loader additionally requires a `class` column with one of the six labels and filenames in the form `<subject_id>_<YYYYMMDD>_<HHMMSS>.csv`. A file with mixed labels is reduced to its majority class in the original implementation. Use consistent IDs for the same wearer across sessions to avoid cross-person split errors.

```powershell
.\.venv\Scripts\python.exe data_pipeline.py
.\.venv\Scripts\python.exe train_model.py
```

This creates `trained_model/dataset.npz` and overwrites the existing model artifacts. Back up the supplied checkpoint and metrics first. The original data and data-collection GUI are not included; full historical retraining is not reproducible from this archive alone.
