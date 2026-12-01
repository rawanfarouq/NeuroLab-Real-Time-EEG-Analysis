"""Generate a deterministic synthetic test CSV; not physiological EEG."""
from pathlib import Path
import numpy as np
import pandas as pd

CHANNELS = "AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4".split()

def main():
    fs = 256
    t = np.arange(22 * fs) / fs
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"timestamp": t})
    for i, ch in enumerate(CHANNELS):
        df[ch] = 4000 + 12 * np.sin(2*np.pi*(8+i%5)*t+i) + rng.normal(0, 2, len(t))
    target = Path(__file__).resolve().parents[1] / "recordings" / "synthetic_demo.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    print(f"Synthetic test recording saved: {target}")

if __name__ == "__main__":
    main()
