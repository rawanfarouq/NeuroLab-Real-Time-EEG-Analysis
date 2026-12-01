# Model development and interpretation

The EPOC+ prototype uses a compact CNN–Transformer, trained on six cued baseline/artifact classes. It is a different checkpoint and classification task from the CHB-MIT seizure-detection experiments. See revised thesis Sections 4.8.5–4.8.7 (printed pages 85–88).

## Pipeline

Training groups labelled CSVs by filename-derived ID and class, concatenates the corresponding samples, applies bandpass, notch, common average reference, ASR-like attenuation and wavelet denoising, then extracts 6 s windows with 2 s stride and per-channel window normalization. Live inference cleans a recent six-second segment instead of the full recorded block, so boundary effects can differ even when the same operations are used.

The compact model has convolution channels 24/48/64, a one-layer Transformer encoder (four heads, model dimension 64), temporal mean pooling and a 64→32→6 classifier. The training script uses 40 epochs, batch size 32, AdamW, learning rate 0.0005, weight decay 0.0005, MixUp, time masking, channel dropout and Gaussian noise. The final checkpoint is trained on all available IDs after development evaluation.

## Historical saved development metrics

The provided `metrics.json` reports LOSO by filename-derived ID. These values are retained as historical code artifacts, **not independent-wearer validation**. The revised thesis describes a single-subject prototype; the correspondence between the four ID strings and actual independent people is unverified. In particular, `sub01` and `sub01s1` may represent sessions of the same wearer. Do not infer independent-subject generalization.

| Held-out ID | Accuracy | Macro F1 | Windows |
|---|---:|---:|---:|
| sub01 | 0.966 | 0.964 | 290 |
| sub01s1 | 1.000 | 1.000 | 182 |
| sub02 | 0.983 | 0.982 | 287 |
| sub03 | 0.405 | 0.311 | 378 |
| Mean across IDs | 0.838 | 0.815 | — |

The variability across IDs is substantial. No independent wearer or clinical event-level validation was established in the revised thesis. Instructed labels were not independently clinically annotated. The saved evaluation was not rerun for this repository.

![Historical aggregate confusion matrix](../trained_model/confusion_matrix.png)

![Final training curves](../trained_model/training_curves.png)

The training curves describe the final all-ID training run, not independent test performance. The checkpoint and normalization statistics are supplied for prototype inference; release them only if permitted by the data and institutional terms.

## Packaging changes and known limitations

- Original six Python modules retained with project-relative data paths, optional no-hardware launch, corrected socket retry/disconnect handling and connection indicator, and restricted tensor-only checkpoint loading. Model architectures and research training logic were not changed.
- The comparison GUI full-pipeline display and model-specific preprocessing have distinct implementations (the model pipeline includes common average reference); their outputs should not be assumed numerically identical.
- Raw CSVs and the generated training archive are omitted. The collection app's source and CyKit source are not in the supplied ZIP.
- No independent clinical or headset test has been performed in preparing this package. Suggested dependencies are not a fully verified Windows lockfile. Activity overlays and class confidence are interface outputs, not clinical measurements.
- The original demonstration and thesis Drive links are author-provided; their sharing permissions have not been verified.
