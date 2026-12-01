# Application walkthrough

Screenshots below are from the examiner-revised thesis, Section 4.8 (printed pages 73–86). They show historical working sessions, not a fresh hardware test of this repository.

## Live stream

![Live stream](../assets/screenshots/live-stream.png)

Fig. 4.18 — fourteen channels, eye-state estimate, blink counter and electrode activity overlay.

## Bandpass + notch

![Bandpass + notch](../assets/screenshots/bandpass-notch.png)

Fig. 4.19 — before/after traces and processing parameters.

## Full pipeline

![Full pipeline](../assets/screenshots/full-pipeline.png)

Fig. 4.20 — combined preprocessing comparison.

## Recording dialog

![Recording dialog](../assets/screenshots/recording-dialog.png)

Fig. 4.21 — name a recording before starting.

## Recording in progress

![Recording in progress](../assets/screenshots/recording-active.png)

Fig. 4.22 — live signal and elapsed recording time.

## Live classifier

![Live classifier](../assets/screenshots/live-classifier.png)

Fig. 4.23 — class probabilities, prediction banner and recent history.

## Stage 1: Load recording

![Stage 1: Load recording](../assets/screenshots/stage-1-loading.png)

Fig. 4.25 — raw signal metadata and traces.

## Stage 2: Preprocess

![Stage 2: Preprocess](../assets/screenshots/stage-2-preprocessing.png)

Fig. 4.26 — comparison of original and processed signals.

## Stage 3: Windowing

![Stage 3: Windowing](../assets/screenshots/stage-3-windowing.png)

Fig. 4.27 — overlapping six-second windows.

## Stage 4: Normalize

![Stage 4: Normalize](../assets/screenshots/stage-4-normalization.png)

Fig. 4.28 — per-window Z-score.

## Stage 5: Classification

![Stage 5: Classification](../assets/screenshots/stage-5-summary.png)

Fig. 4.29 — summary of per-window predictions.

## Class drilldown: baseline / blink

![Class drilldown: baseline / blink](../assets/screenshots/class-drilldown-baseline.png)

Fig. 4.30 — selected waveform channels and window confidence.

## Class drilldown: jaw clench / eye movement

![Class drilldown: jaw clench / eye movement](../assets/screenshots/class-drilldown-jaw.png)

Fig. 4.31 — predefined channels for class inspection, not validated feature attribution.

## Prediction timeline

![Prediction timeline](../assets/screenshots/prediction-timeline.png)

Fig. 4.32 — predictions over time.

## Companion data collection tool

![Companion data collection tool](../assets/screenshots/data-collection.png)

Fig. 4.33 — cued trials, wearer ID, class selection and saved labelled blocks. This separate GUI is shown for research context; its source is not supplied in this repository.
