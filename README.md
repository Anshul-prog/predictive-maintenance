# Predictive Maintenance — NASA C-MAPSS Turbofan Engines

End-to-end Remaining Useful Life (RUL) prediction and anomaly detection for turbofan engines.
Six regression models (Linear Regression, Random Forest, XGBoost, LSTM, GRU, Transformer) are trained on sliding
windows of sensor data, compared with RMSE / MAE / the NASA asymmetric score, and the best one answers questions like

```
Engine #24 has estimated 18 cycles remaining before maintenance.
```

An LSTM autoencoder trained on healthy data only flags the sensor behaviour that drifts away from normal, and a
self-contained HTML report (`results/report.html`) collects every plot and table.

## Dataset

[NASA C-MAPSS](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) has four subsets (FD001–FD004). Each has
`train_FD00X.txt` (engines run to failure), `test_FD00X.txt` (engines cut off before failure) and `RUL_FD00X.txt`
(true remaining life of every test engine). Rows are `engine_id, cycle, 3 operating settings, 21 sensors`.

### Real data (recommended)

1. Download from <https://www.kaggle.com/datasets/behrad3d/nasa-cmaps> and unzip.
2. Copy `train_FD00X.txt`, `test_FD00X.txt`, `RUL_FD00X.txt` into `data/raw/` (sub-folders are found too).
3. Run the pipeline — it prints `Using REAL C-MAPSS data`.

`python main.py --download` additionally tries the Kaggle CLI (if configured) and then the NASA repository.

### Synthetic fallback

If no real files are found the pipeline **generates a synthetic C-MAPSS-like dataset** in `data/raw/synthetic/`
(same file format, 21 sensors of which 14 drift, accelerating degradation, 100–350 cycles per engine, 100 train
engines for FD001) so every script always runs. The report and `predict.py` clearly say when synthetic data was used.
**Metrics on synthetic data demonstrate the pipeline; they are not comparable to published C-MAPSS results.**

## Install

Python 3.10–3.12 is recommended. Using a virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

If your Windows machine blocks the newest native wheels ("DLL load failed … Application Control policy has blocked
this file"), install with the pinned, older-but-compatible versions in `constraints.txt`:

```bash
pip install -r requirements.txt -c constraints.txt
```

The pins do not always help: Smart App Control can block TensorFlow's native files outright, in which case the
neural networks and the anomaly detector cannot run on that machine.

TensorFlow uses a GPU automatically when one is visible. Native Windows builds of TensorFlow ≥ 2.11 are CPU-only
(use WSL2 for GPU); the CPU is sufficient for FD001.

## Run the pipeline

```bash
python main.py --subset FD001
```

Useful flags: `--epochs 5` (quick smoke test), `--download`, `--force-synthetic`. The seven stages are: load &
preprocess → sliding windows → baselines → LSTM / GRU / Transformer → evaluation → anomaly detection → plots + report.
Everything is logged to the console and to `results/pipeline.log`.

Outputs:

| Path | Content |
|---|---|
| `results/models/` | `scaler.pkl`, `*.pkl` (sklearn/XGBoost), `*.keras` (LSTM, GRU, Transformer, autoencoder), `run_meta.json` |
| `results/plots/` | the 10 PNG figures |
| `results/report.html` | self-contained report (images embedded) |
| `results/model_comparison.csv` | RMSE / MAE / NASA score per model |
| `data/processed/` | normalized, windowed numpy arrays (`FD001_windows.npz`) |

## Predict for one engine

```bash
python predict.py --engine_id 24 --subset FD001
```

Real output on FD001 with `--model "Random Forest"` (needs no TensorFlow):

```
Engine #24 has estimated 21 cycles remaining before maintenance.

  Model used    : Random Forest
  Cycles seen   : 186 (prediction uses the last 30)
  Status        : WARNING — plan maintenance soon
  True RUL      : 20 cycles (from RUL_FD001.txt; error +0.8)
```

Without `--model`, the best model from the last training run is used. The script loads the saved model and the
scaler fitted on the training data, takes the engine's last 30 test cycles and predicts; when TensorFlow is
available it also reports the autoencoder's anomaly verdict. Values of 125 or more are reported as `125+` because
the training target is capped at 125. The example above is a good case, not typical accuracy: individual
predictions can be off by tens of cycles (see RMSE below). Trained models are not in the repository, so run
`main.py` once first.

## Results

NASA C-MAPSS **FD001** (simulated turbofan engines): 100 training engines (20,631 rows), split 80 / 20 into train
and validation, and 100 test engines (13,096 rows). Metrics are on the last window of each test engine; lower is
better. The baseline row always predicts the average training RUL.

| Model | RMSE | MAE | NASA score |
|---|---:|---:|---:|
| **Transformer** (best) | **14.45** | **10.46** | **416** |
| GRU | 15.17 | 11.04 | 522 |
| LSTM | 16.36 | 11.86 | 649 |
| Random Forest | 16.86 | 12.02 | 893 |
| XGBoost | 17.18 | 12.43 | 889 |
| Linear Regression | 20.19 | 16.15 | 967 |
| *Baseline: predict the average* | *40.50* | *35.12* | *17,773* |

Anomaly detection (LSTM autoencoder, 20 held-out validation engines): precision 0.60, recall 0.93, F1 0.73;
false-alarm rate 23.7 % over all non-degraded windows and 2.4 % inside the healthy phase; a sustained alarm is raised
a median of 84 cycles before failure; reconstruction error is about 3.4× higher in the last 50 cycles than in the
healthy phase.

**How to read this honestly**

* These are single runs with one random seed, and the test set has only 100 engines, so gaps of 1–2 RMSE points
  between neighbouring models may be noise.
* The "best" model is picked by test RMSE (see *Method notes*), which is slightly optimistic.
* C-MAPSS is a simulation, so these numbers say nothing about accuracy on field data from real machines.
* On the synthetic fallback data the ranking was reversed: Linear Regression beat all three neural networks.

## Method notes

* **Target** — RUL is capped at 125 cycles (piecewise-linear), the standard benchmark choice. Test targets are capped
  the same way, and predictions are clipped to `[0, 125]`.
* **No leakage** — the `MinMaxScaler` is fit on training engines only; validation is split **by engine** (windows of
  one engine overlap in 29 of 30 cycles, so a per-window split would leak).
* **Baselines** use the last cycle of each window; the deep models use the full 30-cycle window.
* **Output scaling** — the three neural networks end in a fixed `x125` rescaling layer so they predict in cycles but
  train at O(1) scale (otherwise Adam needs thousands of steps just to reach the target magnitude).
* **Huber delta** — the networks use `Huber(delta=10)` instead of Keras' default `'huber'` (delta = 1, which is
  effectively L1 on a 0–125 cycle scale and biased the GRU towards predicting too much remaining life). Delta was
  chosen on validation RMSE among {1, 10, 30} using the GRU on the synthetic data, then applied to all three
  networks (`config.HUBER_DELTA`); it was not re-tuned on FD001.
* **Transformer** — sensors are projected to a 64-wide model dimension and a learned positional embedding is added;
  without positions, attention + average pooling cannot see the order of cycles.
* **Model selection** — the "best" model is the one with the lowest test RMSE, i.e. the standard C-MAPSS benchmark
  protocol. No hyper-parameters were tuned on the test set, but picking one of six models by test RMSE is slightly
  optimistic; use the validation split for selection in a production setting.
* **Anomaly detection** — the autoencoder is trained on the first 40 % of the life of most training engines;
  threshold = mean + 2·std of its reconstruction error on healthy windows of **15 % of training engines held back
  from fitting**. (Computing it on the windows the autoencoder was fit on is optimistic — an autoencoder reconstructs
  its own training data better than new engines — and gave a 36 % false-alarm rate on the synthetic data; that
  fit-window
  threshold is still stored in `anomaly_threshold.json` for reference.) Evaluation uses separate held-out engines:
  a window is "truly degraded" when it ends ≤ 50 cycles before failure, and an alarm needs 3 consecutive flagged
  windows. The false-alarm rate is reported both over all non-degraded windows (includes mid-life windows that are
  already drifting) and over the healthy phase only.
* **FD002 / FD004** have six operating conditions. This project uses a single global scaler (as specified); per-condition
  normalization would improve those subsets.

## Project structure

```
predictive_maintenance/
├── data/
│   ├── raw/                    # C-MAPSS text files (synthetic fallback in raw/synthetic/)
│   └── processed/              # normalized, windowed numpy arrays
├── src/
│   ├── config.py               # all hyper-parameters and paths (pathlib)
│   ├── inference.py            # model loading + message formatting shared by main/predict
│   ├── data/
│   │   ├── downloader.py       # find / download / synthesize the dataset
│   │   └── preprocessor.py     # load, RUL labels, sensor selection, scaling, windows
│   ├── features/engineer.py    # sliding windows + sensor correlation analysis
│   ├── models/
│   │   ├── baseline.py         # Linear Regression, Random Forest, XGBoost
│   │   ├── lstm_model.py       # stacked LSTM
│   │   ├── gru_model.py        # stacked GRU
│   │   ├── transformer_model.py# Transformer encoder
│   │   ├── anomaly_detector.py # LSTM autoencoder
│   │   └── dl_utils.py         # seeds, callbacks, shared training loop
│   ├── evaluation/metrics.py   # RMSE, MAE, NASA score, anomaly confusion matrix
│   └── visualization/
│       ├── plots.py            # the 10 figures
│       └── report.py           # HTML report builder
├── results/                    # models/, plots/, report.html, model_comparison.csv
├── notebooks/01_EDA.ipynb      # exploratory data analysis
├── main.py                     # full pipeline
├── predict.py                  # single-engine inference
├── requirements.txt
├── constraints.txt             # optional version pins (see Install)
└── README.md
```
