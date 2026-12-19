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

Real output from the last run (synthetic data):

```
Engine #1 has estimated 96 cycles remaining before maintenance.

  Model used    : Linear Regression (best from last training run)
  Cycles seen   : 127 (prediction uses the last 30)
  Status        : OK — no maintenance needed yet
  True RUL      : 59 cycles (from RUL_FD001.txt; error +36.9)
  Anomaly check : normal (reconstruction error 0.00658 vs threshold 0.00909)
  NOTE          : models were trained on SYNTHETIC data (no real C-MAPSS files found).
```

Use `--model GRU` (or any model name) to override the best model. It loads the saved model and the scaler fitted
on the training data, takes the engine's last 30 test cycles, predicts, and also reports the autoencoder's anomaly
verdict. Values of 125 or more are reported as `125+` because the training target is capped at 125. Note that
individual predictions can be off by tens of cycles (see RMSE below) — the example above is a 37-cycle late miss.

## Results

Last run: `python main.py --subset FD001` on the **synthetic** fallback dataset (100 train engines, 100 test engines;
80 / 20 train / validation split of the training engines). Metrics are on the last window of each of the 100 test
engines; lower is better. Regenerate with your own data to update this table (`results/model_comparison.csv`).

| Model | RMSE | MAE | NASA score |
|---|---:|---:|---:|
| **Linear Regression** (best) | **23.32** | **19.06** | **2,828** |
| Random Forest | 24.34 | 19.53 | 3,286 |
| XGBoost | 24.75 | 19.88 | 4,148 |
| LSTM | 26.39 | 20.53 | 4,615 |
| GRU | 27.87 | 20.13 | 10,342 |
| Transformer | 27.91 | 20.70 | 9,186 |

Anomaly detection (LSTM autoencoder, 20 held-out engines): precision 0.73, recall 0.79, F1 0.76; false-alarm rate
11.6 % over all non-degraded windows and 0.0 % inside the healthy phase; a sustained alarm is raised a median of
49 cycles before failure; reconstruction error is 3.6× higher in the last 50 cycles than in the healthy phase.

**How to read this honestly**

* On this synthetic data the deep sequence models did **not** beat the classical baselines. The three networks
  overfit the 80 training engines (training loss keeps falling while validation loss stalls — see
  `training_history.png`), and a plain Ridge regression on the *flattened* 30-cycle window reached RMSE ≈ 18.8 in a
  diagnostic run, so the history does carry signal the networks are not extracting. The synthetic engines also carry
  engine-specific offsets that make a short window ambiguous. Do not read the ranking as a verdict on real C-MAPSS,
  where sequence models normally win — run the pipeline on the real files to find out.
* The test set has only 100 engines, so RMSE differences of 1–2 points between the deep models are within noise.
* The "best" model is picked by test RMSE (see *Method notes*), which is slightly optimistic.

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
  chosen on validation RMSE among {1, 10, 30} using the GRU, then applied to all three networks (`config.HUBER_DELTA`).
* **Transformer** — sensors are projected to a 64-wide model dimension and a learned positional embedding is added;
  without positions, attention + average pooling cannot see the order of cycles.
* **Model selection** — the "best" model is the one with the lowest test RMSE, i.e. the standard C-MAPSS benchmark
  protocol. No hyper-parameters were tuned on the test set, but picking one of six models by test RMSE is slightly
  optimistic; use the validation split for selection in a production setting.
* **Anomaly detection** — the autoencoder is trained on the first 40 % of the life of most training engines;
  threshold = mean + 2·std of its reconstruction error on healthy windows of **15 % of training engines held back
  from fitting**. (Computing it on the windows the autoencoder was fit on is optimistic — an autoencoder reconstructs
  its own training data better than new engines — and gave a 36 % false-alarm rate in testing; that fit-window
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
