"""
plots.py â€” every figure of the project, saved as PNG into results/plots/.

Visual rules (static charts, so values are labelled directly instead of via tooltips):
  * one validated categorical palette (blue / orange), diverging blue<->red with a gray
    midpoint for correlations, emphasis (one highlighted bar, the rest muted) for rankings;
  * hairline, solid, recessive gridlines; thin marks; text in ink colours, never series colours;
  * seaborn theme as the base, 150 dpi, every figure at least 12 x 6 inches.
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from src.config import (
    HEALTHY_FRACTION, MAX_RUL, PLOT_DPI, PLOTS_DIR, STEP_SIZE, WINDOW_SIZE,
)
from src.evaluation.metrics import mae, nasa_score, rmse

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Design tokens
# --------------------------------------------------------------------------- #
C = {
    "surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
    "grid": "#e1e0d9", "axis": "#c3c2b7", "neutral": "#c9c8c0",
    "blue": "#2a78d6", "orange": "#eb6834", "blue_light": "#86b6ef", "blue_dark": "#1c5cab",
    "red": "#e34948", "critical": "#d03b3b", "mid": "#f0efec",
}
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", [C["blue"], C["mid"], C["red"]])


def apply_style() -> None:
    """Seaborn base theme + project tokens."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        "figure.facecolor": C["surface"], "axes.facecolor": C["surface"],
        "savefig.facecolor": C["surface"],
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "text.color": C["ink"], "axes.labelcolor": C["ink2"], "axes.titlecolor": C["ink"],
        "xtick.color": C["ink2"], "ytick.color": C["ink2"],
        "axes.edgecolor": C["axis"], "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": C["grid"], "grid.linestyle": "-", "grid.linewidth": 0.7,
        "axes.grid": True, "axes.axisbelow": True,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.frameon": False, "legend.fontsize": 10,
        "lines.linewidth": 1.1,
    })


@dataclass
class PlotData:
    """Everything the plots need, assembled once by main.py."""
    df_train: pd.DataFrame                  # un-normalised training rows incl. RUL, life
    feature_cols: List[str]
    corr: pd.DataFrame                      # sensor (+RUL) correlation matrix
    results: pd.DataFrame                   # evaluate_all_models() output
    y_test: np.ndarray
    predictions: Dict[str, np.ndarray]
    best_model: str
    histories: Dict[str, dict]
    anomaly: dict                           # AnomalyDetector.evaluate() output
    importance: Optional[Dict[str, float]] = None
    window_size: int = WINDOW_SIZE
    step_size: int = STEP_SIZE
    example_engine: int = 1
    extra: dict = field(default_factory=dict)


def _save(fig, name: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("  saved %s", path.name)
    return path


def _plain_log_axis(ax) -> None:
    """Log y-axis with readable ticks (0.02, 0.03, 0.05 ...) instead of 2x10^-2."""
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5), numticks=20))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _legend_below(ax, ncol: int = 3) -> None:
    """Legend under the axes so it never covers data."""
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=ncol)


def _label_color(rgb) -> str:
    """Ink for light backgrounds, white for dark ones."""
    lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    return C["ink"] if lum > 0.45 else "#ffffff"


# --------------------------------------------------------------------------- #
# 1. Sensor trends
# --------------------------------------------------------------------------- #
def plot_sensor_trends(df: pd.DataFrame, feature_cols: List[str], engine_id: int = 1,
                       out_dir: Path = PLOTS_DIR) -> Path:
    g = df[df["engine_id"] == engine_id].sort_values("cycle")
    n = len(feature_cols)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 2.6 * nrows + 1.2), sharex=True)
    axes = np.atleast_2d(axes)
    for ax, col in zip(axes.ravel(), feature_cols):
        ax.plot(g["cycle"], g[col], color=C["blue_light"], lw=0.9)
        ax.plot(g["cycle"], g[col].rolling(10, min_periods=1).mean(), color=C["blue_dark"], lw=1.6)
        ax.set_title(col.replace("_", " "), fontsize=10.5, color=C["ink"])
        ax.tick_params(labelsize=8.5)
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")   # no "+2.388e3" offsets
        ax.margins(x=0.01)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("cycle", fontsize=10)
    handles = [plt.Line2D([], [], color=C["blue_light"], lw=1.2, label="raw reading"),
               plt.Line2D([], [], color=C["blue_dark"], lw=1.8, label="10-cycle moving average")]
    fig.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 0.985))
    fig.suptitle(f"Sensor degradation over time â€” engine #{engine_id} ({len(g)} cycles to failure)",
                 x=0.01, ha="left", fontsize=14, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, "sensor_trends.png", out_dir)


# --------------------------------------------------------------------------- #
# 2. RUL distribution
# --------------------------------------------------------------------------- #
def plot_rul_distribution(df: pd.DataFrame, out_dir: Path = PLOTS_DIR) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    bar_kw = dict(color=C["blue"], edgecolor=C["surface"], linewidth=1.0)

    ax1.hist(df["RUL"], bins=np.arange(0, MAX_RUL + 6, 5), **bar_kw)
    share = float((df["RUL"] >= MAX_RUL).mean())
    ax1.set_title("Training targets: RUL per cycle (piecewise-linear)")
    ax1.set_xlabel("RUL (cycles)")
    ax1.set_ylabel("rows")
    ax1.annotate(f"{share:.0%} of rows sit at the {MAX_RUL}-cycle cap\n(engine still 'healthy')",
                 xy=(MAX_RUL, ax1.get_ylim()[1] * 0.85), xytext=(MAX_RUL - 5, ax1.get_ylim()[1] * 0.85),
                 ha="right", va="top", fontsize=10, color=C["ink2"])

    lives = df.groupby("engine_id")["cycle"].max()
    ax2.hist(lives, bins=15, **bar_kw)
    ax2.set_ylim(0, ax2.get_ylim()[1] * 1.18)                  # headroom so the label clears the bars
    ax2.axvline(lives.median(), color=C["ink2"], lw=1.0)
    ax2.text(lives.median(), 0.985, f" median {lives.median():.0f} cycles", transform=ax2.get_xaxis_transform(),
             va="top", ha="left", fontsize=10, color=C["ink2"])
    ax2.set_title(f"Cycles to failure per engine ({len(lives)} engines)")
    ax2.set_xlabel("engine life (cycles)")
    ax2.set_ylabel("engines")
    fig.tight_layout()
    return _save(fig, "rul_distribution.png", out_dir)


# --------------------------------------------------------------------------- #
# 3. Correlation heatmap
# --------------------------------------------------------------------------- #
def plot_correlation_heatmap(corr: pd.DataFrame, out_dir: Path = PLOTS_DIR) -> Path:
    labels = [c.replace("sensor_", "s") if c != "RUL" else "RUL" for c in corr.columns]
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(12.5, 10.5))
    sns.heatmap(corr, mask=mask, cmap=DIVERGING, vmin=-1, vmax=1, center=0, square=True,
                linewidths=1.5, linecolor=C["surface"], ax=ax, xticklabels=labels, yticklabels=labels,
                cbar_kws={"shrink": 0.7, "label": "Pearson correlation"})
    ax.grid(False)
    # Annotate only the strong relationships (|r| >= 0.5) so the figure stays readable.
    for i in range(corr.shape[0]):
        for j in range(i + 1):
            r = corr.iloc[i, j]
            if i != j and abs(r) >= 0.5:
                ax.text(j + 0.5, i + 0.5, f"{r:.2f}", ha="center", va="center", fontsize=8,
                        color=_label_color(DIVERGING((r + 1) / 2)[:3]))
    ax.tick_params(length=0)
    ax.set_title("Sensor-to-sensor correlation (training data, incl. RUL; values shown for |r| â‰¥ 0.5)",
                 loc="left", pad=14)
    fig.tight_layout()
    return _save(fig, "correlation_heatmap.png", out_dir)


# --------------------------------------------------------------------------- #
# 4 / 5. Model comparison bars
# --------------------------------------------------------------------------- #
def _plot_model_bars(results: pd.DataFrame, metric: str, title: str, ylabel: str, filename: str,
                     out_dir: Path, log_if_wide: bool = False) -> Path:
    df = results.sort_values(metric).reset_index(drop=True)
    colors = [C["blue"] if i == 0 else C["neutral"] for i in range(len(df))]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    bars = ax.bar(df["Model"], df[metric], color=colors, edgecolor=C["surface"], linewidth=1.5, width=0.62)

    use_log = log_if_wide and df[metric].max() / max(df[metric].min(), 1e-9) > 20
    if use_log:
        ax.set_yscale("log")
        ylabel += " (log scale)"
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    for bar, value in zip(bars, df[metric]):
        ax.annotate(f"{value:,.1f}" if value < 1000 else f"{value:,.0f}",
                    (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=10.5, color=C["ink"])
    ax.margins(y=0.12)
    ax.set_title(title, pad=24)
    ax.text(0.0, 1.02, f"lower is better â€” best: {df['Model'][0]}", transform=ax.transAxes,
            va="bottom", ha="left", fontsize=10, color=C["ink2"])
    fig.tight_layout()
    return _save(fig, filename, out_dir)


def plot_model_comparison_rmse(results: pd.DataFrame, out_dir: Path = PLOTS_DIR) -> Path:
    return _plot_model_bars(results, "RMSE", "Model comparison â€” RMSE on the test engines",
                            "RMSE (cycles)", "model_comparison_rmse.png", out_dir)


def plot_model_comparison_nasa(results: pd.DataFrame, out_dir: Path = PLOTS_DIR) -> Path:
    return _plot_model_bars(results, "NASA Score", "Model comparison â€” NASA asymmetric score",
                            "NASA score", "model_comparison_nasa.png", out_dir, log_if_wide=True)


# --------------------------------------------------------------------------- #
# 6. True vs predicted RUL
# --------------------------------------------------------------------------- #
def plot_rul_predictions(y_true: np.ndarray, y_pred: np.ndarray, model_name: str,
                         out_dir: Path = PLOTS_DIR) -> Path:
    y_pred = np.clip(y_pred, 0, MAX_RUL)
    late = y_pred > y_true            # predicting MORE life than remains is the dangerous direction
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [1, 1.15]})

    pt_kw = dict(s=70, edgecolor=C["surface"], linewidth=1.0, zorder=3)
    ax.scatter(y_true[~late], y_pred[~late], color=C["blue"], label="early / on time (safe side)", **pt_kw)
    ax.scatter(y_true[late], y_pred[late], color=C["orange"], label="late (predicts more life than left)", **pt_kw)
    lim = MAX_RUL + 5
    ax.plot([0, lim], [0, lim], color=C["ink2"], lw=1.0, ls="--", zorder=2, label="perfect prediction")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("true RUL (cycles)"); ax.set_ylabel("predicted RUL (cycles)")
    ax.set_title(f"{model_name}: true vs predicted RUL")
    ax.legend(loc="upper left")
    stats = (f"RMSE {rmse(y_true, y_pred):.1f}  Â·  MAE {mae(y_true, y_pred):.1f}  Â·  "
             f"NASA {nasa_score(y_true, y_pred):,.0f}")
    ax.text(0.98, 0.03, stats, transform=ax.transAxes, ha="right", fontsize=10, color=C["ink2"])

    order = np.argsort(y_true)
    err = (y_pred - y_true)[order]
    x = np.arange(len(err))
    ax2.bar(x, err, color=np.where(err > 0, C["orange"], C["blue"]), edgecolor=C["surface"],
            linewidth=0.6, width=0.85)
    ax2.axhline(0, color=C["axis"], lw=1.0)
    ax2.set_xlabel("test engines, sorted by true RUL (shortest remaining life â†’ longest)")
    ax2.set_ylabel("prediction error (cycles)")
    ax2.set_title("Error per engine (above zero = late)")
    ax2.grid(axis="x", visible=False)
    ax2.margins(x=0.01)
    fig.tight_layout()
    return _save(fig, "rul_predictions_actual.png", out_dir)


# --------------------------------------------------------------------------- #
# 7. Training history
# --------------------------------------------------------------------------- #
def plot_training_history(histories: Dict[str, dict], out_dir: Path = PLOTS_DIR) -> Path:
    names = [n for n in ("LSTM", "GRU", "Transformer") if n in histories] or list(histories)
    fig, axes = plt.subplots(1, len(names), figsize=(6.2 * len(names), 5.8))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        h = histories[name]
        epochs = np.arange(1, len(h["loss"]) + 1)
        ax.plot(epochs, h["loss"], color=C["blue"], lw=1.6, label="train")
        ax.plot(epochs, h["val_loss"], color=C["orange"], lw=1.6, label="validation")
        best = int(np.argmin(h["val_loss"]))
        ax.scatter([epochs[best]], [h["val_loss"][best]], s=64, color=C["orange"],
                   edgecolor=C["surface"], linewidth=1.0, zorder=4)
        ax.annotate(f"best epoch {best + 1}", (epochs[best], h["val_loss"][best]), xytext=(0, -20),
                    textcoords="offset points", ha="center", fontsize=9.5, color=C["ink2"])
        ax.set_yscale("log"); _plain_log_axis(ax)
        ax.set_xlabel("epoch"); ax.set_ylabel("Huber loss (log scale)")
        ax.set_title(name)
        ax.legend(loc="upper right")
    fig.suptitle("Training history â€” loss per epoch", x=0.01, ha="left", fontsize=14,
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, "training_history.png", out_dir)


# --------------------------------------------------------------------------- #
# 8. Anomaly detection
# --------------------------------------------------------------------------- #
def plot_anomaly_detection(anomaly: dict, engine_id: Optional[int] = None,
                           out_dir: Path = PLOTS_DIR) -> Path:
    meta: pd.DataFrame = anomaly["meta"].copy()
    meta["error"] = anomaly["errors"]
    meta["flag"] = anomaly["flags"]
    thr = anomaly["threshold"]

    if engine_id is None:           # the engine whose life is closest to the median
        lives = meta.groupby("engine_id")["life"].first()
        engine_id = int((lives - lives.median()).abs().idxmin())
    g = meta[meta["engine_id"] == engine_id].sort_values("end_cycle")
    life = int(g["life"].iloc[0])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.25, 1]})

    # --- one engine over its life --------------------------------------------------
    ax.axvspan(0, HEALTHY_FRACTION * life, color=C["grid"], alpha=0.7, lw=0)
    ax.text(HEALTHY_FRACTION * life / 2, 0.97, "healthy phase\n(autoencoder trained on this)",
            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.5, color=C["ink2"])
    ax.plot(g["end_cycle"], g["error"], color=C["blue"], lw=1.6, label="reconstruction error")
    ax.axhline(thr, color=C["critical"], lw=1.2, ls="--", label=f"threshold = mean + 2Â·std ({thr:.4f})")
    flagged = g[g["flag"]]
    ax.scatter(flagged["end_cycle"], flagged["error"], s=44, color=C["critical"], edgecolor=C["surface"],
               linewidth=0.8, zorder=4, label=f"flagged anomalous ({len(flagged)} windows)")
    ax.set_yscale("log"); _plain_log_axis(ax)
    ax.set_xlabel("cycle"); ax.set_ylabel("window reconstruction error (MSE, log scale)")
    ax.set_title(f"Engine #{engine_id}: error rises as it approaches failure (cycle {life})")
    _legend_below(ax)

    # --- whole held-out fleet vs. time to failure ------------------------------------
    meta["bin"] = (meta["rul_true"] // 10 * 10).clip(upper=250)
    stats = meta.groupby("bin")["error"].agg(
        median="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75), n="size")
    stats = stats[stats["n"] >= 5]
    x = stats.index.to_numpy() + 5
    ax2.fill_between(x, stats["q25"], stats["q75"], color=C["blue_light"], alpha=0.45, lw=0,
                     label="middle 50% of windows")
    ax2.plot(x, stats["median"], color=C["blue"], lw=1.8, label="median across engines")
    ax2.axhline(thr, color=C["critical"], lw=1.2, ls="--", label="threshold")
    ax2.axvspan(0, 50, color=C["grid"], alpha=0.7, lw=0)
    ax2.text(25, 0.97, "last 50 cycles", transform=ax2.get_xaxis_transform(), ha="center", va="top",
             fontsize=9.5, color=C["ink2"])
    ax2.set_yscale("log"); _plain_log_axis(ax2)
    ax2.invert_xaxis()
    ax2.set_xlabel("cycles remaining until failure (time runs left â†’ right)")
    ax2.set_ylabel("reconstruction error (log scale)")
    ax2.set_title(f"All {anomaly['n_engines']} held-out engines")
    _legend_below(ax2)
    fig.tight_layout()
    return _save(fig, "anomaly_detection.png", out_dir)


# --------------------------------------------------------------------------- #
# 9. Feature importance
# --------------------------------------------------------------------------- #
def plot_feature_importance(importance: Dict[str, float], top_n: int = 15,
                            out_dir: Path = PLOTS_DIR) -> Path:
    items = sorted(importance.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    names = [k.replace("_", " ") for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    fig, ax = plt.subplots(figsize=(12, max(6.0, 0.42 * len(items) + 2)))
    bars = ax.barh(names, vals, color=C["blue"], edgecolor=C["surface"], linewidth=1.5, height=0.66)
    for bar, v in zip(bars, vals):
        ax.annotate(f"{v:.3f}", (v, bar.get_y() + bar.get_height() / 2), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=10, color=C["ink2"])
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.1)
    ax.set_xlabel("XGBoost feature importance (gain share)")
    ax.set_title(f"What drives the XGBoost RUL prediction â€” top {len(items)} sensors")
    fig.tight_layout()
    return _save(fig, "feature_importance.png", out_dir)


# --------------------------------------------------------------------------- #
# 10. Sliding window diagram
# --------------------------------------------------------------------------- #
def plot_sliding_window_diagram(window_size: int = WINDOW_SIZE, step_size: int = STEP_SIZE,
                                n_features: int = 14, out_dir: Path = PLOTS_DIR) -> Path:
    fig, ax = plt.subplots(figsize=(15, 7.5))
    ax.set_xlim(0, 30); ax.set_ylim(0, 15)
    ax.axis("off"); ax.grid(False)

    def box(x, y, w, h, fc, ec, text=None, tc=C["ink"], fs=10, lw=1.2, alpha=1.0, round_=0.12):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={round_}",
                                    fc=fc, ec=ec, lw=lw, alpha=alpha))
        if text:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)

    ax.text(0.3, 14.4, "How the sliding window turns one engine's history into training samples",
            fontsize=14, fontweight="bold", va="center")
    ax.text(0.3, 13.7, f"window length W = {window_size} cycles, stride S = {step_size}, "
            f"F = {n_features} sensors  (schematic: the drawing shows fewer cells than W)",
            fontsize=10.5, color=C["ink2"], va="center")

    # timeline of cycles
    n_cells, x0, y_tl = 18, 1.0, 11.2
    ax.text(x0, y_tl + 1.45, "one engine's sensor stream â€” one row per cycle", fontsize=10.5, color=C["ink2"])
    for i in range(n_cells):
        box(x0 + i * 0.95, y_tl, 0.9, 0.9, C["mid"], C["axis"], text=str(i + 1), fs=8.5, tc=C["ink2"], lw=0.8,
            round_=0.06)
    ax.text(x0 + n_cells * 0.95 + 0.15, y_tl + 0.45, "â€¦  failure", fontsize=10, color=C["ink2"], va="center")
    ax.annotate("", xy=(x0 + n_cells * 0.95 + 3.0, y_tl - 0.35), xytext=(x0, y_tl - 0.35),
                arrowprops=dict(arrowstyle="-|>", color=C["axis"], lw=1.0))
    ax.text(x0 + n_cells * 0.95 + 3.0, y_tl - 0.75, "time (cycles)", ha="right", fontsize=9, color=C["muted"])

    # three consecutive windows
    wdraw = 9
    colours = [(C["blue"], "Window 1", f"cycles 1 â€¦ W"),
               (C["orange"], "Window 2", f"cycles 1+S â€¦ W+S"),
               (C["blue_dark"], "Window 3", f"cycles 1+2S â€¦ W+2S")]
    for k, (col, name, span) in enumerate(colours):
        y = 8.7 - k * 1.85
        xs = x0 + k * step_size * 0.95
        box(xs, y, wdraw * 0.95 - 0.05, 1.15, col, col, alpha=0.18, lw=1.6)
        box(xs + (wdraw - 1) * 0.95, y, 0.9, 1.15, col, col, alpha=0.95, lw=1.0, round_=0.06)   # last cycle
        ax.text(xs + 0.25, y + 0.575, f"{name}  Â·  {span}", va="center", fontsize=10.5, color=C["ink"])
        # arrow from the window's last cycle to its label
        end_x = xs + wdraw * 0.95
        ax.add_patch(FancyArrowPatch((end_x + 0.1, y + 0.575), (21.2, y + 0.575), arrowstyle="-|>",
                                     mutation_scale=12, color=col, lw=1.4))
        last = ["W", "W+S", "W+2S"][k]
        box(21.4, y - 0.05, 7.8, 1.25, C["surface"], col, lw=1.4,
            text=f"target y{k + 1} = RUL at cycle {last}\n(capped at {MAX_RUL})", fs=10)
    ax.text(x0 + 0.1, 4.25, "dark cell = the window's last cycle: its RUL becomes the training label",
            fontsize=9.5, color=C["ink2"])

    # pipeline strip
    y_p = 1.4
    box(1.0, y_p, 7.6, 2.2, C["surface"], C["blue"], lw=1.6,
        text=f"X  Â·  shape (n_windows, {window_size}, {n_features})\nnormalized sensors, windows\nnever cross engines", fs=10)
    box(11.2, y_p, 7.0, 2.2, C["surface"], C["blue"], lw=1.6,
        text="Model\nLSTM Â· GRU Â· Transformer\n(baselines see the last cycle only)", fs=10)
    box(21.4, y_p, 7.8, 2.2, C["surface"], C["blue"], lw=1.6,
        text="predicted RUL\n(cycles until maintenance)", fs=10)
    for xa, xb in ((8.75, 11.05), (18.35, 21.25)):
        ax.add_patch(FancyArrowPatch((xa, y_p + 1.1), (xb, y_p + 1.1), arrowstyle="-|>",
                                     mutation_scale=14, color=C["ink2"], lw=1.4))
    ax.text(1.0, 0.55, "Validation engines are held out whole â€” overlapping windows of one engine are never "
            "split across train and validation.", fontsize=9.5, color=C["ink2"])
    return _save(fig, "sliding_window_diagram.png", out_dir)


# --------------------------------------------------------------------------- #
# Everything
# --------------------------------------------------------------------------- #
def generate_all_plots(data: PlotData, out_dir: Path = PLOTS_DIR) -> Dict[str, Path]:
    """Render all 10 figures; returns {file_name: path}."""
    plt.switch_backend("Agg")        # headless: write PNGs only (set here, not at import, so notebooks still render inline)
    apply_style()
    logger.info("Rendering plots into %s", out_dir)
    best_pred = data.predictions[data.best_model]
    paths = [
        plot_sensor_trends(data.df_train, data.feature_cols, data.example_engine, out_dir),
        plot_rul_distribution(data.df_train, out_dir),
        plot_correlation_heatmap(data.corr, out_dir),
        plot_model_comparison_rmse(data.results, out_dir),
        plot_model_comparison_nasa(data.results, out_dir),
        plot_rul_predictions(data.y_test, best_pred, data.best_model, out_dir),
        plot_training_history(data.histories, out_dir),
        plot_anomaly_detection(data.anomaly, out_dir=out_dir),
    ]
    if data.importance:
        paths.append(plot_feature_importance(data.importance, out_dir=out_dir))
    else:
        logger.warning("No XGBoost feature importances available â€” skipping feature_importance.png")
    paths.append(plot_sliding_window_diagram(data.window_size, data.step_size,
                                             len(data.feature_cols), out_dir))
    return {p.name: p for p in paths}
