"""
report.py — builds results/report.html (self-contained: images are embedded as base64).

Plain Python string formatting, no templating dependency. The "key findings" are computed
from the actual results, never hardcoded.
"""
import base64
import datetime as dt
import html
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import MAX_RUL, REPORT_PATH

logger = logging.getLogger(__name__)

DEEP_MODELS = {"LSTM", "GRU", "Transformer"}

# (file name, section heading, caption)
PLOT_SECTIONS = [
    ("sensor_trends.png", "Sensor trends",
     "Raw readings of the informative sensors for one engine. Most drift slowly at first and "
     "accelerate towards failure — that drift is what the models learn."),
    ("rul_distribution.png", "RUL distribution",
     "Left: the piecewise-linear training target (RUL capped at "
     f"{MAX_RUL}). Right: how many cycles each training engine lasted."),
    ("correlation_heatmap.png", "Sensor correlation",
     "Strong sensor-to-sensor correlation means redundancy; the bottom row shows how strongly each "
     "sensor tracks RUL."),
    ("sliding_window_diagram.png", "Sliding-window concept",
     "Each training sample is a window of consecutive cycles; its label is the RUL at the window's last cycle."),
    ("model_comparison_rmse.png", "Model comparison — RMSE",
     "Root-mean-square error on the test engines (lower is better). The best model is highlighted."),
    ("model_comparison_nasa.png", "Model comparison — NASA score",
     "The NASA PHM-2008 score penalises late predictions (over-estimating remaining life) more "
     "heavily than early ones (lower is better)."),
    ("rul_predictions_actual.png", "True vs predicted RUL (best model)",
     "Orange = the model predicted more life than the engine really had (the costly direction)."),
    ("training_history.png", "Training history",
     "Training and validation loss of the three neural networks; the dot marks the epoch whose "
     "weights were kept (early stopping)."),
    ("anomaly_detection.png", "Anomaly detection",
     "LSTM autoencoder trained on healthy data only. Reconstruction error climbs as degradation "
     "sets in and crosses the threshold before failure."),
    ("feature_importance.png", "XGBoost feature importance",
     "Which sensors the gradient-boosted trees rely on most."),
]


def _embed(path: Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _key_findings(results: pd.DataFrame, best: str, y_test: np.ndarray,
                  predictions: Dict[str, np.ndarray], anomaly: dict, is_synthetic: bool) -> List[str]:
    e = html.escape
    findings = []
    r = results.set_index("Model")
    worst = results["RMSE"].idxmax()
    findings.append(
        f"<b>{e(best)}</b> is the most accurate model: RMSE {r.loc[best, 'RMSE']:.1f}, "
        f"MAE {r.loc[best, 'MAE']:.1f} and NASA score {r.loc[best, 'NASA Score']:,.0f} "
        f"— {1 - r.loc[best, 'RMSE'] / r.loc[results.loc[worst, 'Model'], 'RMSE']:.0%} lower RMSE than "
        f"the weakest model ({e(results.loc[worst, 'Model'])})."
    )

    deep = results[results["Model"].isin(DEEP_MODELS)]
    classic = results[~results["Model"].isin(DEEP_MODELS)]
    if len(deep) and len(classic):
        d, c = deep.iloc[0], classic.iloc[0]
        diff = (c["RMSE"] - d["RMSE"]) / c["RMSE"]
        verdict = (f"{abs(diff):.0%} lower RMSE than" if diff > 0 else f"{abs(diff):.0%} higher RMSE than")
        findings.append(
            f"Best sequence model ({e(d['Model'])}, RMSE {d['RMSE']:.1f}) has {verdict} the best classical "
            f"baseline ({e(c['Model'])}, RMSE {c['RMSE']:.1f}). Windows of history "
            f"{'help' if diff > 0 else 'did not help here'} compared with a single-cycle snapshot."
        )

    pred = np.clip(predictions[best], 0, MAX_RUL)
    d_ = pred - y_test
    score = np.where(d_ < 0, np.exp(-d_ / 13) - 1, np.exp(d_ / 10) - 1)
    late = d_ >= 0
    findings.append(
        f"The NASA score is asymmetric: {best}'s {late.sum()} late predictions "
        f"({late.mean():.0%} of engines) contribute {score[late].sum() / score.sum():.0%} of its total "
        f"penalty. Over-estimating remaining life is the costly mistake in maintenance planning."
    )

    cm = anomaly["confusion"]
    lead = anomaly["median_lead_time"]
    lead_txt = (f"a median of {lead:.0f} cycles before failure" if np.isfinite(lead)
                else "but no sustained alarm was raised before failure")
    findings.append(
        f"The autoencoder's reconstruction error is {anomaly['mean_error_degraded'] / anomaly['mean_error_healthy']:.1f}× "
        f"higher in the last {anomaly.get('rul_horizon', 50)} cycles than in the healthy phase; it flags "
        f"{cm['recall']:.0%} of degraded windows at a {cm['false_alarm_rate']:.1%} false-alarm rate and "
        f"raises a sustained alarm {lead_txt}."
    )
    if is_synthetic:
        findings.append(
            "<b>These numbers come from the SYNTHETIC fallback dataset</b>, not real NASA data. They "
            "verify that the pipeline works end to end but are not comparable to published C-MAPSS "
            "benchmark results. Place the real files in <code>data/raw/</code> and re-run."
        )
    return findings


def build_report(subset: str, is_synthetic: bool, dataset_info: dict, results: pd.DataFrame,
                 best_model: str, y_test: np.ndarray, predictions: Dict[str, np.ndarray],
                 anomaly: dict, plot_paths: Dict[str, Path],
                 output_path: Path = REPORT_PATH) -> Path:
    e = html.escape
    today = dt.date.today().strftime("%B %d, %Y")

    # ---- model table ----------------------------------------------------------------
    rows = []
    for _, r in results.iterrows():
        is_best = r["Model"] == best_model
        rows.append(
            f'<tr class="{"best" if is_best else ""}"><td>{e(r["Model"])}{" ★ best" if is_best else ""}</td>'
            f'<td class="num">{r["RMSE"]:.2f}</td><td class="num">{r["MAE"]:.2f}</td>'
            f'<td class="num">{r["NASA Score"]:,.1f}</td></tr>'
        )
    model_table = (
        '<table><thead><tr><th>Model</th><th class="num">RMSE</th><th class="num">MAE</th>'
        '<th class="num">NASA score</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>"
    )

    # ---- dataset -----------------------------------------------------------------
    info_rows = "".join(f"<tr><th>{e(str(k))}</th><td>{e(str(v))}</td></tr>" for k, v in dataset_info.items())

    # ---- anomaly -----------------------------------------------------------------
    cm = anomaly["confusion"]
    lead = anomaly["median_lead_time"]
    anomaly_html = f"""
    <div class="grid2">
      <table class="cm">
        <caption>Confusion matrix — held-out engines, per window</caption>
        <thead><tr><th></th><th>flagged normal</th><th>flagged anomalous</th></tr></thead>
        <tbody>
          <tr><th>actually healthy</th><td class="num">{cm['tn']:,}</td><td class="num">{cm['fp']:,}</td></tr>
          <tr><th>actually degraded<br><small>(≤ {anomaly.get('rul_horizon', 50)} cycles to failure)</small></th>
              <td class="num">{cm['fn']:,}</td><td class="num">{cm['tp']:,}</td></tr>
        </tbody>
      </table>
      <table>
        <tbody>
          <tr><th>Threshold (mean + 2·std of healthy error, from {e(str(anomaly['threshold_source']))})</th><td class="num">{anomaly['threshold']:.5f}</td></tr>
          <tr><th>Precision / recall / F1</th><td class="num">{cm['precision']:.2f} / {cm['recall']:.2f} / {cm['f1']:.2f}</td></tr>
          <tr><th>False-alarm rate: all non-degraded windows / healthy phase only</th><td class="num">{cm['false_alarm_rate']:.1%} / {anomaly['false_alarm_rate_healthy']:.1%}</td></tr>
          <tr><th>Engines with a sustained alarm near failure</th><td class="num">{anomaly['n_alarmed']} / {anomaly['n_engines']}</td></tr>
          <tr><th>Median warning lead time</th><td class="num">{'%.0f cycles' % lead if np.isfinite(lead) else 'n/a'}</td></tr>
          <tr><th>Mean error: healthy phase → degraded</th><td class="num">{anomaly['mean_error_healthy']:.5f} → {anomaly['mean_error_degraded']:.5f}</td></tr>
          <tr><th>Mean error–vs–age Spearman ρ per engine</th><td class="num">{anomaly['error_trend_corr']:.2f}</td></tr>
        </tbody>
      </table>
    </div>"""

    findings = "".join(f"<li>{f}</li>" for f in _key_findings(
        results, best_model, y_test, predictions, anomaly, is_synthetic))

    # ---- plots -------------------------------------------------------------------
    figures = []
    for fname, heading, caption in PLOT_SECTIONS:
        path = plot_paths.get(fname)
        if path is None or not Path(path).exists():
            continue
        figures.append(
            f'<figure><h3>{e(heading)}</h3>'
            f'<img alt="{e(heading)}" src="data:image/png;base64,{_embed(path)}">'
            f"<figcaption>{e(caption)}</figcaption></figure>"
        )

    banner = ""
    if is_synthetic:
        banner = ('<div class="banner"><b>Synthetic data.</b> Real C-MAPSS files were not found in '
                  '<code>data/raw/</code>, so a generated C-MAPSS-like dataset was used. Results demonstrate '
                  'the pipeline, not real-world accuracy.</div>')

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Predictive Maintenance Report — NASA C-MAPSS {e(subset)}</title>
<style>
  :root {{ color-scheme: light; --bg:#f9f9f7; --card:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e;
          --line:#e1e0d9; --blue:#2a78d6; --soft:#eaf2fc; --warn:#fff6e0; --warnline:#e0b13a; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
         font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }}
  main {{ max-width:1080px; margin:0 auto; padding:32px 20px 64px; }}
  h1 {{ font-size:1.9rem; margin:0 0 4px; }}
  h2 {{ font-size:1.3rem; margin:44px 0 12px; padding-top:12px; border-top:1px solid var(--line); }}
  h3 {{ font-size:1.02rem; margin:0 0 10px; }}
  .sub {{ color:var(--ink2); margin:0 0 20px; }}
  .banner {{ background:var(--warn); border:1px solid var(--warnline); border-radius:8px; padding:12px 16px; margin:16px 0; }}
  table {{ border-collapse:collapse; width:100%; background:var(--card); border:1px solid var(--line); border-radius:8px; }}
  th, td {{ padding:9px 14px; text-align:left; border-bottom:1px solid var(--line); vertical-align:top; }}
  thead th {{ background:#f3f2ee; font-weight:600; }}
  td.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  tr.best td {{ background:var(--soft); font-weight:600; }}
  table.cm th, table.cm td {{ text-align:center; }}
  caption {{ caption-side:top; text-align:left; font-weight:600; padding:0 0 8px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1.3fr; gap:20px; align-items:start; }}
  @media (max-width:800px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
  figure {{ margin:0 0 28px; background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; }}
  figure img {{ width:100%; height:auto; display:block; }}
  figcaption {{ color:var(--ink2); font-size:.92rem; margin-top:10px; }}
  ul.findings li {{ margin-bottom:10px; }}
  code {{ background:#efeee9; padding:1px 5px; border-radius:4px; }}
  footer {{ color:var(--ink2); font-size:.85rem; margin-top:48px; }}
</style></head>
<body><main>
  <h1>Predictive Maintenance — NASA C-MAPSS {e(subset)}</h1>
  <p class="sub">Remaining Useful Life (RUL) prediction and anomaly detection for turbofan engines · generated {today}</p>
  {banner}

  <h2>Key findings</h2>
  <ul class="findings">{findings}</ul>

  <h2>Dataset</h2>
  <table><tbody>{info_rows}</tbody></table>

  <h2>Model comparison</h2>
  <p class="sub">Evaluated on the last observed window of every test engine against the true RUL
  (capped at {MAX_RUL}); predictions are clipped to [0, {MAX_RUL}]. Lower is better for all three metrics.</p>
  {model_table}

  <h2>Anomaly detection summary</h2>
  {anomaly_html}

  <h2>Figures</h2>
  {"".join(figures)}

  <footer>Generated by <code>main.py</code> on {today}. Models, scaler and plots live in <code>results/</code>.</footer>
</main></body></html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(page, encoding="utf-8")
    logger.info("HTML report written to %s (%.1f MB)", output_path, output_path.stat().st_size / 1e6)
    return output_path
