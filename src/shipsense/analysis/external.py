"""Option B (Section 19): relate the online discourse to a physical time series
(e.g. AIS-based port emission estimates, air-quality monitoring, satellite NO2).

The external series is treated as context, NOT as ground truth that discourse
volume should predict: we report lagged cross-correlations of *detrended*
series and Granger-type tests only as exploratory evidence.
Input: CSV with a date column and one or more numeric columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..config import Config
from ..io import write_csv, write_json


def lagged_xcorr(x: pd.Series, y: pd.Series, max_lag: int) -> pd.DataFrame:
    """corr(x_t, y_{t+lag}); positive lag = discourse (y) follows the physical series (x).
    Series are first-differenced to remove trends."""
    x, y = x.diff(), y.diff()
    rows = []
    for lag in range(-max_lag, max_lag + 1):
        d = pd.concat([x, y.shift(-lag)], axis=1).dropna()
        if len(d) < 8:
            continue
        r, p = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
        rows.append({"lag": lag, "spearman_r": r, "p_value": p, "n": len(d)})
    return pd.DataFrame(rows)


def run_external(cfg: Config, csv: str, date_col: str, value_cols: list[str], freq: str = "W",
                 discourse_metric: str = "posts", topic_group: str | None = None, max_lag: int = 8) -> dict:
    ext = pd.read_csv(csv, parse_dates=[date_col]).set_index(date_col).sort_index()
    daily = pd.read_csv(cfg.path("results", "temporal", "daily_series.csv"), parse_dates=["day"]).set_index("day")
    y = daily[discourse_metric] if topic_group is None else daily["posts"] * daily[f"topic_{topic_group}"].fillna(0)
    y = y.resample(freq).sum()
    out = cfg.path("results", "external", mkdir=True)
    res = {}
    for col in value_cols:
        x = ext[col].resample(freq).mean()
        xc = lagged_xcorr(x, y, max_lag)
        write_csv(xc, out / f"xcorr_{col}_{discourse_metric}{'_' + topic_group if topic_group else ''}.csv")
        best = xc.iloc[xc["spearman_r"].abs().argmax()] if len(xc) else None
        res[col] = {"best_lag": int(best["lag"]) if best is not None else None,
                    "best_r": float(best["spearman_r"]) if best is not None else np.nan,
                    "n_lags_tested": len(xc), "note": "exploratory; correct for multiple lags"}
    write_json(out / "external_summary.json", res)
    return res
