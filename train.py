#!/usr/bin/env python3
"""
Portfolio Risk Modelling — How robust are covariance estimators across
regime changes?

Research question: for a minimum-variance portfolio, does a shrinkage
covariance estimator (Ledoit-Wolf) hold up better out-of-sample than the
plain sample covariance when the market regime changes?

Design (no look-ahead anywhere):
- Universe: 7 diversified ETFs (SPY, QQQ, EFA, EEM, AGG, GLD, VNQ),
  daily dividend/split-adjusted closes from Yahoo Finance via yfinance,
  2019-01-02 to 2026-11-30 (1,989 trading days).
- Walk-forward: at each monthly rebalance, estimate the covariance on the
  trailing 252 trading days only; apply the resulting weights to the NEXT
  21 trading days, which the estimator has never seen.
- Strategies (all long-only, fully invested):
    1. sample   — minimum-variance on the sample covariance
    2. ledoit-wolf — minimum-variance on the Ledoit-Wolf shrinkage covariance
    3. equal-weight — 1/N baseline; no estimation at all
- Regimes are calendar years. 2019 = pre-COVID calm, 2020 = COVID crash &
  rebound, 2022 = rate-hike bear market; the other years are labelled by
  year only, with their realised volatility reported instead of a narrative.
- Metrics are computed ONLY on out-of-sample (holding-window) returns.

Run:  python3 train.py            (reuses data/prices.csv if present)
       python3 train.py --refresh (re-downloads from Yahoo Finance)
Outputs: data/prices.csv, results/metrics.json, results/per_regime.csv,
         results/run_log.txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "prices.csv"
RESULTS = ROOT / "results"

TICKERS = ["SPY", "QQQ", "EFA", "EEM", "AGG", "GLD", "VNQ"]
ASSET_NAMES = {
    "SPY": "S&P 500 (US large cap)",
    "QQQ": "Nasdaq-100",
    "EFA": "Developed markets ex-US",
    "EEM": "Emerging markets",
    "AGG": "US aggregate bonds",
    "GLD": "Gold",
    "VNQ": "US REITs",
}
START = "2019-01-01"
END = "2026-12-01"  # exclusive; last trading day fetched is 2026-11-30
EST_WINDOW = 252   # trading days in each estimation window
HOLD_DAYS = 21     # trading days each portfolio is held out-of-sample
RF = 0.0           # risk-free rate assumed 0 for Sharpe (stated, not hidden)

REGIME_LABELS = {
    2019: "2019 — pre-COVID calm",
    2020: "2020 — COVID crash & rebound",
    2021: "2021",
    2022: "2022 — rate-hike bear market",
    2023: "2023",
    2024: "2024",
    2025: "2025",
    2026: "2026 (to 30 Nov)",
}


def log(msg):
    print(msg, flush=True)


def download_prices():
    import yfinance as yf

    log(f"Downloading {TICKERS} from Yahoo Finance ({START} to {END}) ...")
    df = yf.download(TICKERS, start=START, end=END, auto_adjust=True,
                     progress=False)
    closes = df["Close"].copy()
    closes.columns = [str(c) for c in closes.columns]
    closes = closes[TICKERS]
    closes.index = pd.to_datetime(closes.index)
    closes.index.name = "Date"
    if closes.isna().any().any():
        raise SystemExit(f"Download has missing values:\n{closes.isna().sum()}")
    closes.to_csv(DATA_PATH)
    log(f"Saved {closes.shape[0]} rows x {closes.shape[1]} cols to {DATA_PATH}")
    return closes


def min_var_weights(cov):
    """Long-only, fully-invested minimum-variance weights (SLSQP)."""
    n = cov.shape[0]
    w0 = np.full(n, 1.0 / n)

    def obj(w):
        return float(w @ cov @ w)

    def grad(w):
        return 2.0 * cov @ w

    res = minimize(obj, w0, jac=grad, method="SLSQP",
                   bounds=[(0.0, 1.0)] * n,
                   constraints=[{"type": "eq",
                                 "fun": lambda w: np.sum(w) - 1.0,
                                 "jac": lambda w: np.ones(n)}],
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise SystemExit(f"Min-variance optimisation failed: {res.message}")
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def max_drawdown(equity):
    """Max peak-to-trough drawdown of an equity curve (as a positive number)."""
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    return float(-dd.min())


def summarise(daily_rets):
    """Annualised metrics for a series of out-of-sample daily returns."""
    r = np.asarray(daily_rets, dtype=float)
    n = len(r)
    ann_ret = float(np.mean(r) * 252)
    ann_vol = float(np.std(r, ddof=1) * np.sqrt(252))
    sharpe = float((ann_ret - RF) / ann_vol) if ann_vol > 0 else float("nan")
    equity = np.cumprod(1.0 + r)
    var95 = float(np.percentile(r, 5))
    cvar95 = float(np.mean(r[r <= var95])) if (r <= var95).any() else float("nan")
    return {
        "n_days": int(n),
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe_rf0": sharpe,
        "max_drawdown": max_drawdown(equity),
        "var95_daily": var95,
        "cvar95_daily": cvar95,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true",
                    help="re-download prices instead of reusing data/prices.csv")
    args = ap.parse_args()

    if args.refresh or not DATA_PATH.exists():
        prices = download_prices()
    else:
        prices = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
        prices = prices[TICKERS]
        log(f"Loaded cached {prices.shape[0]} rows from {DATA_PATH}")

    log(f"Price range: {prices.index[0].date()} to {prices.index[-1].date()}, "
        f"{len(prices)} trading days, {len(TICKERS)} assets")
    log(f"Total return (price, div/split-adjusted) "
        f"{prices.index[0].date()} -> {prices.index[-1].date()}:")
    for t in TICKERS:
        tr = float(prices[t].iloc[-1] / prices[t].iloc[0] - 1.0)
        log(f"  {t:4s} {ASSET_NAMES[t]:28s} {tr:+.1%}")

    rets = np.log(prices / prices.shift(1)).dropna()  # daily log returns
    dates = rets.index
    R = rets.values
    n_obs, n_assets = R.shape
    log(f"Daily log returns: {n_obs} rows")

    strategies = ["sample", "ledoit-wolf", "equal-weight"]
    # Per-rebalance records
    records = []          # one row per rebalance per strategy
    oos = {s: [] for s in strategies}   # list of (date, daily_ret) per strategy
    weights_hist = {s: [] for s in strategies}
    frob_err = {s: [] for s in strategies}  # (date, rel Frobenius error)

    first = EST_WINDOW
    rebalance_idx = list(range(first, n_obs - HOLD_DAYS + 1, HOLD_DAYS))
    log(f"Rebalances: {len(rebalance_idx)} (first {dates[first].date()}, "
        f"last {dates[rebalance_idx[-1]].date()})")

    prev_w = {s: None for s in strategies}
    for i in rebalance_idx:
        window = R[i - EST_WINDOW:i]              # estimation window only
        holding = R[i:i + HOLD_DAYS]              # unseen holding window
        hold_dates = dates[i:i + HOLD_DAYS]
        cov_sample = np.cov(window, rowvar=False)
        cov_lw = LedoitWolf().fit(window).covariance_
        realised = np.cov(holding, rowvar=False)

        covs = {"sample": cov_sample, "ledoit-wolf": cov_lw}
        for s in strategies:
            if s == "equal-weight":
                w = np.full(n_assets, 1.0 / n_assets)
                cov_used = None
            else:
                cov_used = covs[s]
                w = min_var_weights(cov_used)
            port_rets = holding @ w
            for d, r in zip(hold_dates, port_rets):
                oos[s].append((d, float(r)))
            weights_hist[s].append(w)
            if cov_used is not None:
                rel_err = float(np.linalg.norm(cov_used - realised, "fro")
                                / np.linalg.norm(realised, "fro"))
                frob_err[s].append((hold_dates[0], rel_err))
            if prev_w[s] is not None:
                turnover = float(np.sum(np.abs(w - prev_w[s])))
            else:
                turnover = float("nan")
            prev_w[s] = w
            records.append({
                "rebalance_date": dates[i].date().isoformat(),
                "strategy": s,
                "turnover": turnover,
                "max_weight": float(w.max()),
                "eff_n_bets": float(1.0 / np.sum(w ** 2)),
                "weights": {t: float(x) for t, x in zip(TICKERS, w)},
            })

    # ---- overall out-of-sample metrics ----
    overall = {}
    for s in strategies:
        oos_df = pd.DataFrame(oos[s], columns=["date", "ret"]).set_index("date")
        m = summarise(oos_df["ret"].values)
        fe = [e for _, e in frob_err[s]] if frob_err[s] else [float("nan")]
        to = [r["turnover"] for r in records
              if r["strategy"] == s and not np.isnan(r["turnover"])]
        enb = [r["eff_n_bets"] for r in records if r["strategy"] == s]
        mw = [r["max_weight"] for r in records if r["strategy"] == s]
        m["mean_rel_frobenius_error"] = float(np.mean(fe))
        m["mean_turnover_per_rebalance"] = float(np.mean(to))
        m["mean_effective_n_bets"] = float(np.mean(enb))
        m["mean_max_weight"] = float(np.mean(mw))
        overall[s] = m
        log(f"\n[{s}] OOS {m['n_days']} days: ann ret {m['ann_return']:+.2%}, "
            f"ann vol {m['ann_vol']:.2%}, Sharpe(rf=0) {m['sharpe_rf0']:.2f}, "
            f"max DD {m['max_drawdown']:.2%}, VaR95 {m['var95_daily']:.2%}, "
            f"Frob err {m['mean_rel_frobenius_error']:.3f}, "
            f"turnover {m['mean_turnover_per_rebalance']:.3f}")

    # ---- per-regime metrics (calendar year of each OOS day) ----
    per_regime_rows = []
    years = sorted({d.year for d, _ in oos["sample"]})
    for y in years:
        row = {"year": y, "regime": REGIME_LABELS.get(y, str(y))}
        for s in strategies:
            sub = [r for d, r in oos[s] if d.year == y]
            m = summarise(sub)
            fe_y = [e for d, e in frob_err[s] if d.year == y]
            m["mean_rel_frobenius_error"] = (
                float(np.mean(fe_y)) if fe_y else float("nan"))
            row[s] = m
            per_regime_rows.append({"year": y, "strategy": s, **m})
        log(f"\nRegime {REGIME_LABELS.get(y, y)}:")
        for s in strategies:
            m = row[s]
            log(f"  {s:12s} n={m['n_days']:3d} ret {m['ann_return']:+.2%} "
                f"vol {m['ann_vol']:.2%} Sharpe {m['sharpe_rf0']:+.2f} "
                f"maxDD {m['max_drawdown']:.2%} VaR95 {m['var95_daily']:.2%} "
                f"Frob {m['mean_rel_frobenius_error']:.3f}")

    # ---- SPY realised vol per year (regime context, measured not asserted) ----
    spy_rets = rets["SPY"]
    spy_vol = {}
    for y in years:
        sub = spy_rets[spy_rets.index.year == y]
        spy_vol[y] = float(np.std(sub, ddof=1) * np.sqrt(252))
    log(f"\nSPY realised annualised vol by year: "
        + ", ".join(f"{y}: {v:.1%}" for y, v in spy_vol.items()))

    # ---- mean weights per strategy (full walk-forward) ----
    mean_weights = {}
    for s in strategies:
        W = np.array(weights_hist[s])
        mean_weights[s] = {t: float(x) for t, x in zip(TICKERS, W.mean(axis=0))}
        log(f"Mean weights [{s}]: " +
            ", ".join(f"{t} {mean_weights[s][t]:.2f}" for t in TICKERS))

    # ---- save results ----
    RESULTS.mkdir(parents=True, exist_ok=True)
    metrics = {
        "research_question": "How robust are covariance estimators across "
                             "regime changes?",
        "universe": {t: ASSET_NAMES[t] for t in TICKERS},
        "data": {
            "source": "Yahoo Finance via yfinance (free, no key)",
            "adjusted": "split- and dividend-adjusted closes (auto_adjust=True)",
            "start": str(prices.index[0].date()),
            "end": str(prices.index[-1].date()),
            "n_trading_days": int(len(prices)),
            "tickers": TICKERS,
        },
        "protocol": {
            "estimation_window_days": EST_WINDOW,
            "holding_days": HOLD_DAYS,
            "n_rebalances": len(rebalance_idx),
            "first_rebalance": str(dates[rebalance_idx[0]].date()),
            "last_rebalance": str(dates[rebalance_idx[-1]].date()),
            "constraints": "long-only, fully invested (weights sum to 1)",
            "risk_free_rate_for_sharpe": RF,
            "note": "All metrics are out-of-sample: weights are computed "
                    "only on the trailing 252 days and applied to the next "
                    "21 unseen days.",
        },
        "overall": overall,
        "per_regime": per_regime_rows,
        "spy_realised_vol_by_year": {str(y): v for y, v in spy_vol.items()},
        "mean_weights": mean_weights,
    }
    with open(RESULTS / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    log(f"\nSaved {RESULTS / 'metrics.json'}")

    # flat per-regime table for easy reading
    rows = []
    for r in per_regime_rows:
        rows.append({
            "year": r["year"], "strategy": r["strategy"],
            "n_days": r["n_days"],
            "ann_return_pct": round(r["ann_return"] * 100, 2),
            "ann_vol_pct": round(r["ann_vol"] * 100, 2),
            "sharpe_rf0": round(r["sharpe_rf0"], 2),
            "max_drawdown_pct": round(r["max_drawdown"] * 100, 2),
            "var95_daily_pct": round(r["var95_daily"] * 100, 2),
            "cvar95_daily_pct": round(r["cvar95_daily"] * 100, 2),
            "mean_rel_frobenius_error": round(r["mean_rel_frobenius_error"], 3),
        })
    pd.DataFrame(rows).to_csv(RESULTS / "per_regime.csv", index=False)
    log(f"Saved {RESULTS / 'per_regime.csv'}")

    # headline numbers for the README / CV bullet
    lw, sm, ew = overall["ledoit-wolf"], overall["sample"], overall["equal-weight"]
    log("\nHEADLINE (overall, out-of-sample):")
    log(f"  ann vol — sample {sm['ann_vol']:.2%}, ledoit-wolf {lw['ann_vol']:.2%}, "
        f"equal-weight {ew['ann_vol']:.2%}")
    log(f"  max DD  — sample {sm['max_drawdown']:.2%}, ledoit-wolf "
        f"{lw['max_drawdown']:.2%}, equal-weight {ew['max_drawdown']:.2%}")
    log(f"  Frobenius err — sample {sm['mean_rel_frobenius_error']:.3f}, "
        f"ledoit-wolf {lw['mean_rel_frobenius_error']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
