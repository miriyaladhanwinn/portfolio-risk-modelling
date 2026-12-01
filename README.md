# Portfolio Risk Modelling — How robust are covariance estimators across regime changes?

**Research question:** for a minimum-variance portfolio, does a shrinkage
covariance estimator (Ledoit-Wolf) hold up better out-of-sample than the
plain sample covariance when the market regime changes?

This is portfolio project 3 of 3 from the DeepThinksFinance *Google Student
Researcher 2027 · India* application guide. It is not a Google project and
implies no placement.

## Dataset

- **7 diversified ETFs**, daily closes from **Yahoo Finance via yfinance**
  (free, no key): SPY (S&P 500), QQQ (Nasdaq-100), EFA (developed markets
  ex-US), EEM (emerging markets), AGG (US aggregate bonds), GLD (gold),
  VNQ (US REITs).
- **Prices are split- and dividend-adjusted** (`auto_adjust=True`).
- **Range:** 2019-01-02 to 2026-11-30 — 1,989 trading days, **zero missing
  values**. Total return over the full window: SPY +228.3%, QQQ +345.5%,
  EFA +114.9%, EEM +80.3%, AGG +13.8%, GLD +173.8%, VNQ +74.4%.
- **Raw data saved:** `data/prices.csv` (re-download with
  `python3 train.py --refresh`).

## Method — walk-forward, no look-ahead

At each of **82 monthly rebalances** (first 2020-01-03, last 2026-10-12):

1. Estimate the covariance on the **trailing 252 trading days only**.
2. Compute minimum-variance weights (long-only, fully invested, SLSQP).
3. Apply those weights to the **next 21 trading days**, which the estimator
   has never seen. All metrics below are computed **only** on these
   out-of-sample holding-window returns.

Three strategies:

| Strategy | Covariance | Portfolio |
|---|---|---|
| `sample` | Sample covariance | Minimum-variance |
| `ledoit-wolf` | Ledoit-Wolf shrinkage covariance (scikit-learn) | Minimum-variance |
| `equal-weight` | None — no estimation at all | 1/N baseline |

Regimes are calendar years. 2019 is estimation history only: the first
rebalance needs a full 252-day window, so the out-of-sample period is
**Jan 2020 – Nov 2026 (1,722 trading days)** and there is no 2019
out-of-sample result. 2020 is labelled "COVID crash & rebound" and 2022
"rate-hike bear market"; other years are labelled by year only, with their
measured SPY volatility reported instead of a narrative. Sharpe ratios use
a risk-free rate of 0 (stated, not hidden).

The estimator itself is scored directly, not just through the portfolio:
**relative Frobenius error** = ||Σ̂ − Σ_realised||_F / ||Σ_realised||_F,
where Σ_realised is the sample covariance of the (unseen) holding window.

## Results — overall (out-of-sample, 1,722 days)

| Strategy | Ann. return | **Ann. vol** | Sharpe (rf=0) | Max drawdown | 95% VaR (daily) | 95% CVaR (daily) | Mean rel. Frobenius error | Mean turnover / rebalance |
|---|---|---|---|---|---|---|---|---|
| sample | +1.54% | **6.38%** | 0.24 | 20.08% | −0.59% | −0.92% | 1.209 | 0.043 |
| ledoit-wolf | +2.97% | **6.79%** | 0.44 | 20.88% | −0.63% | −0.98% | **1.146** | 0.061 |
| equal-weight | +9.36% | 15.19% | 0.62 | 27.07% | −1.35% | −2.25% | — | 0.000 |

## Results — per regime (out-of-sample)

| Year | Strategy | Ann. return | Ann. vol | Sharpe | Max DD | 95% VaR | Mean rel. Frob. error |
|---|---|---|---|---|---|---|---|
| 2020 — COVID crash & rebound | sample | +6.34% | 8.97% | +0.71 | 11.28% | −0.43% | 2.358 |
| 2020 | ledoit-wolf | +8.89% | 10.05% | +0.88 | 11.93% | −0.60% | 2.193 |
| 2020 | equal-weight | +14.08% | 24.91% | +0.57 | 27.07% | −2.02% | — |
| 2021 | sample | −1.81% | 3.50% | −0.52 | 3.98% | −0.39% | 1.586 |
| 2021 | ledoit-wolf | −1.69% | 3.74% | −0.45 | 4.80% | −0.44% | 1.498 |
| 2021 | equal-weight | +12.09% | 9.92% | +1.22 | 5.51% | −0.98% | — |
| 2022 — rate-hike bear | sample | −15.01% | 8.05% | −1.87 | 17.70% | −0.87% | 0.564 |
| 2022 | ledoit-wolf | −15.16% | 8.16% | −1.86 | 18.12% | −0.89% | 0.565 |
| 2022 | equal-weight | −20.54% | 17.68% | −1.16 | 26.11% | −1.80% | — |
| 2023 | sample | +6.59% | 7.33% | +0.90 | 7.07% | −0.72% | 1.223 |
| 2023 | ledoit-wolf | +7.00% | 7.32% | +0.96 | 6.80% | −0.70% | 1.183 |
| 2023 | equal-weight | +17.43% | 10.61% | +1.64 | 9.18% | −1.02% | — |
| 2024 | sample | +5.91% | 5.41% | +1.09 | 2.67% | −0.53% | 0.627 |
| 2024 | ledoit-wolf | +6.89% | 5.50% | +1.25 | 2.53% | −0.52% | 0.616 |
| 2024 | equal-weight | +12.05% | 10.06% | +1.20 | 5.57% | −1.01% | — |
| 2025 | sample | +8.15% | 4.63% | +1.76 | 2.35% | −0.39% | 1.392 |
| 2025 | ledoit-wolf | +11.59% | 5.05% | +2.30 | 2.64% | −0.43% | 1.267 |
| 2025 | equal-weight | +21.78% | 12.68% | +1.72 | 11.61% | −1.06% | — |
| 2026 (to 30 Nov) | sample | +0.49% | 4.34% | +0.11 | 4.86% | −0.43% | 0.614 |
| 2026 | ledoit-wolf | +3.32% | 5.34% | +0.62 | 4.41% | −0.55% | 0.611 |
| 2026 | equal-weight | +8.53% | 14.36% | +0.59 | 9.27% | −1.57% | — |

Measured SPY realised annualised volatility by year (regime context, not
a narrative): 2020: 33.6%, 2021: 13.0%, 2022: 24.3%, 2023: 13.1%,
2024: 12.6%, 2025: 19.3%, 2026: 15.5%.

## What the numbers actually say

**1. Shrinkage is the better estimator — but that did not buy lower
volatility.** Ledoit-Wolf's relative Frobenius error is lower than the
sample covariance's in **6 of 7 regimes** (overall 1.146 vs 1.209; e.g.
2020: 2.193 vs 2.358; 2025: 1.267 vs 1.392; 2022 is a tie at 0.56).
Yet its realised portfolio volatility is *higher* overall (6.79% vs
6.38%) and higher in 6 of 7 regimes. The textbook claim "shrinkage →
more stable portfolio" does not hold here — the honest result is a split
verdict, and it is reported as one.

**2. The min-variance portfolios are bond portfolios.** Mean weights over
the walk-forward: sample = **90% AGG**, 4% SPY, 3% GLD, ~0% everything
else; Ledoit-Wolf = **82% AGG**, 6% SPY, 7% GLD. Effective number of bets
is 1.24 (sample) and 1.47 (Ledoit-Wolf) out of 7 assets. The estimator
choice is second-order next to the AGG allocation, which is what actually
sets the risk. Ledoit-Wolf diversifies slightly more, which is why it
earns more (+2.97% vs +1.54% annualised, Sharpe 0.44 vs 0.24) at slightly
higher volatility.

**3. Minimum-variance cuts risk a lot, and costs return.** Against
equal-weight, both min-var portfolios roughly halve volatility (6.4–6.8%
vs 15.19%), cut max drawdown (20–21% vs 27.07%) and halve the 95% VaR
(−0.6% vs −1.35% daily) — but give up most of the return (+1.5–3.0% vs
+9.36% annualised) and score a *lower* Sharpe (0.24/0.44 vs 0.62).
Minimum-variance minimises variance; it does not maximise Sharpe, and the
results are exactly what that objective implies.

**4. The 2022 regime broke the bond hedge.** In the rate-hike bear market
both min-var portfolios lost about **−15%** (−15.01% sample, −15.16%
Ledoit-Wolf) with ~18% max drawdown, because bonds and equities fell
together. Equal-weight lost more (−20.54%), so min-var still helped
relatively — but in absolute terms the "safe" asset was not safe, and no
covariance estimator can fix a regime where every asset in the universe
falls at once.

**5. Estimation error explodes exactly when it matters most.** Relative
Frobenius error is worst in the 2020 COVID regime (2.36 sample / 2.19
Ledoit-Wolf) — the estimator is least reliable in a crash. Paradoxically,
2022 has the *lowest* estimation error (0.56) and the worst returns:
a well-estimated covariance of a falling market still loses money.

**6. Shrinkage did not stabilise the weights here.** Mean turnover per
rebalance is *higher* for Ledoit-Wolf (0.061) than for the sample
covariance (0.043) — the opposite of the usual intuition, reported
rather than smoothed over.

## Limitations — read before citing this

- **Short history:** one 8-year window, 7 ETFs, out-of-sample only
  2020–2026. One COVID crash and one rate-hike bear market is not a
  representative sample of regimes.
- **Survivorship / selection bias:** the 7 ETFs were chosen because they
  exist for the whole window. Funds that closed, and asset classes with no
  liquid ETF over the full window, are absent by construction.
- **Regimes are calendar years**, a coarse proxy. A volatility-defined
  regime split would be a better design and is left as follow-up work.
- **No transaction costs, no taxes, no slippage.** Monthly rebalancing at
  close prices is assumed free; real implementation would eat into the
  already-thin min-var returns, and turnover (0.043–0.061 per rebalance)
  is the cost that would bite.
- **No risk-free asset in the universe** and Sharpe uses rf = 0; a cash
  allocation would change the portfolios materially.
- **Yahoo Finance data.** Prices are adjusted closes from a free vendor;
  corporate-action handling and any vendor revisions are taken on trust,
  and the download is a snapshot (last trading day 2026-11-30).
- **This is not a trading signal or investment advice.** It is a
  measurement exercise: how two covariance estimators behave out-of-sample
  across regimes.

## Reproduce

```bash
pip install -r requirements.txt
python3 train.py            # reuses data/prices.csv if present
python3 train.py --refresh  # re-downloads from Yahoo Finance
```

Environment the reported numbers were produced in: Python 3.12.3,
pandas 2.1.4, numpy 1.26.4, scikit-learn 1.9.1, scipy 1.11.4,
yfinance 1.8.0. A second run on the cached data reproduced every reported
figure to the second decimal (differences only at floating-point noise,
~1e-13, from the optimiser).

## CV bullet

> Asked how robust covariance estimators are across market regimes; ran a
> walk-forward minimum-variance test on 7 ETFs (Jan 2020–Nov 2026, 82
> monthly rebalances) comparing sample vs Ledoit-Wolf shrinkage covariance
> — shrinkage estimated the covariance more accurately in 6 of 7 regimes
> (mean relative Frobenius error 1.15 vs 1.21; 2022 tied at 0.56) but did
> not lower realised volatility (6.8% vs 6.4% annualised), and both min-var
> portfolios lost ~15% in the 2022 rate-hike bear market when bonds fell
> with equities.
