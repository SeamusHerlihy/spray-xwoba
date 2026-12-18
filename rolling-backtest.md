# Does spray direction improve next-season wOBA forecasts?

Across seven held-out seasons, adding past spray direction to the Savant-based forecast did not yield a consistent improvement. The backtest covered 1,612 hitter-seasons from 590 hitters. Pooled RMSE was .03092 for the Savant baseline, .03104 with the direction shares, and .03094 with the spray xwOBA adjustment.

![Changes in Savant forecast RMSE by target year, with paired bootstrap intervals](figures/rolling-backtest.svg)

| Target year | Hitters | Savant baseline RMSE | Direction shares Δ RMSE (points) | Spray adjustment Δ RMSE (points) |
| --- | ---: | ---: | ---: | ---: |
| 2018 | 246 | .03196 | +0.095 | −0.092 |
| 2019 | 221 | .03229 | +0.037 | +0.037 |
| 2022 | 226 | .03315 | −0.465 | +0.171 |
| 2023 | 228 | .02956 | +0.401 | +0.009 |
| 2024 | 239 | .03298 | +0.407 | +0.005 |
| 2025 | 223 | .02763 | +0.076 | +0.010 |
| 2026 | 229 | .02816 | +0.332 | −0.001 |
| **Pooled** | **1,612 hitter-seasons** | **.03092** | **+0.123** | **+0.020** |

Negative changes favor adding spray. The primary pooled change was **+0.123 wOBA points** (95% interval −0.022 to +0.276). Direction shares helped in 2022 and increased RMSE in the other six years. The spray xwOBA adjustment had a pooled change of +0.020 points (−0.033 to +0.072). Using the in-house xwOBA baseline, the pooled changes were +0.180 points (+0.038 to +0.334) for direction shares and +0.022 points (−0.015 to +0.059) for the adjustment.

For the Savant baseline, adding direction shares changed pooled RMSE by −0.109 points before the 2023 shift restrictions (−0.325 to +0.103), +0.401 in the transition pair (−0.086 to +0.909), and +0.283 in pairs entirely under the new rules (+0.100 to +0.484).

The earlier contact model benefited from knowing each ball's plotted direction. This backtest asks whether a hitter's prior spray profile adds to a forecast available before the following season. The findings apply to these spray summaries, this forecast specification, and hitters who received substantial playing time in consecutive seasons. The backtest uses retrospectively downloaded Savant leaderboards and includes the previously inspected 2026 season. Its 2026 model uses all earlier eligible pairs, while the original 2026 analysis used a single development pair. A fresh season would provide a prospective test of any revised specification.

## Design

The primary comparison adds four prior-season spray shares to a forecast built from Savant xwOBA and log plate appearances. The shares describe pull and opposite-field contact for balls launched below 0° and from 15° to under 40°. The secondary comparison adds the difference between our spray and two-input xwOBA estimates. We also repeat both comparisons with our two-input xwOBA as the base feature. The [original forecast study](forecast-study.md) describes the eligibility thresholds, contact models, and fixed regression settings.

The first training pair uses 2016 predictors and 2017 outcomes. Each test forecasts observed wOBA from the immediately preceding season and fits its ridge regression and feature scaling using all eligible pairs with earlier outcome years. The shortened 2020 season is excluded from the season-level pairs, so the backtest skips 2020 and 2021 targets. The 2021 contact models use 2020 batted balls to estimate the 2021 in-house xwOBA features. Each forecast comparison uses the same players, with at least 250 Savant PA in both seasons and 25 tracked contacts per spray band in the predictor season.

Annual RMSE weights hitters equally. Pooled RMSE weights hitter-seasons equally. The annual intervals bootstrap paired hitters. The pooled intervals resample all evaluated seasons of each selected hitter together, conditional on the evaluated years. One wOBA point equals .001 on the wOBA scale.

The 2023 target pairs 2022 predictors with outcomes under the new shift restrictions. The other rule-era summaries use pairs wholly before or after the restrictions took effect. The rule-era comparison describes performance across periods that also differ in other ways. [MLB defensive shift limits](https://www.mlb.com/glossary/rules/defensive-shift-limits)

## Reproduce

Follow the [README snapshot instructions](README.md#reproduce-the-experiment) to prepare `data/statcast-mirror.parquet` and `data/snapshot/`. The script reads earlier seasons directly from the pinned Parquet snapshot, which requires PyArrow. Savant's published batter-season leaderboards provide official xwOBA and observed wOBA. The in-house models use FanGraphs' season-specific weights. [Baseball Savant leaderboards](https://baseballsavant.mlb.com/leaderboard/expected_statistics) · [FanGraphs seasonal weights](https://www.fangraphs.com/tools/guts?type=cn)

```powershell
.\.venv\Scripts\python.exe backtest.py
```

To regenerate the presentation figure, install `matplotlib==3.10.8` and pass `--figure figures/rolling-backtest.svg`. The analysis writes annual scores, pooled scores, individual predictions, and contact-input game coverage under `results/backtest/`.
