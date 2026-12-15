# Forecasting next-season wOBA with spray direction

## Results

Spray tendencies repeated, but neither spray feature improved next-season wOBA forecasts in the 2026 holdout. The development cohort contained 223 hitters and the holdout contained 229.

| Prior-season baseline | Added feature | Baseline RMSE | Augmented RMSE | Change in RMSE | 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Savant xwOBA | Direction shares | .02804 | .02880 | +.00076 | +.00016 to +.00139 |
| Savant xwOBA | Spray xwOBA adjustment | .02804 | .02817 | +.00013 | −.00018 to +.00043 |
| In-house xwOBA | Direction shares | .02821 | .02896 | +.00075 | +.00016 to +.00134 |
| In-house xwOBA | Spray xwOBA adjustment | .02821 | .02832 | +.00011 | −.00017 to +.00039 |

Airborne pull and opposite-field shares had 2024–25 rank correlations of .64 and .61. For the below-zero launch-angle band, the correlations were .51 and .48. The spray xwOBA adjustment had a rank correlation of .38. In the primary forecast, adding direction shares increased error by about 0.8 wOBA points. The smaller changes from adding the spray adjustment had intervals spanning zero.

As a secondary check, the 2025 spray xwOBA adjustment had a .16 rank correlation with the gap between 2026 observed wOBA and 2026 Savant xwOBA. The direction of that association was consistent with the hypothesis, while the direct forecast comparison showed no improvement.

Among 309 eligible 2025 hitters with available spray profiles, our two-input xwOBA had a .989 Pearson correlation with Savant xwOBA. The mean absolute difference was .0060, and the in-house estimate averaged .0049 higher.

## Study design

The target is next-season observed wOBA from the [Baseball Savant Expected Statistics leaderboard](https://baseballsavant.mlb.com/leaderboard/expected_statistics). Every forecast uses the preceding season's information. The development pair uses 2024 features and 2025 outcomes. The holdout uses 2025 features and 2026 outcomes. The in-house contact models themselves train one year before their feature season, using 2023 contacts for 2024 estimates and 2024 contacts for 2025 estimates.

For each baseline, fit a ridge regression on prior xwOBA and log prior PA. Give the same model either four prior-season direction shares or one prior-season difference between spray-adjusted and baseline xwOBA. Fit scaling and coefficients on the development pair. The regression penalty is fixed at 10 for all specifications.

The four direction shares are pull and opposite-field rates for contacts below 0° launch angle and for contacts from 15° to under 40°. Pull means more than 15° toward the hitter's pull side and opposite field means more than 15° toward the other side. Center is the remaining share. Each sample requires at least 250 Savant PA in both seasons and at least 25 eligible contacts in each launch-angle band in the feature season. All forecast comparisons use the same hitters within each split and weight each hitter equally.

The primary comparison adds direction shares to Savant xwOBA. The in-house comparisons and the spray-adjustment comparisons provide additional checks. RMSE differences are augmented minus baseline. Intervals resample held-out hitters in pairs and capture uncertainty within this holdout season. Repeatability uses the development cohort with qualifying spray profiles in both 2024 and 2025, and measures Spearman rank correlation.

The forecast applies to hitters with substantial playing time in consecutive seasons. It evaluates one future season and two ways of summarizing past spray. The earlier contact benchmark uses the plotted coordinates of each batted ball it scores. Those coordinates can contain information about what happened after contact. The forecast uses only prior-season coordinates, so its result addresses whether those profiles add value for forecasting player production.

## Reproduce

Follow the [2024–25 snapshot instructions](README.md#reproduce-the-experiment) first. Prepare a separate input directory so the 2023 training data can stay separate from the original experiment.

```python
from pathlib import Path
import shutil
import pandas as pd
from download import FIELDS

inputs = Path("data/forecast-input")
inputs.mkdir(parents=True, exist_ok=True)
for path in Path("data/snapshot").glob("*.csv"):
    shutil.copyfile(path, inputs / path.name)
pitches = pd.read_parquet(
    "data/statcast-mirror.parquet", columns=list(FIELDS),
    filters=[("game_year", "==", 2023), ("game_type", "==", "R")],
)
pitches.dropna(subset=["events"]).to_csv(inputs / "2023.csv", index=False)
```

```powershell
.\.venv\Scripts\python.exe forecast.py
```

The script caches season leaderboards under `data/savant/` and writes results to `results/forecast/`. The files contain paired forecast scores and intervals, hitter-level forecasts, repeatability correlations, and the comparison between in-house and Savant xwOBA.
