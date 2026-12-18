# Spray xwOBA

**Does knowing where a ball was hit improve estimates of its offensive value?**

Spray xwOBA is an independent expected weighted on-base average model built from public Statcast data. It compares an exit-velocity and launch-angle baseline with a model that adds a batter-relative spray angle. Both models predict the same five outcomes and are evaluated on the same contacts in a later season.

Prior work has examined how spray direction relates to the gap between wOBA and xwOBA. This project estimates the incremental value of the spray feature with matched models and a chronological holdout, then shows how the feature changes batter-season estimates. [FanGraphs research on spray angle and xwOBA](https://fantasy.fangraphs.com/quantifying-the-benefit-of-spray-angle-to-xwoba/)

## 2025 holdout results

The models trained on 122,136 contacts from 2024 and were evaluated on 121,051 contacts with usable spray coordinates from all 2,430 regular-season games in 2025. The hitter leaderboard includes 309 batters with at least 250 wOBA-eligible plate appearances. Twenty plate appearances with conflicting outcomes were excluded. [Regular-season game totals](https://www.thebaseballcube.com/content/box_main/)

| Contact metric | EV + launch angle | With spray angle | Savant contact estimate |
| --- | ---: | ---: | ---: |
| Multiclass log loss | 0.567 | 0.455 | — |
| Weighted contact-value RMSE | 0.430 | 0.372 | 0.430 |

Adding the spray proxy reduced log loss by about **20%**. The paired game-bootstrap 95% interval for spray minus baseline log loss was **−0.115 to −0.109**. The largest absolute log-loss improvement came on balls launched from 15° to under 30°. The Savant benchmark uses its exported expected contact value and the same contacts with a published estimate.

## Does spray help forecast next-season wOBA?

Across seven target seasons, the [rolling backtest](rolling-backtest.md) found that adding direction shares increased pooled Savant-based forecast RMSE by 0.123 wOBA points. Adding the spray xwOBA adjustment changed it by +0.020 points. Both pooled intervals spanned zero.

In the [season-ahead study](forecast-study.md), hitters' spray tendencies repeated from 2024 to 2025, but adding them to Savant xwOBA increased 2026 forecast RMSE from .02804 to .02880. Adding the prior-season spray xwOBA adjustment yielded an RMSE of .02817, with an interval for the change that spanned zero.

## Reproduce the experiment

Use Python 3.11–3.14 on a platform with wheels for the dependencies. The default experiment uses the 2024 regular season for training and the 2025 regular season for evaluation.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download.py 2024-03-20 2024-09-30
.\.venv\Scripts\python.exe download.py 2025-03-18 2025-09-28
.\.venv\Scripts\python.exe analyze.py --test-year 2025 --min-pa 250
```

On macOS or Linux, use `python3 -m venv .venv` and replace the virtual environment executable above with `.venv/bin/python`. The downloader caches weekly files. If the CSV endpoint is unavailable, export regular-season **pitch-level** CSVs from Baseball Savant in weekly date ranges and put them in `data/`. Include all outcomes so walks, strikeouts, and HBP are available for the leaderboard. The input schema is listed in [download.py](download.py).

The reported run used a [pinned Statcast snapshot](https://huggingface.co/datasets/Jensen-holm/statcast-era-pitches/tree/dd622b2/data), direct Baseball Savant exports for September 23–28, 2025, and one suspended Guardians–Twins game missing from the snapshot. To reproduce that input, save the snapshot as `data/statcast-mirror.parquet`, install `pyarrow==23.0.0` in the virtual environment, and run this Python snippet from the project directory.

```python
from pathlib import Path
import pandas as pd
from download import FIELDS

snapshot = Path("data/snapshot")
snapshot.mkdir(parents=True, exist_ok=True)
pitches = pd.read_parquet(
    "data/statcast-mirror.parquet", columns=list(FIELDS),
    filters=[("game_year", "in", [2024, 2025]), ("game_type", "==", "R")],
)
pitches.dropna(subset=["events"]).to_csv(snapshot / "statcast_2024_2025.csv", index=False)
```

```powershell
.\.venv\Scripts\python.exe download.py 2025-09-23 2025-09-28 --data data/snapshot
.\.venv\Scripts\python.exe download.py 2025-05-19 2025-05-21 --data data/suspended
Import-Csv data/suspended/2025-05-19_2025-05-21.csv |
    Where-Object game_pk -eq 777861 |
    Export-Csv data/snapshot/777861.csv -NoTypeInformation -Encoding utf8
.\.venv\Scripts\python.exe analyze.py --data data/snapshot
```

| Output | Contents |
| --- | --- |
| `results/metrics.csv` | Multiclass log loss, weighted contact-value RMSE, paired 95% game-bootstrap interval for the log-loss difference, and a matched subset comparison with Savant's exported contact estimate |
| `results/coverage.csv` | Counts with exit velocity and launch angle, and counts with a usable spray feature, by actual hit outcome |
| `results/by_launch_angle.csv` | Descriptive comparison across four launch-angle bands |
| `results/leaderboard.csv` | Observed wOBA and both expected rates by MLB batter ID, with the change in expected rate and spray coverage |

## How it works

1. Convert Savant chart coordinates to field angle with `degrees(atan2(hc_x - 125.42, 198.27 - hc_y))`. Flip the sign for right-handed hitters so positive means pull for either batting side. Missing coordinates, points at or behind the chart's home-plate line, and unknown batting sides have no usable spray angle. [Statcast data reference](https://beanumber.github.io/abdwr3e/C_statcast.html)
2. Fit two histogram gradient boosting classifiers with matching settings. The baseline uses exit velocity and launch angle. The spray model adds the pull-side angle. The targets are single, double, triple, home run, and non-hit. Training and evaluation for the head-to-head comparison use the same complete-contact samples for both models. Train on earlier seasons and evaluate on the chosen holdout. When multiple eligible outcomes disagree for the same plate appearance, exclude it and report the count.
3. Multiply the predicted hit probabilities by the evaluation season's wOBA weights and sum them. For each batter, average these values across wOBA-eligible plate appearances, using actual weights for unintentional walks and hit-by-pitches, and zero for strikeouts. The denominator includes at-bats, unintentional walks, hit-by-pitches, and sacrifice flies. For contact without spray, use the baseline. When exit velocity or launch angle is missing, use the same training-set average contact value for both models. [FanGraphs wOBA definition](https://library.fangraphs.com/offense/woba/) · [Seasonal weights](https://www.fangraphs.com/tools/guts?type=cn)

## Interpretation

The public chart coordinates are a **proxy for spray direction**. The plotted location can reflect where a defender picked up the ball or where the ball landed. Holding out a season tests whether that information generalizes across seasons, and post-contact information can still improve scores on the holdout. A claim about prediction at the instant of contact would require an independently measured launch direction. Outcome-specific coverage also matters because the head-to-head results describe contacts with usable spray data. [Historical description of plotted locations](https://tht.fangraphs.com/research-notebook-new-format-for-statcast-data-export-at-baseball-savant/)

MLB's public methodology includes Sprint Speed on some contacts. This baseline uses two inputs and independently estimates the hit probabilities. The matched Savant comparison uses the exported contact estimate and the same FanGraphs-weighted realized target for all three estimates. Differences in underlying weights and estimation methods can affect that comparison. [MLB xwOBA glossary](https://www.mlb.com/glossary/statcast/expected-woba) · [Savant CSV fields](https://baseballsavant.mlb.com/csv-docs)
