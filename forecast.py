"""Test whether last season's spray information improves next-season wOBA forecasts."""

import argparse
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze import BASE, SPRAY, WEIGHTS, fit, leaderboard, prepare

SOURCE_YEARS = (2024, 2025)
SAVANT_FIELDS = {
    "player_id": "batter", "year": "season", "pa": "pa",
    "woba": "woba", "est_woba": "savant_xwoba",
}
DIRECTION = ["ground_pull", "ground_oppo", "air_pull", "air_oppo"]


def savant_season(year, cache):
    path = cache / f"{year}.csv"
    if path.exists():
        raw = path.read_bytes()
    else:
        query = urlencode({"type": "batter", "year": year, "min": 1, "csv": "true"})
        url = f"https://baseballsavant.mlb.com/leaderboard/expected_statistics?{query}"
        with urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as response:
            raw = response.read()
    frame = pd.read_csv(BytesIO(raw), usecols=list(SAVANT_FIELDS)).rename(columns=SAVANT_FIELDS)
    if frame.empty or not frame["season"].eq(year).all() or frame["batter"].duplicated().any():
        raise ValueError(f"Invalid Savant batter leaderboard for {year}")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".tmp")
        pending.write_bytes(raw)
        pending.replace(path)
    return frame.set_index("batter")


def profiles(season):
    contacts = season.loc[season["contact"] & season["complete"]]
    bands = {
        "ground": contacts["launch_angle"].lt(0),
        "air": contacts["launch_angle"].between(15, 40, inclusive="left"),
    }
    parts = []
    for band, mask in bands.items():
        subset = contacts.loc[mask, ["batter", "pull_deg"]].assign(
            pull=lambda rows: rows["pull_deg"].gt(15),
            oppo=lambda rows: rows["pull_deg"].lt(-15),
        )
        parts.append(subset.groupby("batter").agg(**{
            f"{band}_n": ("pull_deg", "size"),
            f"{band}_pull": ("pull", "mean"),
            f"{band}_oppo": ("oppo", "mean"),
        }))
    summary = pd.concat(parts, axis=1)
    return summary.loc[summary["ground_n"].ge(25) & summary["air_n"].ge(25)]


def source_features(frame, year):
    source = frame.loc[frame["season"].eq(year)]
    training = frame.loc[frame["season"].eq(year - 1) & frame["contact"]]
    return fit_source(source, training, WEIGHTS[year])


def fit_source(source, training, weights):
    complete = training.loc[training["complete"]]
    with threadpool_limits(limits=4):
        board = leaderboard(
            source, fit(complete, BASE), fit(complete, SPRAY),
            np.array([0, *weights]), training["outcome"].value_counts(
                normalize=True
            ).reindex(range(5), fill_value=0).to_numpy(), 1,
        )
    return board[["baseline_xwoba", "delta"]].join(profiles(source), how="inner")


def cohort(features, source, target, minimum):
    prior = source.loc[source["pa"].ge(minimum), ["pa", "savant_xwoba"]]
    future = target.loc[target["pa"].ge(minimum), ["pa", "woba"]].rename(
        columns={"pa": "future_pa", "woba": "future_woba"},
    )
    rows = features.join(prior, how="inner").join(future, how="inner").dropna()
    rows["log_pa"] = np.log(rows["pa"])
    return rows


def paired_scores(actual, base, alternative):
    errors = np.column_stack([base - actual, alternative - actual])
    squared = errors ** 2
    rmse = np.sqrt(squared.mean(axis=0))
    mae = np.abs(errors).mean(axis=0)
    rng = np.random.default_rng(42)
    sample = rng.integers(len(actual), size=(2000, len(actual)))
    bootstrap = np.sqrt(squared[sample].mean(axis=1))
    low, high = np.quantile(bootstrap[:, 1] - bootstrap[:, 0], [0.025, 0.975])
    return {
        "baseline_rmse": rmse[0], "augmented_rmse": rmse[1],
        "delta_rmse": rmse[1] - rmse[0], "ci95_low": low, "ci95_high": high,
        "baseline_mae": mae[0], "augmented_mae": mae[1],
    }


def compare(training, test):
    if training.empty or test.empty:
        raise ValueError("No hitters meet the forecast eligibility criteria")
    predictions = test[["pa", "future_pa", "future_woba"]].copy()
    results = []
    for baseline in ("savant_xwoba", "baseline_xwoba"):
        common = [baseline, "log_pa"]
        for variant, extra in (("baseline", []), ("direction", DIRECTION), ("delta", ["delta"])):
            features = common + extra
            model = make_pipeline(StandardScaler(), Ridge(alpha=10))
            model.fit(training[features], training["future_woba"])
            predictions[f"{baseline}_{variant}"] = model.predict(test[features])
        for variant in ("direction", "delta"):
            scores = paired_scores(
                test["future_woba"].to_numpy(),
                predictions[f"{baseline}_baseline"].to_numpy(),
                predictions[f"{baseline}_{variant}"].to_numpy(),
            )
            results.append({"baseline": baseline, "addition": variant, **scores})
    return pd.DataFrame(results), predictions


def run(data, cache, output, minimum):
    frame, _ = prepare(data)
    counts = frame.groupby("season")["game_pk"].nunique()
    expected_games = {2023: 2430, 2024: 2429, 2025: 2430}
    for year, expected in expected_games.items():
        if counts.get(year, 0) != expected:
            raise ValueError(f"{year} has {counts.get(year, 0)} games. Expected {expected}.")
    source = {year: source_features(frame, year) for year in SOURCE_YEARS}
    savant = {year: savant_season(year, cache) for year in (2024, 2025, 2026)}
    training = cohort(source[2024], savant[2024], savant[2025], minimum)
    test = cohort(source[2025], savant[2025], savant[2026], minimum)
    scores, predictions = compare(training, test)
    repeat = training[DIRECTION + ["delta"]].join(
        source[2025][DIRECTION + ["delta"]], how="inner", rsuffix="_next",
    )
    stability = pd.Series({
        feature: repeat[feature].corr(repeat[f"{feature}_next"], method="spearman")
        for feature in DIRECTION + ["delta"]
    }, name="spearman")
    agreement = savant[2025].loc[savant[2025]["pa"].ge(minimum), ["savant_xwoba"]].join(
        source[2025][["baseline_xwoba"]], how="inner",
    ).dropna()
    difference = agreement["baseline_xwoba"] - agreement["savant_xwoba"]
    future_gap = savant[2026]["woba"] - savant[2026]["savant_xwoba"]
    summary = pd.Series({
        "development_hitters": len(training), "holdout_hitters": len(test),
        "repeatability_hitters": len(repeat), "agreement_hitters": len(agreement),
        "agreement_mean_difference": difference.mean(),
        "agreement_mean_absolute_difference": difference.abs().mean(),
        "agreement_pearson": agreement.corr().iloc[0, 1],
        "spray_adjustment_vs_future_savant_gap_spearman": test["delta"].corr(
            future_gap, method="spearman",
        ),
    }, name="value")
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "scores.csv", index=False)
    predictions.to_csv(output / "predictions.csv")
    stability.to_csv(output / "repeatability.csv")
    summary.to_csv(output / "summary.csv")
    print(summary.to_string())
    print(stability.to_string())
    print(scores.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/forecast-input"))
    parser.add_argument("--savant", type=Path, default=Path("data/savant"))
    parser.add_argument("--output", type=Path, default=Path("results/forecast"))
    parser.add_argument("--min-pa", type=int, default=250)
    args = parser.parse_args()
    run(args.data, args.savant, args.output, args.min_pa)
