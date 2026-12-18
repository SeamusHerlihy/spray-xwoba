"""Evaluate fixed spray features in expanding-window, season-ahead forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import WEIGHTS, prepare, prepare_frame
from download import FIELDS
from forecast import cohort, compare, fit_source, savant_season

TARGETS = (2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026)
# FanGraphs Guts!, in order of 1B, 2B, 3B, HR, uBB, HBP.
HISTORICAL_WEIGHTS = {
    2016: (.878, 1.242, 1.569, 2.015, .691, .721),
    2017: (.877, 1.232, 1.552, 1.980, .693, .723),
    2018: (.880, 1.247, 1.578, 2.031, .690, .720),
    2021: (.879, 1.242, 1.568, 2.007, .692, .722),
    2022: (.884, 1.261, 1.601, 2.072, .689, .720),
    2023: (.883, 1.244, 1.569, 2.004, .696, .726),
    **WEIGHTS,
}
GAMES = {2015: 2429, 2016: 2428, 2017: 2430, 2018: 2431, 2020: 898,
         2021: 2429, 2022: 2430, 2023: 2430, 2024: 2429, 2025: 2430}
BASELINES = ("savant_xwoba", "baseline_xwoba")
ADDITIONS = ("direction", "delta")


def load_season(snapshot, recent, year):
    if year >= 2024:
        return recent.loc[recent["season"].eq(year)]
    rows = pd.read_parquet(
        snapshot, columns=list(FIELDS),
        filters=[("game_year", "==", year), ("game_type", "==", "R")],
    )
    frame, _ = prepare_frame(rows)
    return frame


def build_cohorts(snapshot, recent, cache):
    recent, _ = prepare(recent)
    savant_years = sorted(set(TARGETS) | {year - 1 for year in TARGETS})
    savant = {year: savant_season(year, cache) for year in savant_years}
    cohorts, coverage = {}, {}
    previous = None
    for year in sorted(GAMES):
        season = load_season(snapshot, recent, year)
        games = season["game_pk"].nunique()
        coverage[year] = {"games": games, "expected_games": GAMES[year]}
        if games != GAMES[year]:
            raise ValueError(f"{year} has {games} games, expected {GAMES[year]}")
        if year in HISTORICAL_WEIGHTS:
            features = fit_source(season, previous, HISTORICAL_WEIGHTS[year])
            cohorts[year + 1] = cohort(features, savant[year], savant[year + 1], 250)
        previous = season.loc[season["contact"]]
        print(f"{year}: {games} games", flush=True)
    return cohorts, pd.DataFrame.from_dict(coverage, orient="index").rename_axis("season")


def pooled_comparison(frame, baseline, addition):
    names = [f"{baseline}_baseline", f"{baseline}_{addition}"]
    errors = frame[names].sub(frame["future_woba"], axis=0)
    square = errors.pow(2)
    rmse = np.sqrt(square.mean()).to_numpy()
    # Resample whole hitter histories within the fixed set of target seasons.
    groups = square.groupby(frame["batter"])
    totals, counts = groups.sum().to_numpy(), groups.size().to_numpy()
    rng = np.random.default_rng(42)
    sample = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=2000)
    estimates = np.sqrt((sample @ totals) / (sample @ counts)[:, None])
    low, high = np.quantile(estimates[:, 1] - estimates[:, 0], [.025, .975])
    return {"hitter_seasons": len(frame), "unique_hitters": len(counts),
            "baseline_rmse": rmse[0], "augmented_rmse": rmse[1],
            "delta_rmse": rmse[1] - rmse[0], "ci95_low": low, "ci95_high": high}


def plot_scores(annual, pooled, path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5.1), layout="constrained")
    for addition, label, marker, color, offset in (
        ("direction", "Direction shares", "o", "#007278", -.13),
        ("delta", "Spray xwOBA adjustment", "s", "#a14a00", .13),
    ):
        rows = annual.loc[annual["baseline"].eq("savant_xwoba") & annual["addition"].eq(addition)]
        overall = pooled.loc[
            pooled["period"].eq("all") & pooled["baseline"].eq("savant_xwoba")
            & pooled["addition"].eq(addition)
        ]
        rows = pd.concat([rows, overall], ignore_index=True)
        change = rows["delta_rmse"]
        intervals = np.vstack([change - rows["ci95_low"], rows["ci95_high"] - change])
        ax.errorbar(change * 1000, np.arange(len(rows)) + offset, xerr=intervals * 1000,
                    fmt=marker, color=color, capsize=3, label=label)
    ax.axvline(0, color="#555555", linewidth=1)
    ax.set_yticks(range(len(TARGETS)), [*map(str, TARGETS[1:]), "Pooled"])
    ax.invert_yaxis()
    ax.set_title("Does past spray improve a Savant xwOBA forecast?", loc="left", weight="bold")
    ax.set_xlabel("Change in forecast RMSE (wOBA points)\nNegative values favor adding spray")
    ax.grid(axis="x", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "spray-xwoba"}):
        fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def run(snapshot, recent, cache, output, figure):
    cohorts, coverage = build_cohorts(snapshot, recent, cache)
    annual, predictions = [], []
    for year in TARGETS[1:]:
        training = pd.concat([cohorts[prior] for prior in TARGETS if prior < year])
        scores, forecast = compare(training, cohorts[year])
        annual.append(scores.assign(target_year=year, train_rows=len(training), hitters=len(forecast)))
        predictions.append(forecast.reset_index().assign(target_year=year))
    annual = pd.concat(annual, ignore_index=True)
    predictions = pd.concat(predictions, ignore_index=True)
    periods = {
        "all": predictions,
        "before_2023": predictions.loc[predictions["target_year"].lt(2023)],
        "2023_transition": predictions.loc[predictions["target_year"].eq(2023)],
        "2024_onward": predictions.loc[predictions["target_year"].ge(2024)],
    }
    pooled = pd.DataFrame([
        {"period": period, "baseline": baseline, "addition": addition,
         **pooled_comparison(rows, baseline, addition)}
        for period, rows in periods.items()
        for baseline in BASELINES
        for addition in ADDITIONS
    ])
    output.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(output / "coverage.csv")
    annual.to_csv(output / "annual.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    pooled.to_csv(output / "pooled.csv", index=False)
    if figure is not None:
        plot_scores(annual, pooled, figure)
    print(annual.to_string(index=False))
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("data/statcast-mirror.parquet"))
    parser.add_argument("--recent", type=Path, default=Path("data/snapshot"))
    parser.add_argument("--savant", type=Path, default=Path("data/savant"))
    parser.add_argument("--output", type=Path, default=Path("results/backtest"))
    parser.add_argument("--figure", type=Path, help="Optional SVG figure path (requires Matplotlib)")
    args = parser.parse_args()
    run(args.snapshot, args.recent, args.savant, args.output, args.figure)
