"""Evaluate a spray-angle xwOBA model on a held-out MLB season."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from download import FIELDS

HITS = ["single", "double", "triple", "home_run"]
OUTCOMES = ["non_hit", *HITS]
# FanGraphs Guts! coefficients, in order of 1B, 2B, 3B, HR, uBB, HBP.
WEIGHTS = {
    2024: (0.882, 1.254, 1.590, 2.050, 0.689, 0.720),
    2025: (0.882, 1.252, 1.584, 2.037, 0.691, 0.722),
}
BASE = ["launch_speed", "launch_angle"]
SPRAY = [*BASE, "pull_deg"]
EXCLUDED = ["intent_walk", "sac_bunt", "sac_bunt_double_play",
            "catcher_interf", "batter_interference"]
NON_CONTACT = ["walk", "hit_by_pitch", "strikeout", "strikeout_double_play"]


def prepare(directory):
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise ValueError(f"No Statcast CSV files found in {directory}")
    frame = pd.concat(
        (pd.read_csv(path, usecols=list(FIELDS)) for path in files),
        ignore_index=True,
    )
    return prepare_frame(frame)


def prepare_frame(frame):
    frame = frame.loc[frame["events"].notna() & frame["game_type"].eq("R")].copy()
    frame = frame.drop_duplicates(["game_pk", "at_bat_number", "events"])
    frame["contact"] = frame["type"].eq("X")
    eligible = (frame["contact"] | frame["events"].isin(NON_CONTACT))
    frame = frame.loc[eligible & ~frame["events"].isin(EXCLUDED)].copy()
    pa_key = ["game_pk", "at_bat_number"]
    conflicts = frame.duplicated(pa_key, keep=False)
    conflict_count = len(frame.loc[conflicts, pa_key].drop_duplicates())
    frame = frame.loc[~conflicts].copy()
    frame["season"] = pd.to_datetime(frame["game_date"]).dt.year
    frame["outcome"] = frame["events"].map({hit: i for i, hit in enumerate(HITS, 1)})
    frame["outcome"] = frame["outcome"].fillna(0).astype(int)
    dx = frame["hc_x"] - 125.42
    dy = 198.27 - frame["hc_y"]
    frame["spray_deg"] = np.degrees(np.arctan2(dx, dy)).where(dy > 0)
    direction = frame["stand"].map({"L": 1, "R": -1})
    frame["pull_deg"] = frame["spray_deg"] * direction
    frame["tracked"] = frame[BASE].notna().all(axis=1)
    frame["complete"] = frame[SPRAY].notna().all(axis=1)
    return frame, conflict_count


def fit(frame, features):
    model = HistGradientBoostingClassifier(
        max_iter=150, max_leaf_nodes=31, learning_rate=0.08,
        l2_regularization=1.0, early_stopping=False, random_state=42,
    )
    if frame["outcome"].nunique() != len(OUTCOMES):
        raise ValueError("Training contacts must include all five outcome classes")
    return model.fit(frame[features], frame["outcome"])


def game_interval(games, differences):
    sums = pd.DataFrame({"game": games, "delta": differences}).groupby("game")["delta"]
    totals, counts = sums.sum().to_numpy(), sums.size().to_numpy()
    rng = np.random.default_rng(42)
    samples = rng.integers(len(totals), size=(1000, len(totals)))
    estimates = totals[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def evaluate(test, probabilities, weights):
    outcome = test["outcome"].to_numpy()
    observed = weights[outcome]
    actual_probability = [p[np.arange(len(test)), outcome] for p in probabilities]
    losses = [-np.log(np.clip(p, 1e-15, 1)) for p in actual_probability]
    predicted = [p @ weights for p in probabilities]
    errors = [(p - observed) ** 2 for p in predicted]
    savant = test["estimated_woba_using_speedangle"].to_numpy()
    matched = np.isfinite(savant)
    metrics = {
        "contacts": len(test),
        "baseline_log_loss": np.mean(losses[0]),
        "spray_log_loss": np.mean(losses[1]),
        "spray_minus_baseline_log_loss_ci95": game_interval(
            test["game_pk"].to_numpy(), losses[1] - losses[0],
        ),
        "baseline_weighted_value_rmse": np.sqrt(np.mean(errors[0])),
        "spray_weighted_value_rmse": np.sqrt(np.mean(errors[1])),
        "savant_matched_contacts": int(matched.sum()),
    }
    if matched.any():
        for name, values in zip(["baseline", "spray", "savant"], [*predicted, savant]):
            metrics[f"matched_rmse_{name}"] = np.sqrt(
                np.mean((values[matched] - observed[matched]) ** 2)
            )
    angle_band = pd.cut(
        test["launch_angle"], [-np.inf, 0, 15, 30, np.inf],
        labels=["<0", "0 to <15", "15 to <30", "30+"], right=False,
    )
    by_angle = pd.DataFrame({
        "angle_band": angle_band.to_numpy(),
        "baseline_log_loss": losses[0], "spray_log_loss": losses[1],
    }).groupby("angle_band", sort=False).agg(
        contacts=("baseline_log_loss", "size"),
        baseline_log_loss=("baseline_log_loss", "mean"),
        spray_log_loss=("spray_log_loss", "mean"),
    ).reindex(angle_band.cat.categories).dropna()
    by_angle.index.name = "launch_angle_deg"
    return pd.Series(metrics, name="value"), by_angle


def leaderboard(test, baseline, spray, weights, fallback, minimum):
    board = test[["batter", "contact", "tracked", "complete"]].copy()
    board["woba"] = weights[test["outcome"].to_numpy()]
    board.loc[test["events"].eq("walk"), "woba"] = weights[5]
    board.loc[test["events"].eq("hit_by_pitch"), "woba"] = weights[6]
    board["baseline_xwoba"] = board["woba"]
    board.loc[test["contact"], "baseline_xwoba"] = fallback @ weights[:5]
    tracked = test["contact"] & test["tracked"]
    complete = test["contact"] & test["complete"]
    if tracked.any():
        board.loc[tracked, "baseline_xwoba"] = baseline.predict_proba(
            test.loc[tracked, BASE]
        ) @ weights[:5]
    board["spray_xwoba"] = board["baseline_xwoba"]
    board.loc[complete, "spray_xwoba"] = spray.predict_proba(
        test.loc[complete, SPRAY]
    ) @ weights[:5]
    board["spray_contacts"] = complete
    result = board.groupby("batter").agg(
        woba_pa=("woba", "size"), contacts=("contact", "sum"),
        spray_contacts=("spray_contacts", "sum"), woba=("woba", "mean"),
        baseline_xwoba=("baseline_xwoba", "mean"), spray_xwoba=("spray_xwoba", "mean"),
    )
    result["delta"] = result["spray_xwoba"] - result["baseline_xwoba"]
    return result.loc[result["woba_pa"] >= minimum].sort_values("spray_xwoba", ascending=False)


def run(directory, test_year, output, minimum):
    frame, conflict_count = prepare(directory)
    training = frame.loc[frame["season"].lt(test_year) & frame["contact"]]
    test = frame.loc[frame["season"].eq(test_year)]
    train_complete = training.loc[training["complete"]]
    test_complete = test.loc[test["contact"] & test["complete"]]
    if test_complete.empty:
        raise ValueError(f"No usable contacts in held-out season {test_year}")
    weights = np.array([0, *WEIGHTS[test_year]])
    with threadpool_limits(limits=4):
        baseline = fit(train_complete, BASE)
        spray = fit(train_complete, SPRAY)
        probabilities = [baseline.predict_proba(test_complete[BASE]),
                         spray.predict_proba(test_complete[SPRAY])]
        metrics, by_angle = evaluate(test_complete, probabilities, weights[:5])
        fallback = np.bincount(training["outcome"], minlength=5) / len(training)
        hitters = leaderboard(test, baseline, spray, weights, fallback, minimum)
    coverage = test.loc[test["contact"]].groupby("outcome").agg(
        contacts=("contact", "size"), tracked=("tracked", "sum"),
        spray_contacts=("complete", "sum"),
    ).rename(index=dict(enumerate(OUTCOMES)))
    output.mkdir(parents=True, exist_ok=True)
    metrics["training_contacts"] = len(train_complete)
    metrics["holdout_games"] = test["game_pk"].nunique()
    metrics["holdout_woba_pa"] = len(test)
    metrics["conflicting_pa_excluded"] = conflict_count
    metrics["test_year"] = test_year
    metrics.to_csv(output / "metrics.csv")
    coverage.to_csv(output / "coverage.csv")
    by_angle.to_csv(output / "by_launch_angle.csv", float_format="%.6f")
    hitters.to_csv(output / "leaderboard.csv", float_format="%.6f")
    print(metrics.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--test-year", type=int, choices=WEIGHTS, default=2025)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--min-pa", type=int, default=250)
    args = parser.parse_args()
    run(args.data, args.test_year, args.output, args.min_pa)
