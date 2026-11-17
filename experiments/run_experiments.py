"""
Experiment runner: run every (seed, fault type, method) combination, score
it with src.metrics, save one row per run to a CSV, and print a summary.

Methods so far:
  "fixed" : plain Kalman filter, fixed trust.  -> C1 on healthy runs, C2 on faulty runs
  "d1"    : D1 watches a fixed-trust reference filter; a second filter
            inflates R_v when flagged (Step 2.3).  -> C3
D2 (C4) will be added in Week 3 as one more method.

Seeds: this first comparison uses TRAIN_SEEDS[:20]. D1 was calibrated on
VAL_SEEDS, so these are NEW runs for D1: a fair check that the 1% healthy
false-alarm rate holds outside the calibration runs. TEST_SEEDS stay
untouched until the final experiments (Step 4.1).

Run from the project folder:  python -m experiments.run_experiments
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.detectors import D1Thresholds, calibrate_d1, collect_healthy_scores, run_d1
from src.estimator import position_error, run_filter
from src.faults import FAULT_TYPES, inject_fault
from src.metrics import evaluate_run
from src.simulator import SensorData, simulate_sensors, simulate_truth

CASES = ("none",) + FAULT_TYPES
METHODS = ("fixed", "d1")


def run_method(sensors: SensorData, method: str, thr: D1Thresholds | None):
    """Run one estimation method on one set of sensor data.

    Args:
        sensors: (possibly faulty) sensor data.
        method: "fixed" or "d1".
        thr: calibrated D1 thresholds (needed for "d1").

    Returns:
        result: FilterResult of the filter whose error we score.
        flags: detector flags, shape (N,), or None for "fixed".
    """
    reference = run_filter(sensors)                 # fixed-trust filter
    if method == "fixed":
        return reference, None
    if method == "d1":
        flags = run_d1(sensors, reference, thr)["any"]
        return run_filter(sensors, flags=flags), flags
    raise ValueError(f"unknown method {method!r}")


def run_all(seeds, thr: D1Thresholds) -> pd.DataFrame:
    """Run every seed x case x method and return one row of metrics per run.

    The same seed gives the same route, noise and fault for every method,
    so methods are compared on identical data (a "paired" comparison).
    """
    rows = []
    for seed in seeds:
        truth = simulate_truth(seed)
        healthy = simulate_sensors(truth)
        for case in CASES:
            sensors, labels = inject_fault(healthy, truth.t, case)
            for method in METHODS:
                result, flags = run_method(sensors, method, thr)
                metrics = evaluate_run(truth.t, labels, flags, position_error(truth, result))
                rows.append({"seed": seed, "case": case, "method": method, **metrics})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean (and spread) of the main metrics per case and method.

    NaN values (e.g. recall on healthy runs, delay of a missed fault) are
    skipped by pandas' mean/median, which is exactly what we want.
    """
    return df.groupby(["case", "method"], sort=False).agg(
        rmse=("rmse_m", "mean"),
        rmse_std=("rmse_m", "std"),
        rmse_fault=("rmse_fault_m", "mean"),
        max_err=("max_err_m", "mean"),
        detected=("detected", "mean"),
        delay_med=("delay_s", "median"),
        fa_rate=("false_alarm_rate", "mean"),
        after_fa=("after_fault_flag_rate", "mean"),
    )


def paired_wins(df: pd.DataFrame) -> pd.Series:
    """Per case: in how many runs did D1 give a LOWER RMSE than fixed trust (same seed)?"""
    wide = df.pivot_table(index=["case", "seed"], columns="method", values="rmse_m")
    return (wide["d1"] < wide["fixed"]).groupby("case", sort=False).sum().astype(int)


def _plot(summary: pd.DataFrame, save_path: Path) -> None:
    """Bar chart: mean RMSE per case, fixed trust vs D1 (error bars = 1 std over seeds)."""
    import matplotlib.pyplot as plt

    x = np.arange(len(CASES))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (method, label) in enumerate([("fixed", "fixed trust (C1/C2)"),
                                         ("d1", "D1 + trust adjustment (C3)")]):
        means = [summary.loc[(c, method), "rmse"] for c in CASES]
        stds = [summary.loc[(c, method), "rmse_std"] for c in CASES]
        ax.bar(x + (i - 0.5) * width, means, width, yerr=stds, capsize=4, label=label)
    ax.set_xticks(x, ["healthy" if c == "none" else c for c in CASES])
    ax.set_ylabel("position RMSE over the run [m]")
    ax.set_title("First comparison: mean RMSE over 20 runs (error bar = 1 std)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    seeds = list(config.TRAIN_SEEDS)[:20]

    print(f"Calibrating D1 on {len(config.VAL_SEEDS)} validation seeds ...")
    thr = calibrate_d1(collect_healthy_scores(config.VAL_SEEDS), use_window=config.D1_USE_WINDOW)

    print(f"Running {len(seeds)} seeds x {len(CASES)} cases x {len(METHODS)} methods ...")
    df = run_all(seeds, thr)
    out_csv = Path("results") / "first_comparison.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows to {out_csv}")

    summary = summarize(df)
    pd.set_option("display.width", 120)
    print("\nSummary (means over seeds; errors in m, delay in s, rates as fractions):")
    print(summary.round(3).to_string())
    print("\nRuns where D1 had lower RMSE than fixed trust (same seed):")
    print(paired_wins(df).to_string())

    # Sanity checks: the D1 calibration must hold on NEW healthy runs (roughly 1%),
    # and fixed trust must not be affected by any detector.
    fa_new = summary.loc[("none", "d1"), "fa_rate"]
    assert fa_new < 3 * config.TARGET_FALSE_ALARM, "healthy false-alarm rate far above target on new seeds"
    assert np.isnan(summary.loc[("none", "fixed"), "fa_rate"]), "fixed trust should have no flags"
    print("\nSanity checks passed")

    _plot(summary, Path("results") / "first_comparison_rmse.png")