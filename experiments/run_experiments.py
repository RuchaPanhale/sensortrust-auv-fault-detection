"""
Experiment runner: run every (seed, fault type, method) combination, score
it with src.metrics, save one row per run to a CSV, and print a summary.

Methods (configurations from the context file):
  "fixed"   : plain Kalman filter, fixed trust.   -> C1 on healthy runs, C2 on faulty runs
  "d1"      : D1 (statistical) + trust adjustment  -> C3
  "d2"      : D2 (Isolation Forest + missing + stuck rule) + trust adjustment -> C4 (main)
  "d2_pure" : D2 without the stuck rule (forest + missing only) -> extra row
Every detector watches a FIXED-trust reference filter; a second filter uses
its flags to inflate R_v (Step 2.3).

Seeds (kept strictly apart):
  TRAIN_SEEDS 0-49     D2 learns "healthy" from these -> never used for scoring
  VAL_SEEDS 100-199    thresholds of D1 and D2
  DEV_SEEDS 300-319    this development comparison
  TEST_SEEDS 1000+     untouched until the final experiments (Step 4.1)

Run from the project folder:  python -m experiments.run_experiments
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src import config
from src.detectors import (D1Thresholds, calibrate_d1, calibrate_d2, collect_healthy_scores,
                           run_d1, run_d2, train_d2)
from src.estimator import position_error, run_filter
from src.faults import FAULT_TYPES, inject_fault
from src.metrics import evaluate_run
from src.simulator import SensorData, simulate_sensors, simulate_truth

CASES = ("none",) + FAULT_TYPES
METHODS = ("fixed", "d1", "d2", "d2_pure")
DEV_SEEDS = range(300, 320)


def setup_detectors() -> tuple[D1Thresholds, IsolationForest, float]:
    """Calibrate D1, train D2 and calibrate D2 (healthy runs only).

    Returns:
        thr_d1: D1 thresholds (VAL_SEEDS).
        model: Isolation Forest trained on TRAIN_SEEDS.
        thr_d2: D2 threshold (VAL_SEEDS).
    """
    thr_d1 = calibrate_d1(collect_healthy_scores(config.VAL_SEEDS), use_window=config.D1_USE_WINDOW)
    model = train_d2(config.TRAIN_SEEDS)
    thr_d2 = calibrate_d2(model, config.VAL_SEEDS)
    return thr_d1, model, thr_d2


def run_method(sensors: SensorData, method: str, thr_d1: D1Thresholds,
               model: IsolationForest, thr_d2: float):
    """Run one estimation method on one set of sensor data.

    Args:
        sensors: (possibly faulty) sensor data.
        method: one of METHODS.
        thr_d1, model, thr_d2: detector settings from setup_detectors().

    Returns:
        result: FilterResult of the filter whose error we score.
        flags: detector flags, shape (N,), or None for "fixed".
    """
    reference = run_filter(sensors)                 # fixed-trust filter (detectors watch this one)
    if method == "fixed":
        return reference, None
    if method == "d1":
        flags = run_d1(sensors, reference, thr_d1)["any"]
    elif method == "d2":
        flags = run_d2(model, thr_d2, sensors, reference, use_stuck_rule=True)
    elif method == "d2_pure":
        flags = run_d2(model, thr_d2, sensors, reference, use_stuck_rule=False)
    else:
        raise ValueError(f"unknown method {method!r}")
    return run_filter(sensors, flags=flags), flags


def run_all(seeds, thr_d1: D1Thresholds, model: IsolationForest, thr_d2: float) -> pd.DataFrame:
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
                result, flags = run_method(sensors, method, thr_d1, model, thr_d2)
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


def paired_wins(df: pd.DataFrame, a: str, b: str) -> pd.Series:
    """Per case: in how many runs did method `a` give a LOWER RMSE than method `b` (same seed)?"""
    wide = df.pivot_table(index=["case", "seed"], columns="method", values="rmse_m")
    return (wide[a] < wide[b]).groupby("case", sort=False).sum().astype(int)


def _plot(summary: pd.DataFrame, n_seeds: int, save_path: Path) -> None:
    """Bar chart: mean RMSE per case for every method (error bars = 1 std over seeds)."""
    import matplotlib.pyplot as plt

    labels = {"fixed": "fixed trust (C1/C2)", "d1": "D1 + trust adj. (C3)",
              "d2": "D2 + trust adj. (C4)", "d2_pure": "pure D2 (no stuck rule)"}
    x = np.arange(len(CASES))
    width = 0.8 / len(METHODS)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, method in enumerate(METHODS):
        means = [summary.loc[(c, method), "rmse"] for c in CASES]
        stds = [summary.loc[(c, method), "rmse_std"] for c in CASES]
        offset = (i - (len(METHODS) - 1) / 2) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=labels[method])
    ax.set_xticks(x, ["healthy" if c == "none" else c for c in CASES])
    ax.set_ylabel("position RMSE over the run [m]")
    ax.set_title(f"C1-C4 comparison: mean RMSE over {n_seeds} dev runs (error bar = 1 std)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    t0 = time.time()
    seeds = list(DEV_SEEDS)
    # Guard against the seed clash: D2 must never be scored on runs it was trained on.
    assert not set(seeds) & set(config.TRAIN_SEEDS), "dev seeds overlap D2's training seeds"
    assert not set(seeds) & set(config.VAL_SEEDS), "dev seeds overlap the calibration seeds"

    print("Calibrating D1, training and calibrating D2 (healthy runs only) ...")
    thr_d1, model, thr_d2 = setup_detectors()
    print(f"  D1: step {thr_d1.step:.2f}, fix {thr_d1.fix:.2f} | D2 threshold {thr_d2:.4f}   "
          f"({time.time() - t0:.0f} s)")

    print(f"Running {len(seeds)} seeds x {len(CASES)} cases x {len(METHODS)} methods ...")
    df = run_all(seeds, thr_d1, model, thr_d2)
    out_csv = Path("results") / "dev_comparison_c1_c4.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows to {out_csv}   ({time.time() - t0:.0f} s)")

    summary = summarize(df)
    pd.set_option("display.width", 130)
    print("\nSummary (means over seeds; errors in m, delay in s, rates as fractions):")
    print(summary.round(3).to_string())

    wins = pd.DataFrame({"d1 < fixed": paired_wins(df, "d1", "fixed"),
                         "d2 < fixed": paired_wins(df, "d2", "fixed"),
                         "d2 < d1": paired_wins(df, "d2", "d1")})
    print(f"\nPaired wins (runs out of {len(seeds)} where the first method had lower RMSE):")
    print(wins.to_string())

    # Sanity checks: fixed trust has no flags; healthy false alarms near target on
    # new runs for both detectors; the shared trivial rules catch every stuck/missing fault.
    assert np.isnan(summary.loc[("none", "fixed"), "fa_rate"]), "fixed trust should have no flags"
    for m in ("d1", "d2"):
        assert summary.loc[("none", m), "fa_rate"] < 3 * config.TARGET_FALSE_ALARM, f"{m}: too many false alarms"
        assert summary.loc[("stuck", m), "detected"] == 1.0, f"{m} missed a stuck fault"
        assert summary.loc[("missing", m), "detected"] == 1.0, f"{m} missed a missing fault"
    print(f"\nSanity checks passed ({time.time() - t0:.0f} s total)")

    _plot(summary, len(seeds), Path("results") / "dev_comparison_c1_c4_rmse.png")