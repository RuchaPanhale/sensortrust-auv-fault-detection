"""
Experiment runner: run every (condition, seed, fault type, method) combination,
score it with src.metrics, save one row per run to a CSV, and print a summary
with paired Wilcoxon tests.

Methods (configurations from the context file):
  "fixed"   : plain Kalman filter, fixed trust.   -> C1 on healthy runs, C2 on faulty runs
  "d1"      : D1 (statistical) + trust adjustment  -> C3
  "d2"      : D2 (Isolation Forest + missing + stuck rule) + trust adjustment -> C4 (main)
  "d2_pure" : D2 without the stuck rule (forest + missing only) -> extra row
Every detector watches a FIXED-trust reference filter; a second filter uses
its flags to inflate R_v (Step 2.3).

Conditions (decided 2026-11-17): the default fault, then ONE setting changed
at a time. None of them needs recalibration or retraining, because the
thresholds and D2 depend only on healthy runs.

Seeds (kept strictly apart):
  TRAIN_SEEDS 0-49     D2 learns "healthy" from these -> never used for scoring
  VAL_SEEDS 100-199    thresholds of D1 and D2
  DEV_SEEDS 300-319    development check  (python -m experiments.run_experiments)
  TEST_SEEDS 1000-1049 final results       (python -m experiments.run_experiments --final)
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import IsolationForest

from src import config
from src.detectors import (D1Thresholds, calibrate_d1, calibrate_d2, collect_healthy_scores,
                           run_d1, run_d2, train_d2)
from src.estimator import FilterResult, position_error, run_filter
from src.faults import FAULT_TYPES, inject_fault
from src.metrics import evaluate_run
from src.simulator import SensorData, simulate_sensors, simulate_truth

METHODS = ("fixed", "d1", "d2", "d2_pure")
DEV_SEEDS = range(300, 320)


# ----------------------------------------------------------------------
# Conditions
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Condition:
    """One experimental condition: which fault cases to run and with which settings.

    Attributes:
        name: short label used in tables and file names.
        cases: fault types to run ("none" = healthy run).
        onset_s: fault start [s].
        duration_s: fault length [s].
        bias_rate: bias growth [m/s per second] (bias fault only).
    """
    name: str
    cases: tuple[str, ...]
    onset_s: float = config.FAULT_ONSET_S
    duration_s: float = config.FAULT_DURATION_S
    bias_rate: float = config.BIAS_RATE


CONDITIONS = (
    Condition("default", ("none",) + FAULT_TYPES),                    # bias 0.002, onset 150 s, 120 s
    Condition("bias_rate_0.001", ("bias",), bias_rate=0.001),         # slower, harder bias
    Condition("bias_rate_0.005", ("bias",), bias_rate=0.005),         # faster, easier bias
    Condition("onset_300", FAULT_TYPES, onset_s=300.0),               # fault later in the route
    Condition("duration_60", FAULT_TYPES, duration_s=60.0),           # shorter fault
)


# ----------------------------------------------------------------------
# Running
# ----------------------------------------------------------------------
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


def run_method(sensors: SensorData, reference: FilterResult, method: str,
               thr_d1: D1Thresholds, model: IsolationForest, thr_d2: float):
    """Run one estimation method on one set of sensor data.

    Args:
        sensors: (possibly faulty) sensor data.
        reference: fixed-trust filter output on the same data (computed once
            and shared by all methods, since the detectors all watch it).
        method: one of METHODS.
        thr_d1, model, thr_d2: detector settings from setup_detectors().

    Returns:
        result: FilterResult of the filter whose error we score.
        flags: detector flags, shape (N,), or None for "fixed".
    """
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


def run_all(seeds, thr_d1: D1Thresholds, model: IsolationForest, thr_d2: float,
            conditions=CONDITIONS) -> pd.DataFrame:
    """Run every condition x seed x case x method; one row of metrics per run.

    The same seed gives the same route and noise for every condition and
    method, so methods are compared on identical data (a "paired" comparison).
    """
    rows = []
    for seed in seeds:
        truth = simulate_truth(seed)
        healthy = simulate_sensors(truth)
        for cond in conditions:
            for case in cond.cases:
                sensors, labels = inject_fault(healthy, truth.t, case, onset_s=cond.onset_s,
                                               duration_s=cond.duration_s, bias_rate=cond.bias_rate)
                reference = run_filter(sensors)
                for method in METHODS:
                    result, flags = run_method(sensors, reference, method, thr_d1, model, thr_d2)
                    metrics = evaluate_run(truth.t, labels, flags, position_error(truth, result))
                    rows.append({"condition": cond.name, "case": case, "seed": seed,
                                 "method": method, **metrics})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Summaries and statistics
# ----------------------------------------------------------------------
def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean (and spread) of the main metrics per condition, case and method.

    NaN values (e.g. recall on healthy runs, delay of a missed fault) are
    skipped by pandas' mean/median, which is exactly what we want.
    """
    return df.groupby(["condition", "case", "method"], sort=False).agg(
        rmse=("rmse_m", "mean"),
        rmse_std=("rmse_m", "std"),
        rmse_fault=("rmse_fault_m", "mean"),
        max_err=("max_err_m", "mean"),
        detected=("detected", "mean"),
        delay_med=("delay_s", "median"),
        fa_rate=("false_alarm_rate", "mean"),
        after_fa=("after_fault_flag_rate", "mean"),
    )


PAIRS = (("d1", "fixed"), ("d2", "fixed"), ("d2", "d1"))


def paired_tests(df: pd.DataFrame, pairs=PAIRS) -> pd.DataFrame:
    """Wilcoxon signed-rank test on whole-run RMSE for each pair of methods.

    Plain words: for every seed we take the RMSE DIFFERENCE between two
    methods on the same run. If neither method is really better, those
    differences should be positive about as often (and by about as much) as
    negative. The test gives a p-value: the probability of seeing differences
    at least this one-sided if there were truly no difference. Small p
    (below 0.05 by convention) = the difference is unlikely to be luck.
    We use Wilcoxon rather than a t-test because it does not assume the
    differences are normally distributed.

    Returns:
        One row per (condition, case, pair) with: wins of the first method,
        number of runs, median RMSE difference a - b [m] (negative = a better),
        and the two-sided p-value (NaN if all differences are exactly 0).
    """
    rows = []
    for (cond, case), g in df.groupby(["condition", "case"], sort=False):
        wide = g.pivot(index="seed", columns="method", values="rmse_m")
        for a, b in pairs:
            diff = (wide[a] - wide[b]).to_numpy()
            p = float(wilcoxon(wide[a], wide[b]).pvalue) if np.any(diff != 0) else float("nan")
            rows.append({"condition": cond, "case": case, "pair": f"{a} vs {b}",
                         "wins": int(np.sum(diff < 0)), "n": len(diff),
                         "median_diff_m": float(np.median(diff)), "p_value": p})
    return pd.DataFrame(rows)


def _plot_default(summary: pd.DataFrame, n_seeds: int, save_path: Path) -> None:
    """Bar chart for the default condition: mean RMSE per case and method (error bar = 1 std)."""
    import matplotlib.pyplot as plt

    labels = {"fixed": "fixed trust (C1/C2)", "d1": "D1 + trust adj. (C3)",
              "d2": "D2 + trust adj. (C4)", "d2_pure": "pure D2 (no stuck rule)"}
    cases = CONDITIONS[0].cases
    x = np.arange(len(cases))
    width = 0.8 / len(METHODS)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, method in enumerate(METHODS):
        means = [summary.loc[("default", c, method), "rmse"] for c in cases]
        stds = [summary.loc[("default", c, method), "rmse_std"] for c in cases]
        offset = (i - (len(METHODS) - 1) / 2) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=labels[method])
    ax.set_xticks(x, ["healthy" if c == "none" else c for c in cases])
    ax.set_ylabel("position RMSE over the run [m]")
    ax.set_title(f"Default condition: mean RMSE over {n_seeds} runs (error bar = 1 std)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(final: bool) -> None:
    """Run all conditions on the dev seeds (default) or the test seeds (--final)."""
    t0 = time.time()
    seeds = list(config.TEST_SEEDS if final else DEV_SEEDS)
    tag = "final" if final else "dev"
    # Guard against seed clashes: never score on training or calibration runs.
    assert not set(seeds) & set(config.TRAIN_SEEDS), "scoring seeds overlap D2's training seeds"
    assert not set(seeds) & set(config.VAL_SEEDS), "scoring seeds overlap the calibration seeds"

    print("Calibrating D1, training and calibrating D2 (healthy runs only) ...")
    thr_d1, model, thr_d2 = setup_detectors()
    print(f"  D1: step {thr_d1.step:.2f}, fix {thr_d1.fix:.2f} | D2 threshold {thr_d2:.4f}   "
          f"({time.time() - t0:.0f} s)")

    n_cases = sum(len(c.cases) for c in CONDITIONS)
    print(f"Running {len(seeds)} {tag} seeds x {n_cases} condition/case pairs x {len(METHODS)} methods ...")
    df = run_all(seeds, thr_d1, model, thr_d2)
    out = Path("results")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{tag}_runs.csv", index=False)

    summary = summarize(df)
    tests = paired_tests(df)
    summary.round(4).to_csv(out / f"{tag}_summary.csv")
    tests.to_csv(out / f"{tag}_wilcoxon.csv", index=False)
    print(f"Saved {len(df)} rows to {out}/{tag}_runs.csv (+ _summary.csv, _wilcoxon.csv)   "
          f"({time.time() - t0:.0f} s)")

    pd.set_option("display.width", 140)
    print("\nMean whole-run RMSE [m] per condition and case:")
    print(summary["rmse"].unstack("method")[list(METHODS)].round(2).to_string())
    print("\nDetection (fraction of runs detected / median delay [s]) and healthy false-alarm rate:")
    det = summary[["detected", "delay_med", "fa_rate"]].unstack("method")
    print(det.loc[:, (slice(None), ["d1", "d2"])].round(3).to_string())
    print("\nPaired Wilcoxon tests on whole-run RMSE (wins = runs where the first method is better):")
    print(tests.round({"median_diff_m": 3, "p_value": 4}).to_string(index=False))

    # Sanity checks: fixed trust has no flags; healthy false alarms near target
    # on new runs; the shared trivial rules catch every stuck/missing fault in
    # every condition; pure D2 equals D2 wherever the stuck rule cannot fire.
    assert np.isnan(summary.loc[("default", "none", "fixed"), "fa_rate"]), "fixed trust should have no flags"
    for m in ("d1", "d2"):
        assert summary.loc[("default", "none", m), "fa_rate"] < 3 * config.TARGET_FALSE_ALARM, f"{m}: too many false alarms"
        for cond in CONDITIONS:
            for case in ("stuck", "missing"):
                if case in cond.cases:
                    assert summary.loc[(cond.name, case, m), "detected"] == 1.0, f"{m} missed {case} in {cond.name}"
    same = summary.xs("bias", level="case").xs("d2", level="method")["rmse"].to_numpy()
    assert np.allclose(same, summary.xs("bias", level="case").xs("d2_pure", level="method")["rmse"].to_numpy())
    print(f"\nSanity checks passed ({time.time() - t0:.0f} s total)")

    _plot_default(summary, len(seeds), out / f"{tag}_default_rmse.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the SensorTrust experiments.")
    parser.add_argument("--final", action="store_true",
                        help="use TEST_SEEDS (final results); default is the dev seeds 300-319")
    main(parser.parse_args().final)