"""
D2 demo: train the Isolation Forest, set its threshold, compare detection with D1.

Seeds (kept strictly apart):
  TRAIN_SEEDS (0-49)    healthy runs -> D2 learns what "normal" looks like
  VAL_SEEDS (100-199)   healthy runs -> thresholds for D1 and D2 (1% false alarms)
  DEV_SEEDS (300-329)   new runs     -> this development comparison
  TEST_SEEDS (1000+)    untouched until the final experiments

Run from the project folder:  python -m experiments.d2_demo
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.detectors import (calibrate_d1, calibrate_d2, collect_healthy_scores, d2_scores,
                           run_d1, run_d2, train_d2)
from src.estimator import run_filter
from src.faults import FAULT_TYPES, inject_fault
from src.metrics import detection_delay
from src.simulator import simulate_sensors, simulate_truth

DEV_SEEDS = range(300, 330)
CASES = ("none",) + FAULT_TYPES


def _plot_scores(model, threshold: float, save_path: Path, seed: int = 300) -> None:
    """D2 anomaly score over time for healthy, bias and stuck, with the threshold."""
    import matplotlib.pyplot as plt

    truth = simulate_truth(seed)
    healthy = simulate_sensors(truth)
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True, sharey=True)
    for ax, ftype in zip(axes, ("none", "bias", "stuck")):
        sensors, labels = inject_fault(healthy, truth.t, ftype)
        scores = d2_scores(model, sensors, run_filter(sensors))
        ax.plot(truth.t, scores, lw=0.8, label="D2 anomaly score")
        ax.axhline(threshold, color="k", ls="--", lw=1, label=f"threshold ({threshold:.3f})")
        if labels.any():
            ax.axvspan(truth.t[labels][0], truth.t[labels][-1], color="red", alpha=0.12, label="fault window")
        ax.set_title("healthy" if ftype == "none" else ftype, loc="left")
        ax.set_ylabel("anomaly score")
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("time [s]")
    fig.suptitle(f"D2 (Isolation Forest) anomaly score, seed {seed} (not used for training or calibration)")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    t0 = time.time()
    print(f"Training D2 on {len(config.TRAIN_SEEDS)} healthy training runs ...")
    model = train_d2(config.TRAIN_SEEDS)
    print(f"Calibrating D1 and D2 on {len(config.VAL_SEEDS)} healthy validation runs ...")
    thr_d2 = calibrate_d2(model, config.VAL_SEEDS)
    thr_d1 = calibrate_d1(collect_healthy_scores(config.VAL_SEEDS), use_window=config.D1_USE_WINDOW)
    print(f"  D1 thresholds: step {thr_d1.step:.2f}, fix {thr_d1.fix:.2f}, stuck run {thr_d1.stuck_run}")
    print(f"  D2 threshold:  {thr_d2:.4f}   ({time.time() - t0:.0f} s so far)")

    # Detection on new runs, both detectors on exactly the same data.
    rows = []
    for seed in DEV_SEEDS:
        truth = simulate_truth(seed)
        healthy = simulate_sensors(truth)
        for case in CASES:
            sensors, labels = inject_fault(healthy, truth.t, case)
            reference = run_filter(sensors)
            for name, flags in (("D1", run_d1(sensors, reference, thr_d1)["any"]),
                                ("D2", run_d2(model, thr_d2, sensors, reference, use_stuck_rule=False)),
                                ("D2+stuck", run_d2(model, thr_d2, sensors, reference, use_stuck_rule=True))):
                before = truth.t < config.FAULT_ONSET_S     # healthy part of every run
                rows.append({"case": case, "detector": name,
                             "fa_before_onset": flags[before].mean(),
                             "fa_rate": flags[~labels].mean(),
                             "recall": flags[labels].mean() if labels.any() else np.nan,
                             "delay_s": detection_delay(truth.t, flags, labels)})
    df = pd.DataFrame(rows)
    df["detected"] = ~df["delay_s"].isna()
    summary = df.groupby(["case", "detector"], sort=False).agg(
        fa_before_onset=("fa_before_onset", "mean"),
        recall=("recall", "mean"),
        detected=("detected", "sum"),
        delay_med=("delay_s", "median"),
    )
    pd.set_option("display.width", 120)
    print(f"\nDetection on {len(DEV_SEEDS)} new runs (seeds {DEV_SEEDS.start}-{DEV_SEEDS.stop - 1}):")
    print("  fa_before_onset = flagged fraction of the healthy steps before 150 s (all runs)")
    print("  detected = runs flagged inside the fault window; delay_med in s")
    print(summary.round(3).to_string())

    healthy_fa = summary.loc[("none", "D2"), "fa_before_onset"]
    print(f"\nHealthy false alarms on new runs: D1 {100 * summary.loc[('none', 'D1'), 'fa_before_onset']:.2f}%, "
          f"D2 {100 * healthy_fa:.2f}%   (target {100 * config.TARGET_FALSE_ALARM:.0f}%)")

    # Sanity checks: D2 false alarms near target on new healthy runs; the trivial
    # rules catch every missing (and, with the stuck rule, every stuck) fault.
    # The stuck rule adds no healthy false alarms (healthy readings never repeat).
    assert healthy_fa < 3 * config.TARGET_FALSE_ALARM, "D2 false alarms far above target"
    assert summary.loc[("missing", "D2"), "detected"] == len(DEV_SEEDS), "D2 missed a missing fault"
    assert summary.loc[("stuck", "D2+stuck"), "detected"] == len(DEV_SEEDS), "stuck rule missed a stuck fault"
    assert summary.loc[("none", "D2+stuck"), "fa_before_onset"] == healthy_fa, "stuck rule fired on healthy data"
    print(f"Sanity checks passed ({time.time() - t0:.0f} s total)")

    _plot_scores(model, thr_d2, Path("results") / "d2_scores_seed300.png")