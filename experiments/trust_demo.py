"""
Trust-adjustment demo: fixed trust (C2) vs D1 + trust adjustment (C3).

Pipeline for the adjusted filter (all steps causal, no ground truth used):
  1. A plain fixed-trust Kalman filter runs on the readings. Its innovations
     and NIS feed the D1 detector -> one flag per step.
  2. A second Kalman filter runs on the same readings and uses those flags
     to reduce trust in the velocity sensor (R_v inflation + recovery).

Why two filters? If the detector watched the ADJUSTED filter's own
innovations, every flag would change the next surprises (the filter
follows the sensor less, so on a U-turn its velocity lags and the next
reading looks even more surprising) -> more flags -> a runaway loop.
Watching a fixed-trust "reference" filter keeps detection the same as the
calibration runs, so the 1% false-alarm rate still holds.

Run from the project folder:  python -m experiments.trust_demo
"""

from pathlib import Path

import numpy as np

from src import config
from src.detectors import D1Thresholds, calibrate_d1, collect_healthy_scores, run_d1
from src.estimator import FilterResult, position_error, run_filter
from src.faults import FAULT_TYPES, inject_fault
from src.simulator import SensorData, simulate_sensors, simulate_truth

CASES = ("none",) + FAULT_TYPES


def run_with_d1(sensors: SensorData, thr: D1Thresholds,
                mode: str = config.TRUST_MODE) -> tuple[FilterResult, np.ndarray]:
    """Configuration C3: D1 watches a fixed-trust filter; a second filter adjusts trust.

    Args:
        sensors: (possibly faulty) sensor data.
        thr: calibrated D1 thresholds.
        mode: "inflate" or "skip".

    Returns:
        result: the trust-adjusted filter's output.
        flags: D1's per-step flags, shape (N,).
    """
    reference = run_filter(sensors)                    # fixed trust, only used for detection
    flags = run_d1(sensors, reference, thr)["any"]
    return run_filter(sensors, flags=flags, mode=mode), flags


def rmse(err: np.ndarray) -> float:
    """Root-mean-square of an error array [m]."""
    return float(np.sqrt(np.mean(err**2)))


def _plot(thr: D1Thresholds, save_path: Path, seed: int = 0) -> None:
    """Position error, fixed trust vs D1 + trust adjustment, one panel per case."""
    import matplotlib.pyplot as plt
    from src.plotting import shade_window

    truth = simulate_truth(seed)
    healthy = simulate_sensors(truth)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)

    for ax, ftype in zip(axes.flat, CASES):
        sensors, labels = inject_fault(healthy, truth.t, ftype)
        err_fixed = position_error(truth, run_filter(sensors))
        adjusted, _ = run_with_d1(sensors, thr)
        err_adj = position_error(truth, adjusted)

        ax.plot(truth.t, err_fixed, color="grey", lw=1.2, label="fixed trust")
        ax.plot(truth.t, err_adj, lw=1.5, label="D1 + trust adjustment")
        shade_window(ax, truth.t, labels)
        # Mark where trust was reduced with a thin bar along the bottom.
        ymax = max(err_fixed.max(), err_adj.max())
        ax.fill_between(truth.t, 0, 0.03 * ymax, where=adjusted.reduced,
                        color="tab:blue", alpha=0.5, step="mid", label="trust reduced")
        ax.set_title("healthy" if ftype == "none" else ftype, loc="left")
        ax.set_ylabel("position error [m]")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    fig.suptitle(f"Position error: fixed trust vs D1 + R_v inflation (k = {config.R_INFLATION_K:g}), seed {seed}")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    print(f"Calibrating D1 on {len(config.VAL_SEEDS)} validation seeds "
          f"(window rule {'on' if config.D1_USE_WINDOW else 'off'}) ...")
    thr = calibrate_d1(collect_healthy_scores(config.VAL_SEEDS), use_window=config.D1_USE_WINDOW)
    print(f"  thresholds: step {thr.step:.2f}, window {thr.window:.2f}, fix {thr.fix:.2f}, stuck run {thr.stuck_run}")

    # 1) Seed 0, one run per case.
    truth = simulate_truth(seed=0)
    healthy = simulate_sensors(truth)
    print(f"\nSeed 0: RMSE / max error [m], and % of steps with reduced trust")
    print(f"{'case':<8} {'fixed trust':>14} {'D1 + inflate':>14} {'reduced':>8}")
    for ftype in CASES:
        sensors, _ = inject_fault(healthy, truth.t, ftype)
        e0 = position_error(truth, run_filter(sensors))
        adjusted, _ = run_with_d1(sensors, thr)
        e1 = position_error(truth, adjusted)
        print(f"{ftype:<8} {rmse(e0):6.2f} /{e0.max():6.2f} {rmse(e1):6.2f} /{e1.max():6.2f} "
              f"{100 * adjusted.reduced.mean():7.1f}%")

    # 2) Average over the validation seeds, both trust modes.
    #    (A development check only; reported results will use TEST_SEEDS.)
    print(f"\nMean RMSE [m] over {len(config.VAL_SEEDS)} validation seeds (% steps with reduced trust)")
    print(f"{'case':<8} {'fixed':>7} {'inflate':>17} {'skip':>17}")
    healthy_cost = 0.0
    for ftype in CASES:
        r0, r_inf, r_skip, red_inf, red_skip = [], [], [], [], []
        for seed in config.VAL_SEEDS:
            tr = simulate_truth(seed)
            s, _ = inject_fault(simulate_sensors(tr), tr.t, ftype)
            r0.append(rmse(position_error(tr, run_filter(s))))
            a, _ = run_with_d1(s, thr, mode="inflate")
            b, _ = run_with_d1(s, thr, mode="skip")
            r_inf.append(rmse(position_error(tr, a)))
            r_skip.append(rmse(position_error(tr, b)))
            red_inf.append(a.reduced.mean())
            red_skip.append(b.reduced.mean())
        print(f"{ftype:<8} {np.mean(r0):7.2f} {np.mean(r_inf):8.2f} ({100 * np.mean(red_inf):4.1f}%) "
              f"{np.mean(r_skip):8.2f} ({100 * np.mean(red_skip):4.1f}%)")
        if ftype == "none":
            healthy_cost = np.mean(r_inf) - np.mean(r0)

    # Sanity check: on healthy runs, trust adjustment must cost very little.
    assert healthy_cost < 0.5, "trust adjustment makes healthy runs much worse: check the detector!"
    print("\nSanity checks passed")

    _plot(thr, Path("results") / "trust_adjust_seed0.png")