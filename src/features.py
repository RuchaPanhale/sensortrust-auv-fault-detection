"""
Window features for the learned detector D2 (Isolation Forest).

At every step k we describe the last W steps (k-W+1 .. k) with a few
numbers ("features"). D2 later learns what these numbers look like on
healthy runs and flags steps whose numbers look unusual.

Everything here is CAUSAL: the features at step k use only data up to and
including step k. They come from the same fixed-trust reference filter and
the same raw readings that D1 uses, so D1 and D2 see the same information.

Features (one row per step):
  nis_mean     mean velocity NIS in the window                 (unitless)
  nis_max      largest velocity NIS in the window              (unitless)
  innov_x      mean velocity innovation, x axis                [m/s]
  innov_y      mean velocity innovation, y axis                [m/s]
  diff_var     variance of the step-to-step change of the
               readings (both axes averaged)                   [(m/s)^2]
  diff_max     largest step-to-step change of the readings     [m/s]
  same_run     how many identical readings in a row, ending at k (count)
  fix_nis      most recent position-fix NIS (held until next fix) (unitless)
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.estimator import FilterResult, run_filter
from src.faults import FAULT_TYPES, inject_fault
from src.simulator import SensorData, simulate_sensors, simulate_truth

FEATURE_NAMES = ("nis_mean", "nis_max", "innov_x", "innov_y",
                 "diff_var", "diff_max", "same_run", "fix_nis")


def identical_run_length(vel: np.ndarray) -> np.ndarray:
    """Number of identical readings in a row, ending at each step.

    Example: readings a, b, b, b, c  ->  1, 1, 2, 3, 1.
    A missing reading (NaN) resets the count to 0.

    Args:
        vel: velocity readings [m/s], shape (N, 2).

    Returns:
        Run length per step, shape (N,).
    """
    n = len(vel)
    run = np.zeros(n)
    for k in range(n):
        if np.any(np.isnan(vel[k])):
            run[k] = 0
        elif k > 0 and np.array_equal(vel[k], vel[k - 1]):
            run[k] = run[k - 1] + 1
        else:
            run[k] = 1
    return run


def held_fix_nis(nis_p: np.ndarray) -> np.ndarray:
    """Most recent position-fix NIS at every step (0 before the first fix).

    Fixes arrive every 30 s; between fixes we keep the latest value, exactly
    like D1's fix rule.
    """
    return pd.Series(nis_p).ffill().fillna(0.0).to_numpy()


def window_features(sensors: SensorData, reference: FilterResult,
                    w: int = config.FEATURE_WINDOW_W) -> pd.DataFrame:
    """Compute the D2 features for every step of one run.

    The windows are "trailing": the row for step k summarises steps
    max(0, k-w+1) .. k. Early steps (k < w-1) use the shorter window that
    exists so far (min_periods=1), so every step gets a row.

    NaN handling: missing readings give NaN innovations; the rolling mean /
    max skip NaNs. If a whole window is NaN (long missing fault), the value
    stays NaN and is filled with 0 at the end. D2 does not need to detect
    missing readings from features: like D1, it gets a separate trivial
    "missing" rule in Step 3.2.

    Args:
        sensors: raw (possibly faulty) sensor data.
        reference: output of the FIXED-trust filter on the same data.
        w: window length [steps] (20 steps = 10 s).

    Returns:
        DataFrame with one row per step and columns FEATURE_NAMES.
    """
    roll = dict(window=w, min_periods=1)
    nis = pd.Series(reference.nis_v)
    innov = pd.DataFrame(reference.innov_v, columns=["x", "y"])
    # Step-to-step change of the readings. Using the CHANGE (not the readings
    # themselves) removes the true motion, so on a healthy run this mostly
    # measures sensor noise: var(diff) ~ 2 * SIGMA_V^2 = 0.005 (m/s)^2.
    diff = pd.DataFrame(np.diff(sensors.vel_meas, axis=0, prepend=np.nan), columns=["x", "y"])

    feats = pd.DataFrame({
        "nis_mean": nis.rolling(**roll).mean(),
        "nis_max": nis.rolling(**roll).max(),
        "innov_x": innov["x"].rolling(**roll).mean(),
        "innov_y": innov["y"].rolling(**roll).mean(),
        "diff_var": (diff["x"].rolling(**roll).var() + diff["y"].rolling(**roll).var()) / 2,
        "diff_max": diff.abs().max(axis=1).rolling(**roll).max(),
        "same_run": identical_run_length(sensors.vel_meas),
        "fix_nis": held_fix_nis(reference.nis_p),
    })
    return feats.fillna(0.0)[list(FEATURE_NAMES)]


# ----------------------------------------------------------------------
# Quick look
# ----------------------------------------------------------------------
def _plot_features(save_path: Path, seed: int = 0) -> None:
    """Each feature over time for healthy, bias and stuck (seed 0)."""
    import matplotlib.pyplot as plt
    from src.plotting import shade_window

    truth = simulate_truth(seed)
    healthy = simulate_sensors(truth)
    fig, axes = plt.subplots(len(FEATURE_NAMES), 1, figsize=(13, 14), sharex=True)
    for ftype, color in (("none", "grey"), ("bias", "tab:orange"), ("stuck", "tab:red")):
        sensors, labels = inject_fault(healthy, truth.t, ftype)
        feats = window_features(sensors, run_filter(sensors))
        for ax, name in zip(axes, FEATURE_NAMES):
            ax.plot(truth.t, feats[name], color=color, lw=1,
                    label="healthy" if ftype == "none" else ftype)
    for ax, name in zip(axes, FEATURE_NAMES):
        ax.axvspan(config.FAULT_ONSET_S, config.FAULT_ONSET_S + config.FAULT_DURATION_S,
                   color="red", alpha=0.08)
        ax.set_ylabel(name, fontsize=8)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("time [s]")
    fig.suptitle(f"D2 window features (W = {config.FEATURE_WINDOW_W} steps), seed {seed}; red band = fault window")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    truth = simulate_truth(seed=0)
    healthy = simulate_sensors(truth)

    # Average of each feature: healthy run vs. inside the fault window of each fault.
    rows = {}
    for ftype in ("none",) + FAULT_TYPES:
        sensors, labels = inject_fault(healthy, truth.t, ftype)
        feats = window_features(sensors, run_filter(sensors))
        if ftype == "none":
            rows["healthy (all)"] = feats.mean()
        else:
            rows[f"{ftype} (in window)"] = feats[labels].mean()
    table = pd.DataFrame(rows).T
    pd.set_option("display.width", 120)
    print(f"Seed 0: mean of each feature (W = {config.FEATURE_WINDOW_W} steps)")
    print(table.round(4).to_string())

    # Sanity checks: shape, no NaN, healthy noise level matches 2 * SIGMA_V^2,
    # and a healthy sensor never repeats a reading.
    feats = window_features(healthy, run_filter(healthy))
    assert feats.shape == (config.N_STEPS, len(FEATURE_NAMES)), "wrong feature table shape"
    assert not feats.isna().any().any(), "NaN left in features"
    expected = 2 * config.SIGMA_V**2
    assert abs(feats["diff_var"].median() - expected) < 0.3 * expected, "diff_var does not match sensor noise"
    assert feats["same_run"].max() == 1, "healthy readings should never repeat"
    print(f"\nSanity checks passed (healthy diff_var median {feats['diff_var'].median():.4f}, "
          f"expected ~{expected:.4f})")

    _plot_features(Path("results") / "d2_features_seed0.png")