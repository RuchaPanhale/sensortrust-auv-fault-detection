"""
Detectors: decide at every step whether the velocity sensor looks abnormal.

D1 (statistical baseline) combines simple rules, each grounded in what we
saw in Step 2.1. A step is flagged if ANY rule fires:

  step    - this step's velocity NIS is too big (sudden jump).
  window  - the sum of the last N velocity NIS values is too big
            (smaller surprises that keep coming).
  fix     - the most recent position-fix NIS is too big. This is the rule
            that catches the gradual bias, because the filter absorbs the
            bias in velocity and it only shows up as position drift.
  stuck   - the last few velocity readings are exactly identical. A real,
            noisy sensor practically never repeats a value exactly.
  missing - the reading is NaN (no data). Trivial, but counted so that
            detection metrics are defined for missing faults too.

The detector is written as a small object with a step() method that only
uses information up to the current step (no peeking ahead, no ground truth).
That way the same code can later run INSIDE the filter loop (Step 2.3),
where the flag changes how much the filter trusts the next readings.
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from src import config
from src.estimator import FilterResult, run_filter
from src.faults import FAULT_TYPES, inject_fault
from src.simulator import SensorData, simulate_sensors, simulate_truth

D1_RULES = ("step", "window", "fix", "stuck", "missing")


# ----------------------------------------------------------------------
# Thresholds
# ----------------------------------------------------------------------
@dataclass
class D1Thresholds:
    """Limits for the D1 rules (a rule fires when its score is ABOVE the limit).

    Attributes:
        step: per-step velocity NIS limit (unitless).
        window: limit for the sum of the last N velocity NIS values (unitless).
        fix: position-fix NIS limit (unitless).
        stuck_run: flag when this many readings in a row are identical (count).
    """
    step: float
    window: float
    fix: float
    stuck_run: int


def chi2_d1_thresholds(alpha: float = config.ALPHA,
                       n_window: int = config.NIS_WINDOW_N) -> D1Thresholds:
    """Textbook thresholds from the chi-square distribution.

    - A single NIS with 2 axes follows chi-square with 2 degrees of freedom.
    - A SUM of N independent NIS values follows chi-square with 2N degrees of
      freedom (degrees of freedom add up when you add independent chi-squares).
    These are starting values: Step 2.1 showed U-turns push the real healthy
    false-alarm rate above alpha, so the final values are tuned on VAL_SEEDS.

    Args:
        alpha: allowed false-alarm probability per test (0.01 = 1%).
        n_window: number of velocity NIS values in the windowed sum.
    """
    return D1Thresholds(
        step=float(chi2.ppf(1 - alpha, 2)),               # ~9.21
        window=float(chi2.ppf(1 - alpha, 2 * n_window)),  # ~37.57 for N = 10
        fix=float(chi2.ppf(1 - alpha, 2)),                # ~9.21
        stuck_run=config.STUCK_MIN_RUN,
    )


# ----------------------------------------------------------------------
# The detector (one step at a time)
# ----------------------------------------------------------------------
@dataclass
class D1Detector:
    """Statistical detector D1. Call step() once per time step, in order.

    It keeps a little memory between steps: the last N velocity NIS values,
    the latest position-fix NIS, and how many identical readings in a row
    it has seen.
    """
    thr: D1Thresholds
    n_window: int = config.NIS_WINDOW_N
    _recent_nis: deque = field(init=False, repr=False)
    _last_fix_nis: float = field(init=False, default=0.0, repr=False)
    _last_reading: np.ndarray | None = field(init=False, default=None, repr=False)
    _run: int = field(init=False, default=0, repr=False)

    def __post_init__(self) -> None:
        # deque with maxlen drops the oldest value automatically: a sliding window.
        self._recent_nis = deque(maxlen=self.n_window)

    def step(self, z_v: np.ndarray, nis_v: float, nis_p: float) -> dict[str, bool]:
        """Check one time step.

        Args:
            z_v: raw velocity reading this step [m/s], shape (2,); NaN if missing.
            nis_v: velocity NIS this step (NaN if no velocity update happened).
            nis_p: position-fix NIS this step (NaN if no fix arrived).

        Returns:
            Dict rule name -> True if that rule fires this step.
        """
        missing = bool(np.any(np.isnan(z_v)))

        # (d) stuck: count identical readings in a row. Exact equality is fine
        # here: two noisy floats are essentially never bit-for-bit equal.
        if missing:
            self._run, self._last_reading = 0, None
        elif self._last_reading is not None and np.array_equal(z_v, self._last_reading):
            self._run += 1
        else:
            self._run = 1
        if not missing:
            self._last_reading = z_v.copy()
        stuck = self._run >= self.thr.stuck_run

        # (a) per-step test: one big surprise.
        step = (not np.isnan(nis_v)) and nis_v > self.thr.step

        # (b) windowed test: add up the last N surprises. Small surprises that
        # keep coming add up, even if no single one crosses the per-step limit.
        # Only test when the window is full of real values (no NaN gaps).
        self._recent_nis.append(nis_v)
        window_full = len(self._recent_nis) == self.n_window and not np.any(np.isnan(self._recent_nis))
        window = window_full and float(np.sum(self._recent_nis)) > self.thr.window

        # (c) position-fix test. Fixes arrive only every 30 s, so we keep the
        # LATEST fix NIS and its verdict holds until the next fix arrives.
        if not np.isnan(nis_p):
            self._last_fix_nis = nis_p
        fix = self._last_fix_nis > self.thr.fix

        return {"step": bool(step), "window": bool(window), "fix": bool(fix),
                "stuck": bool(stuck), "missing": missing}


def run_d1(sensors: SensorData, result: FilterResult,
           thr: D1Thresholds | None = None) -> dict[str, np.ndarray]:
    """Run D1 over a whole (already filtered) run, step by step.

    Note: here the filter ran with FIXED trust, so the flags do not feed back
    into the filter. That feedback is Step 2.3.

    Args:
        sensors: sensor data the filter used (raw readings needed for 'stuck').
        result: filter output (velocity and position-fix NIS).
        thr: thresholds; defaults to the chi-square values.

    Returns:
        Dict rule name -> boolean array shape (N,), plus "any" = OR of all rules.
    """
    det = D1Detector(thr or chi2_d1_thresholds())
    n = len(sensors.vel_meas)
    flags = {name: np.zeros(n, dtype=bool) for name in D1_RULES}
    for k in range(n):
        out = det.step(sensors.vel_meas[k], result.nis_v[k], result.nis_p[k])
        for name in D1_RULES:
            flags[name][k] = out[name]
    flags["any"] = np.any([flags[name] for name in D1_RULES], axis=0)
    return flags


def first_detection_delay(t: np.ndarray, flags: np.ndarray, labels: np.ndarray) -> float:
    """Seconds from fault onset to the first flag inside the fault window (NaN if missed)."""
    hits = np.flatnonzero(flags & labels)
    if len(hits) == 0:
        return float("nan")
    return float(t[hits[0]] - t[labels][0])


# ----------------------------------------------------------------------
# Quick look
# ----------------------------------------------------------------------
def _plot_d1_flags(save_path: Path, seed: int = 0) -> None:
    """One row per case (healthy, bias, stuck, missing): which rule fired when."""
    import matplotlib.pyplot as plt
    from src.plotting import shade_window

    truth = simulate_truth(seed)
    healthy = simulate_sensors(truth)
    cases = ("none",) + FAULT_TYPES
    fig, axes = plt.subplots(len(cases), 1, figsize=(13, 9), sharex=True)

    for ax, ftype in zip(axes, cases):
        sensors, labels = inject_fault(healthy, truth.t, ftype)
        flags = run_d1(sensors, run_filter(sensors))
        rows = D1_RULES + ("any",)
        for i, name in enumerate(rows):
            on = flags[name]
            # One horizontal "strip" per rule: a dot at every flagged step.
            ax.plot(truth.t[on], np.full(on.sum(), i), "|", ms=8)
        shade_window(ax, truth.t, labels)
        ax.set_yticks(range(len(rows)), rows)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlim(0, config.DURATION)
        ax.set_title("healthy" if ftype == "none" else ftype, loc="left")
        ax.grid(True, axis="x", alpha=0.3)
    axes[-1].set_xlabel("time [s]")
    fig.suptitle(f"D1 flags per rule (chi-square thresholds, seed {seed})")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    thr = chi2_d1_thresholds()
    print(f"Thresholds: step {thr.step:.2f}, window(N={config.NIS_WINDOW_N}) {thr.window:.2f}, "
          f"fix {thr.fix:.2f}, stuck run {thr.stuck_run}")

    # 1) Seed 0: what does each rule do for each fault?
    truth = simulate_truth(seed=0)
    healthy = simulate_sensors(truth)
    print(f"\nSeed 0 (fault window = {int(inject_fault(healthy, truth.t, 'bias')[1].sum())} steps)")
    print("Numbers = flagged steps inside window / outside window")
    print(f"{'case':<8}" + "".join(f"{r:>11}" for r in D1_RULES + ("any",)) + f"{'delay [s]':>11}")
    for ftype in ("none",) + FAULT_TYPES:
        sensors, labels = inject_fault(healthy, truth.t, ftype)
        flags = run_d1(sensors, run_filter(sensors))
        cells = "".join(f"{int((flags[r] & labels).sum()):>5}/{int((flags[r] & ~labels).sum()):<5}"
                        for r in D1_RULES + ("any",))
        delay = first_detection_delay(truth.t, flags["any"], labels)
        print(f"{ftype:<8}{cells}{delay:>11.1f}")

    # 2) Healthy false-alarm rate per rule over the validation seeds.
    #    (Measuring only, NOT tuning yet: that is the next step.)
    counts = {r: 0 for r in D1_RULES + ("any",)}
    total = 0
    for seed in config.VAL_SEEDS:
        tr = simulate_truth(seed)
        s = simulate_sensors(tr)
        flags = run_d1(s, run_filter(s))
        for r in counts:
            counts[r] += int(flags[r].sum())
        total += len(tr.t)
    print(f"\nHealthy false-alarm rate over {len(config.VAL_SEEDS)} validation seeds "
          f"(target {100 * config.TARGET_FALSE_ALARM:.0f}%):")
    print("  " + "  ".join(f"{r} {100 * counts[r] / total:.2f}%" for r in counts))

    # Sanity checks: healthy readings must never look stuck or missing.
    assert counts["stuck"] == 0 and counts["missing"] == 0, "healthy run flagged as stuck/missing!"
    print("Sanity checks passed")

    _plot_d1_flags(Path("results") / "d1_flags_seed0.png")