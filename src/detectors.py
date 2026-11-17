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

Each rule first computes a SCORE (a number), then compares it with a
threshold. Keeping score and threshold separate lets us calibrate the
thresholds on healthy validation runs (calibrate_d1) using exactly the same
scores the detector uses.

The detector is a small object with a step() method that only uses
information up to the current step (no peeking ahead, no ground truth), so
the same code can later run INSIDE the filter loop (Step 2.3).
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.ensemble import IsolationForest

from src import config
from src.estimator import FilterResult, run_filter
from src.faults import FAULT_TYPES, inject_fault
from src.features import FEATURE_NAMES, identical_run_length, window_features
from src.metrics import detection_delay as first_detection_delay
from src.simulator import SensorData, simulate_sensors, simulate_truth

D1_RULES = ("step", "window", "fix", "stuck", "missing")
CALIBRATED_RULES = ("step", "window", "fix")   # rules whose thresholds are tuned on healthy data


# ----------------------------------------------------------------------
# Thresholds
# ----------------------------------------------------------------------
@dataclass
class D1Thresholds:
    """Limits for the D1 rules (a rule fires when its score is ABOVE the limit).

    Attributes:
        step: per-step velocity NIS limit (unitless).
        window: limit for the sum of the last N velocity NIS values (unitless).
            Set to infinity to switch the window rule off.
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
    Step 2.2 showed these give ~20% healthy false alarms (U-turns), so the
    thresholds actually used come from calibrate_d1().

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

    def score(self, z_v: np.ndarray, nis_v: float, nis_p: float) -> dict[str, float]:
        """Update the detector's memory with this step and return each rule's score.

        Must be called exactly once per step (step() calls it for you).

        Args:
            z_v: raw velocity reading this step [m/s], shape (2,); NaN if missing.
            nis_v: velocity NIS this step (NaN if no velocity update happened).
            nis_p: position-fix NIS this step (NaN if no fix arrived).

        Returns:
            Dict rule name -> score. NaN means "this rule cannot be tested
            this step" (NaN > threshold is always False, so it never fires).
        """
        missing = bool(np.any(np.isnan(z_v)))

        # stuck: count identical readings in a row. Exact equality is fine
        # here: two noisy floats are essentially never bit-for-bit equal.
        if missing:
            self._run, self._last_reading = 0, None
        elif self._last_reading is not None and np.array_equal(z_v, self._last_reading):
            self._run += 1
        else:
            self._run = 1
        if not missing:
            self._last_reading = z_v.copy()

        # window: sum of the last N velocity NIS, only when the window is
        # full of real values (no NaN gaps).
        self._recent_nis.append(nis_v)
        window_full = len(self._recent_nis) == self.n_window and not np.any(np.isnan(self._recent_nis))
        window_sum = float(np.sum(self._recent_nis)) if window_full else np.nan

        # fix: fixes arrive only every 30 s, so we keep the LATEST fix NIS;
        # its verdict holds until the next fix arrives.
        if not np.isnan(nis_p):
            self._last_fix_nis = nis_p

        return {"step": float(nis_v), "window": window_sum, "fix": self._last_fix_nis,
                "stuck": float(self._run), "missing": float(missing)}

    def step(self, z_v: np.ndarray, nis_v: float, nis_p: float) -> dict[str, bool]:
        """Check one time step: compute the scores, compare with the thresholds.

        Args: same as score().

        Returns:
            Dict rule name -> True if that rule fires this step.
        """
        s = self.score(z_v, nis_v, nis_p)
        return {"step": bool(s["step"] > self.thr.step),
                "window": bool(s["window"] > self.thr.window),
                "fix": bool(s["fix"] > self.thr.fix),
                "stuck": bool(s["stuck"] >= self.thr.stuck_run),
                "missing": bool(s["missing"] > 0)}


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


def run_d1_scores(sensors: SensorData, result: FilterResult) -> dict[str, np.ndarray]:
    """Like run_d1, but return each rule's SCORE per step instead of flags.

    Returns:
        Dict rule name -> float array shape (N,) (NaN where not testable).
    """
    det = D1Detector(chi2_d1_thresholds())   # thresholds are not used for scores
    n = len(sensors.vel_meas)
    scores = {name: np.full(n, np.nan) for name in D1_RULES}
    for k in range(n):
        out = det.score(sensors.vel_meas[k], result.nis_v[k], result.nis_p[k])
        for name in D1_RULES:
            scores[name][k] = out[name]
    return scores


# ----------------------------------------------------------------------
# Calibration on healthy validation runs
# ----------------------------------------------------------------------
def collect_healthy_scores(seeds=config.VAL_SEEDS) -> dict[str, np.ndarray]:
    """Run healthy (fault-free) runs and stack every step's D1 scores.

    Args:
        seeds: which runs to use (validation seeds, never test seeds).

    Returns:
        Dict rule name -> 1-D float array of scores from all runs together.
    """
    parts: dict[str, list[np.ndarray]] = {name: [] for name in D1_RULES}
    for seed in seeds:
        truth = simulate_truth(seed)
        sensors = simulate_sensors(truth)
        scores = run_d1_scores(sensors, run_filter(sensors))
        for name in D1_RULES:
            parts[name].append(scores[name])
    return {name: np.concatenate(parts[name]) for name in D1_RULES}


def _union_rate(scores: dict[str, np.ndarray], thr: D1Thresholds) -> float:
    """Fraction of healthy steps where at least one NIS rule fires."""
    fired = (scores["step"] > thr.step) | (scores["window"] > thr.window) | (scores["fix"] > thr.fix)
    return float(np.mean(fired))


def calibrate_d1(scores: dict[str, np.ndarray],
                 target: float = config.TARGET_FALSE_ALARM,
                 use_window: bool = True) -> D1Thresholds:
    """Choose D1 thresholds so that ~`target` of healthy steps are flagged in total.

    Idea: every calibrated rule gets the SAME tail fraction a, i.e. each
    threshold is the (1 - a) quantile of that rule's healthy scores. Each rule
    alone would then flag a fraction a of healthy steps. Because the rules
    sometimes fire on the same steps, the total ("any") is between a and 3a.
    We search for the a that makes the total exactly `target` (bisection:
    halve the search interval until it is tiny).

    stuck and missing are not calibrated: they never fire on healthy data.

    Args:
        scores: output of collect_healthy_scores().
        target: wanted total healthy false-alarm rate (0.01 = 1%).
        use_window: False switches the window rule off (threshold = infinity).

    Returns:
        Calibrated D1Thresholds.
    """
    def thresholds_for(a: float) -> D1Thresholds:
        q = 1.0 - a
        return D1Thresholds(
            step=float(np.nanquantile(scores["step"], q)),
            window=float(np.nanquantile(scores["window"], q)) if use_window else np.inf,
            fix=float(np.nanquantile(scores["fix"], q)),
            stuck_run=config.STUCK_MIN_RUN,
        )

    lo, hi = 0.0, target            # a can never be bigger than the total target
    for _ in range(40):             # 40 halvings: far more precise than we need
        mid = 0.5 * (lo + hi)
        if _union_rate(scores, thresholds_for(mid)) > target:
            hi = mid                # too many alarms -> smaller tail fraction
        else:
            lo = mid
    return thresholds_for(lo)


def false_alarm_rates(scores: dict[str, np.ndarray], thr: D1Thresholds) -> dict[str, float]:
    """Healthy false-alarm rate of each NIS rule and of their union (fractions)."""
    rates = {"step": float(np.mean(scores["step"] > thr.step)),
             "window": float(np.mean(scores["window"] > thr.window)),
             "fix": float(np.mean(scores["fix"] > thr.fix))}
    rates["any"] = _union_rate(scores, thr)
    return rates

# ----------------------------------------------------------------------
# D2: learned detector (Isolation Forest on window features)
# ----------------------------------------------------------------------
# Isolation Forest idea: build many random trees that split the data with
# random cuts. A point that is unusual gets "isolated" (ends up alone) after
# only a few cuts; a normal point sits in a crowd and needs many cuts. The
# average number of cuts becomes an anomaly score. We train it ONLY on
# healthy runs, so "unusual" means "unlike healthy driving".
D2_N_TREES: int = 200   # more trees = smoother scores; 200 is plenty for 8 features


def healthy_feature_table(seeds) -> pd.DataFrame:
    """Window features of every step of the healthy (fault-free) runs `seeds`."""
    parts = []
    for seed in seeds:
        sensors = simulate_sensors(simulate_truth(seed))
        parts.append(window_features(sensors, run_filter(sensors)))
    return pd.concat(parts, ignore_index=True)


def train_d2(seeds=config.TRAIN_SEEDS, random_state: int = 0) -> IsolationForest:
    """Fit an Isolation Forest on healthy training runs only.

    Args:
        seeds: healthy training runs (TRAIN_SEEDS; never validation or test seeds).
        random_state: seed for the forest's random cuts (reproducible).
    """
    X = healthy_feature_table(seeds)
    model = IsolationForest(n_estimators=D2_N_TREES, random_state=random_state)
    model.fit(X.to_numpy())
    return model


def d2_scores(model: IsolationForest, sensors: SensorData, reference: FilterResult) -> np.ndarray:
    """Anomaly score per step: HIGHER = more unusual (unitless).

    sklearn's score_samples() is higher for NORMAL points, so we flip the sign.
    """
    X = window_features(sensors, reference).to_numpy()
    return -model.score_samples(X)


def calibrate_d2(model: IsolationForest, seeds=config.VAL_SEEDS,
                 target: float = config.TARGET_FALSE_ALARM) -> float:
    """Threshold so that a fraction `target` of healthy validation steps is flagged.

    D2 has one score, so this is simply the (1 - target) quantile of the
    healthy validation scores (D1 needed bisection because it has 3 rules).
    The missing rule never fires on healthy runs, so it uses none of the budget.
    """
    scores = []
    for seed in seeds:
        sensors = simulate_sensors(simulate_truth(seed))
        scores.append(d2_scores(model, sensors, run_filter(sensors)))
    return float(np.quantile(np.concatenate(scores), 1.0 - target))


def run_d2(model: IsolationForest, threshold: float, sensors: SensorData,
           reference: FilterResult, use_stuck_rule: bool = config.D2_USE_STUCK_RULE) -> np.ndarray:
    """D2 flags per step: anomaly score above threshold, OR reading missing
    (OR, optionally, the same stuck rule D1 has).

    The missing rule is the same trivial rule D1 has, so both detectors
    handle NaN readings identically (fair comparison). The stuck rule is
    optional because the Isolation Forest itself cannot learn it: on healthy
    training runs "identical readings in a row" is ALWAYS 1, and a forest
    can only split on features that vary in its training data.

    Args:
        model: trained Isolation Forest.
        threshold: from calibrate_d2().
        sensors: raw (possibly faulty) sensor data.
        reference: FIXED-trust filter output on the same data.
        use_stuck_rule: also flag STUCK_MIN_RUN identical readings in a row.

    Returns:
        Boolean flags, shape (N,).
    """
    flagged = d2_scores(model, sensors, reference) > threshold
    flagged |= np.any(np.isnan(sensors.vel_meas), axis=1)              # missing rule
    if use_stuck_rule:
        flagged |= identical_run_length(sensors.vel_meas) >= config.STUCK_MIN_RUN
    return flagged

# ----------------------------------------------------------------------
# Quick look
# ----------------------------------------------------------------------
def _plot_d1_flags(thr: D1Thresholds, save_path: Path, seed: int = 0) -> None:
    """One row per case (healthy, bias, stuck, missing): which rule fired when."""
    import matplotlib.pyplot as plt
    from src.plotting import shade_window

    truth = simulate_truth(seed)
    healthy = simulate_sensors(truth)
    cases = ("none",) + FAULT_TYPES
    fig, axes = plt.subplots(len(cases), 1, figsize=(13, 9), sharex=True)

    for ax, ftype in zip(axes, cases):
        sensors, labels = inject_fault(healthy, truth.t, ftype)
        flags = run_d1(sensors, run_filter(sensors), thr)
        rows = D1_RULES + ("any",)
        for i, name in enumerate(rows):
            on = flags[name]
            # One horizontal "strip" per rule: a tick at every flagged step.
            ax.plot(truth.t[on], np.full(on.sum(), i), "|", ms=8)
        shade_window(ax, truth.t, labels)
        ax.set_yticks(range(len(rows)), rows)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlim(0, config.DURATION)
        ax.set_title("healthy" if ftype == "none" else ftype, loc="left")
        ax.grid(True, axis="x", alpha=0.3)
    axes[-1].set_xlabel("time [s]")
    fig.suptitle(f"D1 flags per rule (thresholds calibrated on validation seeds, seed {seed})")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()


def _detection_summary(thr: D1Thresholds, seeds=config.VAL_SEEDS) -> None:
    """Per fault type over the given seeds: runs detected, delay, which rules fired in the window."""
    for ftype in FAULT_TYPES:
        delays = []
        in_window = {name: 0 for name in CALIBRATED_RULES}
        for seed in seeds:
            truth = simulate_truth(seed)
            sensors, labels = inject_fault(simulate_sensors(truth), truth.t, ftype)
            flags = run_d1(sensors, run_filter(sensors), thr)
            delays.append(first_detection_delay(truth.t, flags["any"], labels))
            for name in in_window:
                in_window[name] += int((flags[name] & labels).sum())
        d = np.array(delays)
        found = int(np.sum(~np.isnan(d)))
        median = f"{np.nanmedian(d):6.1f}" if found else "   n/a"
        rules = ", ".join(f"{k} {v}" for k, v in in_window.items())
        print(f"    {ftype:<8} detected {found:>2}/{len(seeds)}  median delay {median} s   "
              f"in-window flags: {rules}")


if __name__ == "__main__":
    print(f"Collecting healthy D1 scores on {len(config.VAL_SEEDS)} validation seeds ...")
    healthy_scores = collect_healthy_scores(config.VAL_SEEDS)

    variants = {
        "chi-square (textbook)": chi2_d1_thresholds(),
        "calibrated, with window": calibrate_d1(healthy_scores, use_window=True),
        "calibrated, no window": calibrate_d1(healthy_scores, use_window=False),
    }

    print(f"\nThresholds and healthy false-alarm rates (target {100 * config.TARGET_FALSE_ALARM:.0f}%):")
    for name, thr in variants.items():
        fa = false_alarm_rates(healthy_scores, thr)
        print(f"  {name:<24} step {thr.step:6.2f}  window {thr.window:6.2f}  fix {thr.fix:6.2f}  | "
              + "  ".join(f"{k} {100 * v:5.2f}%" for k, v in fa.items()))

    # Faulty versions of the VALIDATION seeds. Using them for design choices
    # is fine; the test seeds stay untouched until the final experiments.
    for name in ("calibrated, with window", "calibrated, no window"):
        print(f"\nDetection on faulty validation runs, {name}:")
        _detection_summary(variants[name])

    # Sanity check: the calibrated total must hit the target closely.
    fa = false_alarm_rates(healthy_scores, variants["calibrated, with window"])
    assert abs(fa["any"] - config.TARGET_FALSE_ALARM) < 0.002, "calibration missed the target"
    print("\nSanity checks passed")

    _plot_d1_flags(variants["calibrated, with window"], Path("results") / "d1_flags_seed0.png")