"""
Metrics: score one run's detection and estimation against ground truth.

Detection metrics compare the detector's per-step flags with the true fault
labels. Each step falls into one of four boxes:

                      flagged      not flagged
    really faulty     TP (hit)     FN (miss)
    really healthy    FP (false    TN (correct
                      alarm)       silence)

  precision        = TP / (TP + FP)  "when it flags, how often is it right?"
  recall           = TP / (TP + FN)  "of the faulty steps, how many did it flag?"
  false-alarm rate = FP / (FP + TN)  "of the healthy steps, how many did it flag?"

We use these instead of plain accuracy: with 960 healthy and 240 faulty
steps, a detector that NEVER flags is already 80% "accurate".

Estimation metrics use the position error (distance estimate -> truth).

Note: these functions use the fault labels and the truth, so they are for
EVALUATION only. The filter and detectors never see them.
"""

import numpy as np

from src import config


def confusion_counts(flags: np.ndarray, labels: np.ndarray) -> dict[str, int]:
    """Count TP, FP, FN, TN over all steps.

    Args:
        flags: detector output, True = flagged, shape (N,).
        labels: true fault labels, True = faulty, shape (N,).
    """
    return {"tp": int(np.sum(flags & labels)),
            "fp": int(np.sum(flags & ~labels)),
            "fn": int(np.sum(~flags & labels)),
            "tn": int(np.sum(~flags & ~labels))}


def _ratio(num: int, den: int) -> float:
    """num / den, or NaN when the denominator is 0 (metric undefined)."""
    return num / den if den > 0 else float("nan")


def detection_delay(t: np.ndarray, flags: np.ndarray, labels: np.ndarray) -> float:
    """Seconds from fault onset to the first flag inside the fault window.

    Returns NaN if the fault was never flagged inside the window (a miss),
    or if the run has no fault at all.
    """
    hits = np.flatnonzero(flags & labels)
    if len(hits) == 0:
        return float("nan")
    return float(t[hits[0]] - t[labels][0])


def after_fault_mask(t: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """True for every step after the fault window has ended (all False if no fault)."""
    if not labels.any():
        return np.zeros_like(labels)
    return t > t[labels][-1]


def eval_window_mask(t: np.ndarray, labels: np.ndarray,
                     recovery_s: float = config.EVAL_RECOVERY_S) -> np.ndarray:
    """Fault window plus a recovery period of `recovery_s` seconds after it.

    This is where faults do their damage, so the RMSE here shows the effect
    of trust adjustment more clearly than the whole-run RMSE (which is
    diluted by the long healthy part before the fault).
    """
    if not labels.any():
        return np.zeros_like(labels)
    t0, t1 = t[labels][0], t[labels][-1]
    return (t >= t0) & (t <= t1 + recovery_s)


def rmse(err: np.ndarray) -> float:
    """Root-mean-square of an error array [m] (NaN for an empty array)."""
    return float(np.sqrt(np.mean(err**2))) if len(err) else float("nan")


def evaluate_run(t: np.ndarray, labels: np.ndarray, flags: np.ndarray | None,
                 err: np.ndarray) -> dict[str, float]:
    """All metrics for one run.

    Args:
        t: time of each step [s], shape (N,).
        labels: true fault labels, shape (N,). All False for a healthy run.
        flags: detector flags, shape (N,); None for a fixed-trust run
            (then only the estimation metrics are filled in).
        err: position error of the filter being scored [m], shape (N,).

    Returns:
        Dict with:
          precision, recall, false_alarm_rate (fractions 0..1, NaN if undefined),
          after_fault_flag_rate: fraction of steps AFTER the fault that are
              flagged. Kept apart because the fix rule keeps flagging while
              the estimate is still wrong, although the sensor has recovered.
              These steps are ALSO counted as false alarms in false_alarm_rate.
          delay_s: detection delay [s], NaN if missed / no fault,
          detected: 1.0 if flagged inside the fault window, 0.0 if not, NaN if no fault,
          rmse_m, max_err_m: whole run [m],
          rmse_fault_m: RMSE over the fault window + recovery period [m] (NaN if no fault).
    """
    out: dict[str, float] = {
        "rmse_m": rmse(err),
        "max_err_m": float(np.max(err)),
        "rmse_fault_m": rmse(err[eval_window_mask(t, labels)]) if labels.any() else float("nan"),
    }
    if flags is None:
        return out

    c = confusion_counts(flags, labels)
    after = after_fault_mask(t, labels)
    delay = detection_delay(t, flags, labels)
    out.update({
        "precision": _ratio(c["tp"], c["tp"] + c["fp"]),
        "recall": _ratio(c["tp"], c["tp"] + c["fn"]),
        "false_alarm_rate": _ratio(c["fp"], c["fp"] + c["tn"]),
        "after_fault_flag_rate": _ratio(int(np.sum(flags & after)), int(np.sum(after))),
        "delay_s": delay,
        "detected": (0.0 if np.isnan(delay) else 1.0) if labels.any() else float("nan"),
    })
    return out


# ----------------------------------------------------------------------
# Self-test with tiny hand-made examples (answers worked out by hand)
# ----------------------------------------------------------------------
def _self_test() -> None:
    """Check every metric on a 10-step toy run where we know the right answers."""
    t = np.arange(10) * 0.5                                  # 0.0, 0.5, ..., 4.5 s
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0], bool)  # fault at steps 3..6 (1.5 s to 3.0 s)
    flags = np.array([1, 0, 0, 0, 1, 1, 0, 1, 1, 0], bool)
    # Step by step: TP = steps 4,5 -> 2 ; FN = steps 3,6 -> 2 ;
    #               FP = steps 0,7,8 -> 3 ; TN = steps 1,2,9 -> 3
    assert confusion_counts(flags, labels) == {"tp": 2, "fp": 3, "fn": 2, "tn": 3}

    err = np.array([1, 1, 1, 2, 4, 4, 2, 1, 1, 1], float)
    m = evaluate_run(t, labels, flags, err)
    assert np.isclose(m["precision"], 2 / 5)          # 2 right out of 5 flags
    assert np.isclose(m["recall"], 2 / 4)             # 2 of 4 faulty steps caught
    assert np.isclose(m["false_alarm_rate"], 3 / 6)   # 3 of 6 healthy steps flagged
    assert np.isclose(m["after_fault_flag_rate"], 2 / 3)  # steps 7,8,9 after the fault; 7,8 flagged
    assert np.isclose(m["delay_s"], 0.5)              # onset at 1.5 s, first hit at 2.0 s
    assert m["detected"] == 1.0
    assert np.isclose(m["max_err_m"], 4.0)
    assert np.isclose(m["rmse_m"], np.sqrt(np.mean(err**2)))

    # A healthy run: recall and delay are undefined (no faulty steps), not 0.
    healthy = evaluate_run(t, np.zeros(10, bool), flags, err)
    assert np.isnan(healthy["recall"]) and np.isnan(healthy["delay_s"]) and np.isnan(healthy["detected"])
    assert np.isclose(healthy["false_alarm_rate"], 5 / 10)

    # A detector that never flags: precision undefined, recall 0, missed.
    silent = evaluate_run(t, labels, np.zeros(10, bool), err)
    assert np.isnan(silent["precision"]) and silent["recall"] == 0.0 and silent["detected"] == 0.0
    print("Self-test passed (toy example matches hand-worked answers)")


if __name__ == "__main__":
    _self_test()

    # Real example: seed 0, D1 + trust adjustment (C3), one run per case.
    from src.detectors import calibrate_d1, collect_healthy_scores, run_d1
    from src.estimator import position_error, run_filter
    from src.faults import FAULT_TYPES, inject_fault
    from src.simulator import simulate_sensors, simulate_truth

    thr = calibrate_d1(collect_healthy_scores(config.VAL_SEEDS), use_window=config.D1_USE_WINDOW)
    truth = simulate_truth(seed=0)
    healthy = simulate_sensors(truth)

    # Short column names so the table fits in the terminal.
    columns = {"precision": "prec", "recall": "recall", "false_alarm_rate": "FA rate",
               "after_fault_flag_rate": "after-FA", "delay_s": "delay[s]", "rmse_m": "RMSE",
               "max_err_m": "max err", "rmse_fault_m": "RMSE flt"}
    print(f"\nSeed 0, D1 + trust adjustment (fault window {config.FAULT_ONSET_S:.0f}-"
          f"{config.FAULT_ONSET_S + config.FAULT_DURATION_S:.0f} s, recovery period "
          f"{config.EVAL_RECOVERY_S:.0f} s; errors in m)")
    print(f"{'case':<8}" + "".join(f"{c:>9}" for c in columns.values()))
    for ftype in ("none",) + FAULT_TYPES:
        sensors, labels = inject_fault(healthy, truth.t, ftype)
        flags = run_d1(sensors, run_filter(sensors), thr)["any"]   # D1 on the fixed-trust reference
        err = position_error(truth, run_filter(sensors, flags=flags))
        m = evaluate_run(truth.t, labels, flags, err)
        print(f"{ftype:<8}" + "".join(f"{m[k]:>9.2f}" for k in columns))