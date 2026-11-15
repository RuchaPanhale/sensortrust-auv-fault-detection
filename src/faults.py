"""
Fault injection: break the velocity sensor on purpose.

Three fault types (all start at onset t0 and last for duration D):
  - "bias":    reading = truth + noise + b(t), with b(t) = rate * (t - t0),
               on one axis. Grows slowly, so early on it hides in the noise.
  - "stuck":   reading frozen at its value at t0. Only becomes wrong once the
               true velocity changes (e.g. in a turn).
  - "missing": reading = NaN (no data at all).

Every fault also returns a per-step label array (True = faulty). Labels are
used ONLY for evaluation (scoring the detectors), never by the filter or
detectors themselves, because a real vehicle would not know them.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from src import config
from src.simulator import SensorData, TruthRun, simulate_sensors, simulate_truth

FAULT_TYPES = ("bias", "stuck", "missing")


def fault_window(t: np.ndarray, onset_s: float, duration_s: float) -> np.ndarray:
    """Boolean mask of the steps inside the fault window [onset, onset + duration).

    Args:
        t: time of each step [s], shape (N,).
        onset_s: fault start time [s].
        duration_s: fault length [s].

    Returns:
        labels: True where the sensor is faulty, shape (N,).
    """
    return (t >= onset_s) & (t < onset_s + duration_s)


def inject_fault(sensors: SensorData, t: np.ndarray, fault_type: str,
                 onset_s: float = config.FAULT_ONSET_S,
                 duration_s: float = config.FAULT_DURATION_S,
                 bias_rate: float = config.BIAS_RATE,
                 bias_axis: int = config.BIAS_AXIS) -> tuple[SensorData, np.ndarray]:
    """Return a faulty copy of the sensor data plus the true fault labels.

    Only the velocity readings are changed; position fixes stay healthy
    (design decision: fixes are assumed reliable). The original `sensors`
    is not modified, so the same healthy data can be reused for every fault.

    Args:
        sensors: healthy sensor data from simulate_sensors().
        t: time of each step [s], shape (N,).
        fault_type: "none", "bias", "stuck" or "missing".
        onset_s: fault start time [s].
        duration_s: fault length [s].
        bias_rate: bias growth rate [m/s per second] (bias fault only).
        bias_axis: 0 = x, 1 = y (bias fault only).

    Returns:
        faulty: new SensorData with the fault applied.
        labels: True at faulty steps, shape (N,). All False for "none".
    """
    vel = sensors.vel_meas.copy()      # copy so the healthy data stays untouched
    labels = fault_window(t, onset_s, duration_s)

    if fault_type == "none":
        labels[:] = False
    elif fault_type == "bias":
        # Bias grows linearly from 0 at onset; the sensor recovers when the fault ends.
        vel[labels, bias_axis] += bias_rate * (t[labels] - onset_s)
    elif fault_type == "stuck":
        # Freeze every reading in the window at the first faulty reading.
        k0 = int(np.argmax(labels))     # index of the first True
        vel[labels] = vel[k0]
    elif fault_type == "missing":
        vel[labels] = np.nan            # the filter will skip these updates
    else:
        raise ValueError(f"unknown fault_type {fault_type!r}; use 'none' or one of {FAULT_TYPES}")

    return replace(sensors, vel_meas=vel), labels


# ----------------------------------------------------------------------
# Quick look: how much does each fault hurt the fixed-trust filter?
# ----------------------------------------------------------------------
def _plot_faults(truth: TruthRun, healthy: SensorData, save_path: Path) -> None:
    """Top row: vx readings for each fault. Bottom row: position error of the
    fixed-trust Kalman filter, healthy (grey) vs faulty (colour)."""
    import matplotlib.pyplot as plt
    from src.estimator import position_error, run_filter

    err_healthy = position_error(truth, run_filter(healthy))
    fig, axes = plt.subplots(2, 3, figsize=(17, 8), sharex=True)

    for col, ftype in enumerate(FAULT_TYPES):
        faulty, labels = inject_fault(healthy, truth.t, ftype)
        err = position_error(truth, run_filter(faulty))
        t0, t1 = truth.t[labels][0], truth.t[labels][-1]

        ax = axes[0, col]
        ax.plot(truth.t, faulty.vel_meas[:, 0], ".", ms=2, alpha=0.5, label="vx reading")
        ax.plot(truth.t, truth.vel[:, 0], lw=1.2, label="true vx")
        ax.axvspan(t0, t1, color="red", alpha=0.12, label="fault window")
        ax.set_title(f"{ftype}: velocity sensor (x)")
        ax.set_ylabel("vx [m/s]")
        ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, alpha=0.3)

        ax = axes[1, col]
        ax.plot(truth.t, err_healthy, color="grey", lw=1, label="healthy")
        ax.plot(truth.t, err, lw=1.5, label=f"{ftype} (fixed trust)")
        ax.axvspan(t0, t1, color="red", alpha=0.12)
        ax.set_title(f"{ftype}: position error")
        ax.set_xlabel("time [s]")
        ax.set_ylabel("position error [m]")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    from src.estimator import position_error, run_filter

    truth = simulate_truth(seed=0)
    healthy = simulate_sensors(truth)

    print(f"Fault window: {config.FAULT_ONSET_S:.0f} s to "
          f"{config.FAULT_ONSET_S + config.FAULT_DURATION_S:.0f} s")
    print(f"{'fault':<8} {'faulty steps':>12} {'RMSE [m]':>9} {'max err [m]':>12}")
    for ftype in ("none",) + FAULT_TYPES:
        faulty, labels = inject_fault(healthy, truth.t, ftype)
        err = position_error(truth, run_filter(faulty))
        rmse = float(np.sqrt(np.mean(err**2)))
        print(f"{ftype:<8} {int(labels.sum()):>12} {rmse:>9.2f} {err.max():>12.2f}")

        # Sanity checks: the healthy copy must never be changed by injection,
        # and readings outside the window must be untouched.
        assert np.array_equal(healthy.vel_meas[~labels], faulty.vel_meas[~labels])
    assert not np.any(np.isnan(healthy.vel_meas)), "healthy data was modified!"
    print("Sanity checks passed")

    _plot_faults(truth, healthy, Path("results") / "faults_fixed_trust.png")