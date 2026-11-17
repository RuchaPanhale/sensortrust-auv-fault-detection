"""
Estimator: linear Kalman filter that combines velocity readings and
position fixes into one best guess of the vehicle's position and velocity.

State x = [px, py, vx, vy]   (metres, metres, m/s, m/s)

Each step:
  1. PREDICT: move the state forward with a constant-velocity model and
     grow the uncertainty P (we are less sure after time passes).
  2. UPDATE with the velocity reading (every step).
  3. UPDATE with the position fix (only when one arrives).

At every update we also save the innovation (measurement minus prediction)
and its covariance S. The detectors are built on these.

Trust adjustment (Step 2.3): run_filter can take a per-step array of
detector flags. While the velocity sensor is "under suspicion", its noise
R_v is inflated by R_INFLATION_K (or its readings are skipped), so the
filter leans on its motion model and the position fixes instead.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src import config
from src.simulator import SensorData, TruthRun, simulate_sensors, simulate_truth


# ----------------------------------------------------------------------
# Model matrices
# ----------------------------------------------------------------------
def make_F(dt: float) -> np.ndarray:
    """State transition matrix for constant velocity.

    New position = old position + velocity * dt; velocity stays the same.
    """
    I2 = np.eye(2)
    Z2 = np.zeros((2, 2))
    return np.block([[I2, dt * I2],
                     [Z2, I2]])


def make_Q(dt: float, q: float) -> np.ndarray:
    """Process noise covariance for a white-noise-acceleration model.

    It says how much the true motion may differ from "constant velocity"
    in one step (turns, speed changes, wobble). Bigger q = the filter
    expects more unpredictable motion and trusts its prediction less.

    Args:
        dt: time step [s].
        q: acceleration noise intensity [m^2/s^3].
    """
    I2 = np.eye(2)
    return q * np.block([[dt**3 / 3 * I2, dt**2 / 2 * I2],
                         [dt**2 / 2 * I2, dt * I2]])


# Measurement matrices: which part of the state each sensor "looks at".
H_V = np.hstack([np.zeros((2, 2)), np.eye(2)])   # velocity sensor sees [vx, vy]
H_P = np.hstack([np.eye(2), np.zeros((2, 2))])   # position fix sees [px, py]


# ----------------------------------------------------------------------
# Kalman filter building blocks
# ----------------------------------------------------------------------
def kf_predict(x: np.ndarray, P: np.ndarray, F: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict step: move the state forward one time step.

    Returns:
        x_pred: predicted state, shape (4,).
        P_pred: predicted covariance, shape (4, 4). It grows by Q because
            uncertainty increases while we are not measuring.
    """
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred


def kf_update(x: np.ndarray, P: np.ndarray, z: np.ndarray, H: np.ndarray,
              R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Update step: correct the prediction using a measurement z.

    Args:
        x, P: predicted state (4,) and covariance (4, 4).
        z: measurement, shape (2,).
        H: measurement matrix, shape (2, 4).
        R: measurement noise covariance, shape (2, 2).

    Returns:
        x_new, P_new: corrected state and covariance.
        y: innovation = z - H x, the "surprise" [same units as z], shape (2,).
        S: innovation covariance = how big the surprise is expected to be, shape (2, 2).
        nis: normalized innovation squared = y^T S^-1 y (unitless).
    """
    y = z - H @ x                       # surprise: what we measured minus what we expected
    S = H @ P @ H.T + R                 # expected size of the surprise (prediction + sensor uncertainty)
    K = P @ H.T @ np.linalg.inv(S)      # Kalman gain: how much to move toward the measurement
    x_new = x + K @ y
    # Joseph form: algebraically the same as (I - K H) P, but stays symmetric
    # and positive even with rounding errors.
    I_KH = np.eye(len(x)) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    nis = float(y @ np.linalg.solve(S, y))
    return x_new, P_new, y, S, nis


# ----------------------------------------------------------------------
# Run the filter over a whole run
# ----------------------------------------------------------------------
@dataclass
class FilterResult:
    """Everything the filter produced for one run (N = number of steps).

    Attributes:
        x: estimated state [px, py, vx, vy] after all updates, shape (N, 4).
        P: state covariance after all updates, shape (N, 4, 4).
        innov_v: velocity innovation [m/s], shape (N, 2); NaN if no update.
        S_v: velocity innovation covariance, shape (N, 2, 2).
        nis_v: velocity NIS, shape (N,); NaN if no update.
        innov_p: position-fix innovation [m], shape (N, 2); NaN if no fix.
        S_p: position innovation covariance, shape (N, 2, 2).
        nis_p: position-fix NIS, shape (N,); NaN if no fix.
        reduced: True where trust in the velocity sensor was reduced, shape (N,).
            All False for the fixed-trust filter.
    """
    x: np.ndarray
    P: np.ndarray
    innov_v: np.ndarray
    S_v: np.ndarray
    nis_v: np.ndarray
    innov_p: np.ndarray
    S_p: np.ndarray
    nis_p: np.ndarray
    reduced: np.ndarray


def run_filter(sensors: SensorData, q: float = config.Q_ACCEL,
               flags: np.ndarray | None = None,
               mode: str = config.TRUST_MODE,
               k_inflate: float = config.R_INFLATION_K,
               recovery_m: int = config.RECOVERY_M) -> FilterResult:
    """Run the Kalman filter, with fixed trust or with trust adjustment.

    Step 0 initialises the state from the first position fix and the first
    velocity reading. From step 1 on: predict, then velocity update (if the
    reading is not NaN), then position update (if a fix arrives).

    Trust adjustment (only if `flags` is given):
      - The decision at step k uses the detector flag from step k-1, i.e.
        only information that existed before this step's update (no peeking;
        costs 0.5 s of delay).
      - A flag puts the sensor "under suspicion": R_v is multiplied by
        k_inflate (mode "inflate") or the reading is ignored (mode "skip").
      - Recovery (hysteresis): trust is restored only after `recovery_m`
        consecutive unflagged steps, so one quiet step in the middle of a
        fault does not switch trust back on.
      - Missing readings (NaN) are always skipped, flagged or not.

    Args:
        sensors: noisy readings from simulate_sensors() (possibly faulty).
        q: process noise intensity [m^2/s^3].
        flags: detector output, True = "sensor looks abnormal", shape (N,).
            None = fixed trust (the plain filter, configurations C1/C2).
        mode: "inflate" or "skip".
        k_inflate: factor for R_v while trust is reduced (mode "inflate").
        recovery_m: consecutive unflagged steps needed to restore trust.

    Returns:
        FilterResult with estimates, innovations, NIS and the reduced-trust mask.
    """
    if mode not in ("inflate", "skip"):
        raise ValueError(f"mode must be 'inflate' or 'skip', got {mode!r}")

    n, dt = len(sensors.vel_meas), config.DT
    F, Q = make_F(dt), make_Q(dt, q)
    R_v = config.SIGMA_V**2 * np.eye(2)
    R_p = config.SIGMA_P**2 * np.eye(2)

    xs = np.zeros((n, 4))
    Ps = np.zeros((n, 4, 4))
    innov_v = np.full((n, 2), np.nan)
    S_v = np.full((n, 2, 2), np.nan)
    nis_v = np.full(n, np.nan)
    innov_p = np.full((n, 2), np.nan)
    S_p = np.full((n, 2, 2), np.nan)
    nis_p = np.full(n, np.nan)
    reduced = np.zeros(n, dtype=bool)

    # Initialise from the first measurements, with matching uncertainty.
    x = np.concatenate([sensors.pos_fix[0], sensors.vel_meas[0]])
    P = np.diag([config.SIGMA_P**2, config.SIGMA_P**2, config.SIGMA_V**2, config.SIGMA_V**2])
    xs[0], Ps[0] = x, P

    suspicious = False   # is the velocity sensor currently under suspicion?
    calm_steps = 0       # unflagged steps in a row since the last flag

    for k in range(1, n):
        # --- Trust decision for this step (uses the flag from step k-1) ---
        if flags is not None:
            if flags[k - 1]:
                suspicious, calm_steps = True, 0
            elif suspicious:
                calm_steps += 1
                if calm_steps >= recovery_m:
                    suspicious = False       # enough calm steps: trust restored
        reduced[k] = suspicious

        x, P = kf_predict(x, P, F, Q)

        z_v = sensors.vel_meas[k]
        if not np.any(np.isnan(z_v)):          # missing readings (NaN) are skipped
            if not suspicious:
                x, P, innov_v[k], S_v[k], nis_v[k] = kf_update(x, P, z_v, H_V, R_v)
            elif mode == "inflate":
                # Bigger R_v -> smaller Kalman gain -> the reading barely moves the estimate.
                x, P, innov_v[k], S_v[k], nis_v[k] = kf_update(x, P, z_v, H_V, k_inflate * R_v)
            # mode == "skip": do nothing; the filter coasts on its prediction.

        if sensors.has_fix[k]:
            x, P, innov_p[k], S_p[k], nis_p[k] = kf_update(x, P, sensors.pos_fix[k], H_P, R_p)

        xs[k], Ps[k] = x, P

    return FilterResult(x=xs, P=Ps, innov_v=innov_v, S_v=S_v, nis_v=nis_v,
                        innov_p=innov_p, S_p=S_p, nis_p=nis_p, reduced=reduced)


def position_error(truth: TruthRun, result: FilterResult) -> np.ndarray:
    """Distance between estimated and true position at each step [m], shape (N,)."""
    return np.linalg.norm(result.x[:, :2] - truth.pos, axis=1)


# ----------------------------------------------------------------------
# Quick look
# ----------------------------------------------------------------------
def _plot_filter(truth: TruthRun, sensors: SensorData, result: FilterResult, save_path: Path) -> None:
    """Two panels: true vs estimated path, and position error over time."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(truth.pos[:, 0], truth.pos[:, 1], lw=2, label="true path")
    ax1.plot(result.x[:, 0], result.x[:, 1], "--", lw=1.2, label="Kalman estimate")
    fixes = sensors.pos_fix[sensors.has_fix]
    ax1.plot(fixes[:, 0], fixes[:, 1], "kx", ms=7, label="position fixes")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_title("True vs estimated path (healthy sensor)")
    ax1.set_aspect("equal")
    ax1.legend(loc="center", fontsize=8)
    ax1.grid(True, alpha=0.3)

    err = position_error(truth, result)
    sigma_pos = np.sqrt(result.P[:, 0, 0] + result.P[:, 1, 1])   # filter's own idea of its error
    ax2.plot(truth.t, err, label="actual position error")
    ax2.plot(truth.t, sigma_pos, "--", label="filter's expected error (from P)")
    for t_fix in truth.t[sensors.has_fix]:
        ax2.axvline(t_fix, color="grey", lw=0.5, alpha=0.4)
    ax2.set_xlabel("time [s]")
    ax2.set_ylabel("position error [m]")
    ax2.set_title("Position error over time (grey lines = fixes)")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    truth = simulate_truth(seed=0)
    sensors = simulate_sensors(truth)
    result = run_filter(sensors)

    err = position_error(truth, result)
    rmse = float(np.sqrt(np.mean(err**2)))
    print(f"Position RMSE: {rmse:.2f} m, max error: {err.max():.2f} m")
    print(f"Mean velocity NIS: {np.nanmean(result.nis_v):.2f} (ideal ~2)")
    print(f"Mean position-fix NIS: {np.nanmean(result.nis_p):.2f} (ideal ~2, only {int(sensors.has_fix.sum()) - 1} values)")

    # Sanity check: on a healthy run the error must stay small (bounded).
    assert err.max() < 5.0, "healthy-run position error is too large: something is wrong"
    print("Sanity checks passed")

    _plot_filter(truth, sensors, result, Path("results") / "kf_healthy.png")