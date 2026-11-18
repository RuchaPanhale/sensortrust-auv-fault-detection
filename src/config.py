"""
SensorTrust configuration: every tunable number lives here.

Rule: no other file should contain "magic numbers" for time step, noise,
faults or detector settings. Import them from here instead, e.g.
    from src import config
    dt = config.DT
"""

# ----------------------------------------------------------------------
# Time
# ----------------------------------------------------------------------
DT: float = 0.5            # time step between samples [s]
DURATION: float = 600.0    # length of one run [s]
N_STEPS: int = int(round(DURATION / DT))   # number of steps per run (1200)

# ----------------------------------------------------------------------
# Vehicle motion (simulator)
# ----------------------------------------------------------------------
CRUISE_SPEED: float = 1.0   # normal forward speed [m/s]
SLOW_SPEED: float = 0.6     # speed on one leg, so the route has a speed change [m/s]
SIM_ACCEL_STD: float = 0.01 # small random acceleration so motion isn't perfectly smooth [m/s^2]

# ----------------------------------------------------------------------
# Route (lawnmower survey pattern)
# ----------------------------------------------------------------------
LEG_LENGTH: float = 100.0     # length of each straight survey leg [m]
LEG_SPACING: float = 25.0     # sideways distance between legs [m]; turn radius = half of this
N_LEGS: int = 6               # number of straight legs
SLOW_LEG_INDEX: int = 2       # this leg (0 = first) is driven at SLOW_SPEED
SPEED_GAIN: float = 0.5       # how quickly the vehicle moves toward its target speed [1/s]
MAX_ACCEL: float = 0.05       # limit on along-track speed change [m/s^2]

# ----------------------------------------------------------------------
# Sensors
# ----------------------------------------------------------------------
SIGMA_V: float = 0.05          # velocity sensor noise, per axis [m/s]
SIGMA_P: float = 2.0           # position-fix noise, per axis [m]
FIX_INTERVAL_S: float = 30.0   # time between position fixes [s]
FIX_EVERY_N_STEPS: int = int(round(FIX_INTERVAL_S / DT))  # = 60 steps

# ----------------------------------------------------------------------
# Kalman filter
# ----------------------------------------------------------------------
# Process noise intensity q for the constant-velocity model [m^2/s^3].
# It says "how much the filter expects the velocity to wander by itself".
# Starting value only: we tune it in Step 1.4 so that healthy NIS is about 2.
Q_ACCEL: float = 0.001

# ----------------------------------------------------------------------
# Faults (velocity sensor)
# ----------------------------------------------------------------------
FAULT_ONSET_S: float = 150.0      # when the fault starts [s]
FAULT_DURATION_S: float = 120.0   # how long it lasts [s]
BIAS_RATE: float = 0.002          # gradual bias growth [m/s per second]
BIAS_AXIS: int = 0                # bias on x-axis only (0 = x, 1 = y); simpler to analyse

# ----------------------------------------------------------------------
# Detectors
# ----------------------------------------------------------------------
ALPHA: float = 0.01           # per-test significance level (99% chi-square thresholds)
NIS_WINDOW_N: int = 10        # D1 windowed test: sum of last N velocity NIS values
STUCK_MIN_RUN: int = 3        # D1 stuck rule: flag after this many identical readings in a row
FEATURE_WINDOW_W: int = 20    # D2 Isolation Forest: sliding window length [steps]
TARGET_FALSE_ALARM: float = 0.01  # both detectors tuned to flag ~1% of healthy steps
D1_USE_WINDOW: bool = False   # D1 window rule switched off (kept in code; see learning notes, Step 2.2b)
D2_USE_STUCK_RULE: bool = True   # D2 also gets D1's "identical readings" rule (decision 2026-11-17: B main, pure D2 as extra row)

# ----------------------------------------------------------------------
# Trust adjustment
# ----------------------------------------------------------------------
R_INFLATION_K: float = 100.0  # multiply velocity noise R_v by this when the sensor is flagged
RECOVERY_M: int = 10          # consecutive normal windows needed before trust is restored
EVAL_RECOVERY_S: float = 120.0  # metrics: RMSE also measured over fault window + this many seconds after it [s]
TRUST_MODE: str = "inflate"   # "inflate" (multiply R_v by R_INFLATION_K) or "skip" (ignore flagged readings)

# ----------------------------------------------------------------------
# Random seeds (separate ranges so training, tuning and testing never overlap)
# ----------------------------------------------------------------------
TRAIN_SEEDS = range(0, 50)        # healthy runs used to train D2
VAL_SEEDS = range(100, 200)       # healthy runs used to set detector thresholds (100 runs: stable 1% tail, see Step 2.5)
TEST_SEEDS = range(1000, 1050)    # runs used for all reported results


def _sanity_check() -> None:
    """Quick checks that the settings fit together."""
    assert abs(N_STEPS * DT - DURATION) < 1e-9, "DURATION must be a multiple of DT"
    assert abs(FIX_EVERY_N_STEPS * DT - FIX_INTERVAL_S) < 1e-9, "FIX_INTERVAL_S must be a multiple of DT"
    assert FAULT_ONSET_S + FAULT_DURATION_S <= DURATION, "fault must end before the run ends"
    # Seed ranges must not overlap, otherwise test results would be biased.
    assert not set(TRAIN_SEEDS) & set(VAL_SEEDS)
    assert not set(VAL_SEEDS) & set(TEST_SEEDS)
    assert not set(TRAIN_SEEDS) & set(TEST_SEEDS)


if __name__ == "__main__":
    _sanity_check()
    print("Config OK")
    print(f"  dt = {DT} s, duration = {DURATION} s -> {N_STEPS} steps")
    print(f"  position fix every {FIX_INTERVAL_S} s -> every {FIX_EVERY_N_STEPS} steps")
    print(f"  fault: onset {FAULT_ONSET_S} s, duration {FAULT_DURATION_S} s")
    print(f"  bias after full duration = {BIAS_RATE * FAULT_DURATION_S:.2f} m/s")