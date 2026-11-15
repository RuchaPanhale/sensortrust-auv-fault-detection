"""
Simulator: builds the vehicle's route and produces ground truth.

Ground truth = the TRUE position and velocity of the vehicle at every time
step. Later steps add noisy sensors on top of this, and every error we
report is measured against it.

The route is a "lawnmower" survey: straight legs joined by half-circle
U-turns. We use smooth half-circle turns instead of sharp corners because a
sharp corner would make the velocity jump instantly, which no real vehicle
can do and which would confuse the Kalman filter later.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src import config


# ----------------------------------------------------------------------
# Route description
# ----------------------------------------------------------------------
@dataclass
class Segment:
    """One piece of the route: either a straight line or a circular arc.

    Attributes:
        kind: "line" or "arc".
        length: length of the segment [m].
        speed: target speed on this segment [m/s].
        start: (line only) start point [m], shape (2,).
        direction: (line only) unit vector of travel, shape (2,).
        center: (arc only) centre of the circle [m], shape (2,).
        radius: (arc only) radius [m].
        theta0: (arc only) starting angle on the circle [rad].
        turn: (arc only) +1 = counter-clockwise (left), -1 = clockwise (right).
    """
    kind: str
    length: float
    speed: float
    start: np.ndarray | None = None
    direction: np.ndarray | None = None
    center: np.ndarray | None = None
    radius: float = 0.0
    theta0: float = 0.0
    turn: int = 0


def build_route() -> list[Segment]:
    """Build the lawnmower route from the settings in config.py.

    Legs alternate between travelling in +x and -x, stacked upward in y.
    Between legs there is a half-circle U-turn of radius LEG_SPACING / 2.

    Returns:
        List of Segments in the order the vehicle drives them.
    """
    L = config.LEG_LENGTH
    r = config.LEG_SPACING / 2.0
    segments: list[Segment] = []

    for i in range(config.N_LEGS):
        y = i * config.LEG_SPACING
        speed = config.SLOW_SPEED if i == config.SLOW_LEG_INDEX else config.CRUISE_SPEED
        going_right = (i % 2 == 0)

        # Straight leg
        if going_right:
            start, direction = np.array([0.0, y]), np.array([1.0, 0.0])
        else:
            start, direction = np.array([L, y]), np.array([-1.0, 0.0])
        segments.append(Segment(kind="line", length=L, speed=speed,
                                start=start, direction=direction))

        # U-turn up to the next leg (not after the last leg)
        if i < config.N_LEGS - 1:
            if going_right:
                # End of leg is at (L, y). Turn left (counter-clockwise) around (L, y + r).
                center, theta0, turn = np.array([L, y + r]), -np.pi / 2, +1
            else:
                # End of leg is at (0, y). Turn right (clockwise) around (0, y + r).
                center, theta0, turn = np.array([0.0, y + r]), 3 * np.pi / 2, -1
            segments.append(Segment(kind="arc", length=np.pi * r,
                                    speed=config.CRUISE_SPEED, center=center,
                                    radius=r, theta0=theta0, turn=turn))
    return segments


def route_length(route: list[Segment]) -> float:
    """Total length of the route [m]."""
    return float(sum(seg.length for seg in route))


def point_on_route(route: list[Segment], s: float) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Find where the vehicle is after travelling distance s along the route.

    Args:
        route: list of Segments from build_route().
        s: distance travelled along the route from the start [m].

    Returns:
        position: (x, y) [m], shape (2,).
        tangent: unit vector of the direction of travel, shape (2,).
        target_speed: target speed of the segment we are on [m/s].
        seg_index: index of that segment in the route list.
    """
    for idx, seg in enumerate(route):
        if s <= seg.length or idx == len(route) - 1:
            s_local = min(s, seg.length)
            if seg.kind == "line":
                pos = seg.start + s_local * seg.direction
                tangent = seg.direction.copy()
            else:
                # Angle grows (left turn) or shrinks (right turn) as we move along the arc.
                theta = seg.theta0 + seg.turn * s_local / seg.radius
                pos = seg.center + seg.radius * np.array([np.cos(theta), np.sin(theta)])
                # Direction of travel on a circle is perpendicular to the radius.
                tangent = seg.turn * np.array([-np.sin(theta), np.cos(theta)])
            return pos, tangent, seg.speed, idx
        s -= seg.length
    raise RuntimeError("unreachable")


# ----------------------------------------------------------------------
# Ground truth
# ----------------------------------------------------------------------
@dataclass
class TruthRun:
    """Ground truth for one simulated run.

    Attributes:
        t: time of each step [s], shape (N,).
        pos: true position (px, py) [m], shape (N, 2).
        vel: true velocity (vx, vy) [m/s], shape (N, 2).
        speed: true along-track speed [m/s], shape (N,).
        seg_index: which route segment the vehicle is on, shape (N,).
        seed: random seed used for this run.
    """
    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    speed: np.ndarray
    seg_index: np.ndarray
    seed: int


def simulate_truth(seed: int) -> TruthRun:
    """Drive the vehicle along the route and record its true motion.

    At each step the speed moves smoothly toward the target speed of the
    current segment (limited to MAX_ACCEL), plus a small random acceleration
    so the motion is not perfectly regular. The vehicle then moves forward
    along the route by speed * dt.

    Args:
        seed: random seed, so the same seed always gives the same run.

    Returns:
        TruthRun with N_STEPS samples spaced DT seconds apart.
    """
    rng = np.random.default_rng(seed)
    route = build_route()
    n, dt = config.N_STEPS, config.DT

    t = np.arange(n) * dt
    pos = np.zeros((n, 2))
    vel = np.zeros((n, 2))
    speed = np.zeros(n)
    seg_index = np.zeros(n, dtype=int)

    s = 0.0                      # distance travelled along the route [m]
    v = config.CRUISE_SPEED      # current speed [m/s]; start already cruising

    for k in range(n):
        p, tangent, target, idx = point_on_route(route, s)
        pos[k], vel[k], speed[k], seg_index[k] = p, v * tangent, v, idx

        # Speed update: pull toward target speed, but never faster than MAX_ACCEL,
        # so speed changes are gradual like a real vehicle.
        accel = np.clip(config.SPEED_GAIN * (target - v), -config.MAX_ACCEL, config.MAX_ACCEL)
        accel += rng.normal(0.0, config.SIM_ACCEL_STD)   # small random wobble
        v = max(v + accel * dt, 0.0)
        s += v * dt

    return TruthRun(t=t, pos=pos, vel=vel, speed=speed, seg_index=seg_index, seed=seed)


# ----------------------------------------------------------------------
# Sensors
# ----------------------------------------------------------------------
@dataclass
class SensorData:
    """Noisy sensor readings for one run (what the vehicle actually "sees").

    Attributes:
        vel_meas: velocity sensor readings (vx, vy) [m/s], shape (N, 2).
            One reading every step.
        pos_fix: position fixes (px, py) [m], shape (N, 2).
            NaN at steps where no fix arrives.
        has_fix: True at steps where a position fix arrives, shape (N,).
    """
    vel_meas: np.ndarray
    pos_fix: np.ndarray
    has_fix: np.ndarray


def simulate_sensors(truth: TruthRun) -> SensorData:
    """Add sensor noise to the ground truth.

    Velocity sensor: true velocity + Gaussian noise (std SIGMA_V per axis),
    every step. Position fix: true position + Gaussian noise (std SIGMA_P per
    axis), only every FIX_EVERY_N_STEPS steps (including step 0, so the
    filter can start from a fix).

    Args:
        truth: ground truth from simulate_truth().

    Returns:
        SensorData for the same run.
    """
    # Use a separate random stream for sensor noise, built from the same seed.
    # (seed, 1) gives different numbers from the motion wobble (which used seed
    # alone), but is still fully reproducible.
    rng = np.random.default_rng((truth.seed, 1))
    n = len(truth.t)

    vel_meas = truth.vel + rng.normal(0.0, config.SIGMA_V, size=(n, 2))

    has_fix = (np.arange(n) % config.FIX_EVERY_N_STEPS) == 0
    pos_fix = np.full((n, 2), np.nan)   # NaN = "no fix at this step"
    pos_fix[has_fix] = truth.pos[has_fix] + rng.normal(0.0, config.SIGMA_P, size=(int(has_fix.sum()), 2))

    return SensorData(vel_meas=vel_meas, pos_fix=pos_fix, has_fix=has_fix)


def dead_reckoning(sensors: SensorData, start_pos: np.ndarray) -> np.ndarray:
    """Estimate position by adding up velocity readings only (no fixes, no filter).

    This is the naive approach a vehicle would use without position fixes:
    position[k+1] = position[k] + velocity_reading[k] * dt.
    We use it only to show why fixes and a filter are needed.

    Args:
        sensors: noisy sensor data.
        start_pos: known starting position [m], shape (2,).

    Returns:
        Dead-reckoned positions [m], shape (N, 2).
    """
    steps = sensors.vel_meas * config.DT            # displacement each step [m]
    pos = np.zeros_like(steps)
    pos[0] = start_pos
    pos[1:] = start_pos + np.cumsum(steps[:-1], axis=0)
    return pos


# ----------------------------------------------------------------------
# Quick look: run this file directly to check truth and sensors
# ----------------------------------------------------------------------
def _plot_run(truth: TruthRun, sensors: SensorData, dr_pos: np.ndarray, save_path: Path) -> None:
    """Three panels: path with fixes, vx readings vs truth, dead-reckoning error."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # 1) Path: truth, position fixes, dead reckoning
    ax = axes[0]
    ax.plot(truth.pos[:, 0], truth.pos[:, 1], lw=1.5, label="true path")
    ax.plot(dr_pos[:, 0], dr_pos[:, 1], "--", lw=1, label="dead reckoning")
    fixes = sensors.pos_fix[sensors.has_fix]
    ax.plot(fixes[:, 0], fixes[:, 1], "kx", ms=7, label="position fixes")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Path, fixes and dead reckoning")
    ax.set_aspect("equal")
    ax.legend(loc="center", fontsize=8)
    ax.grid(True, alpha=0.3)

    # 2) Velocity sensor vs truth (x axis)
    ax = axes[1]
    ax.plot(truth.t, sensors.vel_meas[:, 0], ".", ms=2, alpha=0.5, label="vx reading")
    ax.plot(truth.t, truth.vel[:, 0], lw=1.5, label="true vx")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("vx [m/s]")
    ax.set_title("Velocity sensor (x) vs truth")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3) Dead-reckoning position error over time
    ax = axes[2]
    dr_err = np.linalg.norm(dr_pos - truth.pos, axis=1)
    ax.plot(truth.t, dr_err)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [m]")
    ax.set_title("Dead-reckoning error (healthy sensor)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    truth = simulate_truth(seed=0)
    sensors = simulate_sensors(truth)
    dr_pos = dead_reckoning(sensors, start_pos=truth.pos[0])

    vel_err = sensors.vel_meas - truth.vel
    fix_err = sensors.pos_fix[sensors.has_fix] - truth.pos[sensors.has_fix]
    dr_err = np.linalg.norm(dr_pos - truth.pos, axis=1)

    print(f"Velocity readings: {len(sensors.vel_meas)}, "
          f"error std per axis = {vel_err.std(axis=0).round(3)} m/s (expected ~{config.SIGMA_V})")
    print(f"Position fixes: {int(sensors.has_fix.sum())}, "
          f"error std per axis = {fix_err.std(axis=0).round(2)} m (expected ~{config.SIGMA_P})")
    print(f"Dead-reckoning error: {dr_err[len(dr_err) // 2]:.2f} m at 300 s, {dr_err[-1]:.2f} m at the end")

    # Sanity checks: measured noise should be close to what config says.
    assert abs(vel_err.std() - config.SIGMA_V) < 0.2 * config.SIGMA_V, "velocity noise level is off"
    assert int(sensors.has_fix.sum()) == config.N_STEPS // config.FIX_EVERY_N_STEPS, "wrong number of fixes"
    assert np.all(np.isnan(sensors.pos_fix[~sensors.has_fix])), "fix values found at non-fix steps"
    print("Sanity checks passed")

    _plot_run(truth, sensors, dr_pos, Path("results") / "sensors_vs_truth.png")