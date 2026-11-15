"""
Shared plotting helpers, plus a quick look at NIS over time.

NIS (normalized innovation squared) is the filter's "surprise score":
how big the innovation was compared with how big the filter expected it
to be. For a healthy, well-tuned filter, NIS with 2 measured axes follows a
chi-square distribution with 2 degrees of freedom: average 2, and only 1%
of values above about 9.21. The detectors (Step 2.2) are built on this.
"""

from pathlib import Path

import numpy as np
from scipy.stats import chi2

from src import config
from src.estimator import run_filter
from src.faults import inject_fault
from src.simulator import simulate_sensors, simulate_truth


def nis_threshold(dof: int = 2, alpha: float = config.ALPHA) -> float:
    """Chi-square threshold that a healthy NIS exceeds only `alpha` of the time.

    Args:
        dof: degrees of freedom = number of measured axes (2 for x and y).
        alpha: allowed false-alarm probability per test (0.01 = 1%).

    Returns:
        Threshold value (unitless). For dof=2, alpha=0.01 this is about 9.21.
    """
    return float(chi2.ppf(1.0 - alpha, dof))


def shade_window(ax, t: np.ndarray, labels: np.ndarray) -> None:
    """Shade the fault window (where labels are True) in light red."""
    if labels.any():
        ax.axvspan(t[labels][0], t[labels][-1], color="red", alpha=0.12, label="fault window")


def _plot_nis(save_path: Path, seed: int = 0) -> None:
    """3 rows (healthy, bias, stuck) x 2 columns (velocity NIS, position-fix NIS)."""
    import matplotlib.pyplot as plt

    truth = simulate_truth(seed)
    healthy = simulate_sensors(truth)
    thr = nis_threshold()

    cases = ["none", "bias", "stuck"]
    fig, axes = plt.subplots(len(cases), 2, figsize=(15, 9), sharex=True)

    for row, ftype in enumerate(cases):
        sensors, labels = inject_fault(healthy, truth.t, ftype)
        res = run_filter(sensors)
        name = "healthy" if ftype == "none" else ftype

        ax = axes[row, 0]
        ax.plot(truth.t, res.nis_v, lw=0.7)
        ax.axhline(thr, color="k", ls="--", lw=1, label=f"99% threshold ({thr:.2f})")
        ax.axhline(2.0, color="green", ls=":", lw=1, label="healthy average (2)")
        shade_window(ax, truth.t, labels)
        ax.set_ylim(0, 25)
        ax.set_ylabel("velocity NIS")
        ax.set_title(f"{name}: velocity NIS (every step)")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)

        ax = axes[row, 1]
        has = ~np.isnan(res.nis_p)
        ax.plot(truth.t[has], res.nis_p[has], "o-", ms=4)
        ax.axhline(thr, color="k", ls="--", lw=1)
        shade_window(ax, truth.t, labels)
        ax.set_yscale("log")   # position NIS gets huge under faults; log scale keeps small values visible
        ax.set_ylabel("position-fix NIS (log)")
        ax.set_title(f"{name}: position-fix NIS (every 30 s)")
        ax.grid(True, alpha=0.3)

    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.show()


if __name__ == "__main__":
    thr = nis_threshold()
    print(f"Chi-square 99% threshold (2 axes): {thr:.2f}")

    truth = simulate_truth(seed=0)
    healthy = simulate_sensors(truth)

    print(f"{'case':<8} {'vel NIS mean':>13} {'in window':>10} {'% steps > thr':>14} {'max fix NIS':>12}")
    for ftype in ("none", "bias", "stuck"):
        sensors, labels = inject_fault(healthy, truth.t, ftype)
        res = run_filter(sensors)
        win = labels if labels.any() else np.zeros_like(labels)
        in_win = np.nanmean(res.nis_v[win]) if win.any() else float("nan")
        pct = 100 * np.nanmean(res.nis_v > thr)
        print(f"{ftype:<8} {np.nanmean(res.nis_v):>13.2f} {in_win:>10.2f} {pct:>13.1f}% {np.nanmax(res.nis_p):>12.1f}")

    _plot_nis(Path("results") / "nis_over_time.png")