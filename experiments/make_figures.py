"""
Final report figures and tables, made from the --final run on TEST_SEEDS.

Run AFTER:  python -m experiments.run_experiments --final
Then:       python -m experiments.make_figures

Produces (in results/):
  final_error_over_time.png  position error vs time, fixed / D1 / D2, one test run (seed 1000)
  final_conditions.png       RMSE change vs fixed trust (%) for D1 and D2, every condition and fault
  final_tables.md            markdown tables (RMSE ± std, detection, Wilcoxon, U-turn analysis)
                             ready to copy into the report
"""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.run_experiments import CONDITIONS, METHODS, run_method, setup_detectors
from src import config
from src.detectors import d2_scores, run_d1, run_d2
from src.estimator import position_error, run_filter
from src.faults import FAULT_TYPES, inject_fault
from src.simulator import simulate_sensors, simulate_truth

RESULTS = Path("results")
LABELS = {"fixed": "fixed trust", "d1": "D1 + trust adj.", "d2": "D2 + trust adj.",
          "d2_pure": "pure D2"}
EXAMPLE_SEED = 1000      # first test seed: an honest, not hand-picked, example


# Row order for tables and figures: conditions as defined in run_experiments
# (pandas' unstack would otherwise sort them alphabetically).
ROW_ORDER = [(c.name, case) for c in CONDITIONS for case in c.cases]


def on_u_turn(seg_index: np.ndarray) -> np.ndarray:
    """True where the vehicle is on a U-turn (odd route segments are arcs)."""
    return seg_index % 2 == 1


# ----------------------------------------------------------------------
# Figure 1: error over time for one test run
# ----------------------------------------------------------------------
def plot_error_over_time(thr_d1, model, thr_d2, save_path: Path, seed: int = EXAMPLE_SEED) -> None:
    """Position error vs time for healthy / bias / stuck / missing (default condition)."""
    import matplotlib.pyplot as plt

    truth = simulate_truth(seed)
    healthy = simulate_sensors(truth)
    turn = on_u_turn(truth.seg_index)
    cases = ("none",) + FAULT_TYPES
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for ax, case in zip(axes.flat, cases):
        sensors, labels = inject_fault(healthy, truth.t, case)
        reference = run_filter(sensors)
        for method, style in (("fixed", dict(color="grey", lw=1.2)), ("d1", dict(lw=1.4)),
                              ("d2", dict(lw=1.4, ls="--"))):
            result, _ = run_method(sensors, reference, method, thr_d1, model, thr_d2)
            ax.plot(truth.t, position_error(truth, result), label=LABELS[method], **style)
        if labels.any():
            ax.axvspan(truth.t[labels][0], truth.t[labels][-1], color="red", alpha=0.12, label="fault window")
        # Mark U-turns along the bottom: they explain many of the spikes and detections.
        ymax = ax.get_ylim()[1]
        ax.fill_between(truth.t, 0, 0.025 * ymax, where=turn, color="k", alpha=0.25,
                        step="mid", label="U-turn")
        ax.set_title("healthy" if case == "none" else case, loc="left")
        ax.set_ylabel("position error [m]")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    fig.suptitle(f"Position error over time, default condition, test seed {seed}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.close(fig)


# ----------------------------------------------------------------------
# Figure 2: change in RMSE vs fixed trust, every condition
# ----------------------------------------------------------------------
def plot_conditions(summary: pd.DataFrame, save_path: Path) -> None:
    """Horizontal bars: % change of mean RMSE vs fixed trust (negative = better), D1 and D2."""
    import matplotlib.pyplot as plt

    rmse = summary["rmse"].unstack("method").reindex(ROW_ORDER)
    rows = [(c, k) for c, k in ROW_ORDER if k != "none"]
    change = {m: [100 * (rmse.loc[r, m] / rmse.loc[r, "fixed"] - 1) for r in rows] for m in ("d1", "d2")}
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(y - 0.2, change["d1"], 0.4, label=LABELS["d1"])
    ax.barh(y + 0.2, change["d2"], 0.4, label=LABELS["d2"])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, [f"{c} / {k}" for c, k in rows])
    ax.invert_yaxis()
    ax.set_xlabel("change in mean RMSE vs fixed trust [%]  (negative = better)")
    ax.set_title(f"Effect of detection + trust adjustment, {len(config.TEST_SEEDS)} test runs per row")
    ax.legend()
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"Saved figure to {save_path}")
    plt.close(fig)


# ----------------------------------------------------------------------
# U-turn analysis: when do the detectors first catch the bias?
# ----------------------------------------------------------------------
def u_turn_analysis(thr_d1, model, thr_d2) -> pd.DataFrame:
    """For bias at onset 150 s (fault window contains a U-turn) and 300 s (it does not):
    how many test runs are detected, how many first detections happen ON a U-turn,
    and D2's highest score in the fault window on straight legs vs on turns."""
    rows = []
    for onset in (config.FAULT_ONSET_S, 300.0):
        found = {"d1": 0, "d2": 0}
        on_turn = {"d1": 0, "d2": 0}
        max_straight, max_turn = [], []
        for seed in config.TEST_SEEDS:
            truth = simulate_truth(seed)
            turn = on_u_turn(truth.seg_index)
            sensors, labels = inject_fault(simulate_sensors(truth), truth.t, "bias", onset_s=onset)
            reference = run_filter(sensors)
            flags = {"d1": run_d1(sensors, reference, thr_d1)["any"],
                     "d2": run_d2(model, thr_d2, sensors, reference)}
            for name, f in flags.items():
                hits = np.flatnonzero(f & labels)
                if len(hits):
                    found[name] += 1
                    on_turn[name] += int(turn[hits[0]])
            scores = d2_scores(model, sensors, reference)
            max_straight.append(scores[labels & ~turn].max())
            if (labels & turn).any():
                max_turn.append(scores[labels & turn].max())
        rows.append({"bias onset [s]": int(onset),
                     "fault window has a U-turn": bool(max_turn),
                     "D1 detected": f"{found['d1']}/{len(config.TEST_SEEDS)}",
                     "D1 first flag on a U-turn": f"{on_turn['d1']}/{found['d1']}",
                     "D2 detected": f"{found['d2']}/{len(config.TEST_SEEDS)}",
                     "D2 first flag on a U-turn": f"{on_turn['d2']}/{found['d2']}",
                     "D2 max score, straight": round(float(np.mean(max_straight)), 3),
                     "D2 max score, U-turn": round(float(np.mean(max_turn)), 3) if max_turn else np.nan,
                     "D2 threshold": round(thr_d2, 3)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------
def markdown_table(df: pd.DataFrame) -> str:
    """Turn a DataFrame into a markdown table (pandas' to_markdown would need
    the extra 'tabulate' package, so we build the few lines ourselves)."""
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule] + body)


def write_tables(summary: pd.DataFrame, tests: pd.DataFrame, uturn: pd.DataFrame, path: Path) -> None:
    """Write the report tables as markdown (copy-paste into the report)."""
    rmse = summary["rmse"].unstack("method").reindex(ROW_ORDER)[list(METHODS)]
    std = summary["rmse_std"].unstack("method").reindex(ROW_ORDER)[list(METHODS)]
    table1 = rmse.round(2).astype(str) + " ± " + std.round(2).astype(str)
    det = summary[["detected", "delay_med", "fa_rate", "after_fa"]].unstack("method").reindex(ROW_ORDER)
    table2 = det.loc[:, (slice(None), ["d1", "d2"])].round(3)
    table2.columns = [f"{metric} {m}" for metric, m in table2.columns]
    table3 = tests.copy()
    table3["p_value"] = table3["p_value"].map(lambda p: "< 0.0001" if p < 1e-4 else f"{p:.4f}")
    table3["median_diff_m"] = table3["median_diff_m"].round(3)

    with open(path, "w") as f:
        f.write(f"# Final results ({len(config.TEST_SEEDS)} test runs per row, seeds "
                f"{config.TEST_SEEDS.start}-{config.TEST_SEEDS.stop - 1})\n\n")
        f.write("## Table 1. Whole-run position RMSE [m], mean ± std\n\n")
        f.write(markdown_table(table1.reset_index()) + "\n\n")
        f.write("## Table 2. Detection: fraction of runs detected, median delay [s], "
                "false-alarm rate, after-fault flag rate\n\n")
        f.write(markdown_table(table2.reset_index()) + "\n\n")
        f.write("## Table 3. Paired Wilcoxon signed-rank tests on whole-run RMSE "
                "(wins = runs where the first method is better; negative median diff = first method better)\n\n")
        f.write(markdown_table(table3) + "\n\n")
        f.write("## Table 4. When is the bias detected? (U-turn analysis)\n\n")
        f.write(markdown_table(uturn) + "\n")
    print(f"Saved tables to {path}")


if __name__ == "__main__":
    summary_path = RESULTS / "final_summary.csv"
    assert summary_path.exists(), "run `python -m experiments.run_experiments --final` first"
    summary = pd.read_csv(summary_path, index_col=["condition", "case", "method"])
    tests = pd.read_csv(RESULTS / "final_wilcoxon.csv")

    print("Calibrating D1, training and calibrating D2 (same settings as the --final run) ...")
    thr_d1, model, thr_d2 = setup_detectors()

    plot_error_over_time(thr_d1, model, thr_d2, RESULTS / "final_error_over_time.png")
    plot_conditions(summary, RESULTS / "final_conditions.png")

    print("U-turn analysis on the test seeds ...")
    uturn = u_turn_analysis(thr_d1, model, thr_d2)
    pd.set_option("display.width", 160)
    print(uturn.to_string(index=False))

    write_tables(summary, tests, uturn, RESULTS / "final_tables.md")

    # Sanity check: the U-turn analysis must agree with the --final run's detection rates.
    det = summary["detected"]
    for onset, cond in ((150, "default"), (300, "onset_300")):
        row = uturn[uturn["bias onset [s]"] == onset].iloc[0]
        for name in ("d1", "d2"):
            n_found = int(row[f"{name.upper()} detected"].split("/")[0])
            assert np.isclose(n_found / len(config.TEST_SEEDS), det.loc[(cond, "bias", name)]), \
                f"U-turn analysis disagrees with the --final run ({name}, onset {onset})"
    print("Sanity checks passed")