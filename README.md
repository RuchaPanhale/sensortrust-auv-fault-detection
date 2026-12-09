# SensorTrust

**Sensor fault detection and reliability-aware state estimation for a simulated underwater vehicle**

*MS termination project · Rucha Abhay Panhale · Advisor: Prof. Shiqi Zhang · Binghamton University, State University of New York · December 2026*

Underwater vehicles cannot use GPS while submerged. They estimate their position by integrating a velocity sensor (such as a Doppler velocity log), corrected by occasional position fixes. If the velocity sensor starts to fail, the position estimate drifts away from the truth, sometimes without any obvious warning.

SensorTrust asks:

> **When a vehicle's velocity sensor becomes unreliable, can we detect the problem and reduce that sensor's influence so that the vehicle keeps a more accurate estimate of its position?**

The project builds a full simulation pipeline in Python. It compares a **statistical detector** (D1, based on the Kalman filter's own consistency tests) with a **learned detector** (D2, an Isolation Forest). Both are judged on what matters downstream: **position error**, at the **same false-alarm rate**, on **50 untouched test runs**.

---

## Key results (50 test runs per row)

| Fault (default condition) | Fixed trust | D1 + trust adjustment | D2 + trust adjustment |
|---|---|---|---|
| Healthy sensor | 1.31 m | 1.42 m | 1.49 m |
| Gradual bias | 6.03 m | **3.49 m** (−42%) | **3.38 m** (−44%) |
| Stuck reading | 13.81 m | **5.69 m** (−59%) | **6.21 m** (−55%) |
| Missing data | 4.22 m | 4.09 m | 4.11 m |

*Mean whole-run position RMSE (root-mean-square error). Both detectors are calibrated to about 1% false alarms on healthy runs. Measured on the test runs: D1 1.3%, D2 1.1%.*

- **Detection works.** Reducing trust in a flagged sensor cuts the position error by **40–60%** for bias and stuck faults. Both detectors beat the fixed-trust filter in **50 of 50** runs (Wilcoxon signed-rank test, p < 0.0001).
- **Machine learning does not win.** On the default bias, D1 and D2 are statistically indistinguishable (p = 0.24). D1 is clearly better for fast bias (5.84 vs 7.61 m), late bias (3.81 vs 5.49 m) and the default stuck fault (50/50 runs each). D2 is better only for a very slow bias (2.60 vs 2.78 m).
- **Why D2 falls behind:** it detects "bias **plus a U-turn**" rather than bias. In the default condition, 47 of its 49 detections first happen during a U-turn. When the fault happens on a straight leg, D2 catches **3/50** runs, while D1 catches **36/50**.
- **False alarms are not free.** On healthy runs, trust adjustment costs a small but statistically real amount of accuracy (+0.04 m for D1, +0.07 m for D2, median).

![Position error over time](results/final_error_over_time.png)
*Position error on one test run (seed 1000, the first test seed, not hand-picked). Fixed trust is grey; D1 is blue; D2 is dashed. Red bands are the fault windows, grey bars mark U-turns.*

---

## How it works

```mermaid
flowchart LR
    A[Simulator<br/>lawnmower route,<br/>ground truth] --> B[Noisy sensors<br/>velocity every 0.5 s,<br/>position fix every 30 s]
    B --> C[Fault injection<br/>bias / stuck / missing]
    C --> D[Reference Kalman filter<br/>fixed trust]
    D -- innovations, NIS --> E{Detector<br/>D1 statistical<br/>or D2 Isolation Forest}
    E -- flags --> F[Trust-adjusted<br/>Kalman filter<br/>R_v x 100 while flagged]
    C --> F
    F --> G[Evaluation vs ground truth<br/>RMSE, detection, Wilcoxon]
```

| Component | What it does |
|---|---|
| **Simulator** (`src/simulator.py`) | 2D vehicle on a lawnmower survey route: 6 straight legs of 100 m joined by smooth half-circle U-turns, one slow leg (0.6 m/s instead of 1.0 m/s), 600 s at Δt = 0.5 s. Velocity sensor noise is 0.05 m/s per axis. Position fixes have 2 m noise per axis and arrive every 30 s. |
| **Faults** (`src/faults.py`) | **Bias**: grows at 0.002 m/s per second, reaching 0.24 m/s after 120 s. **Stuck**: the reading freezes at its value at fault onset. **Missing**: no data (NaN). Default fault: onset 150 s, duration 120 s. Fault labels are used **only** for scoring. |
| **Kalman filter** (`src/estimator.py`) | Linear filter with state [px, py, vx, vy], a constant-velocity model and white-noise acceleration (q = 0.001 m²/s³). It records the innovation, its covariance S and the **NIS** (normalized innovation squared) at every update. On a healthy run (seed 0) the filter is consistent: mean velocity NIS 2.30 and position-fix NIS 2.04, against a theoretical 2. |
| **D1 – statistical detector** (`src/detectors.py`) | Rules on the filter's own surprise scores: per-step velocity NIS, position-fix NIS (catches the slowly growing bias that the filter "absorbs"), 3 identical readings in a row (stuck), and NaN readings (missing). Thresholds are calibrated on 100 healthy validation runs to 1% false alarms. |
| **D2 – learned detector** (`src/features.py`, `src/detectors.py`) | Isolation Forest (200 trees, scikit-learn) on 8 features computed over a 10 s sliding window: mean and max NIS, mean innovation per axis, reading jitter, largest jump, identical-reading run length, latest position-fix NIS. Trained **only on healthy runs**, with its threshold calibrated to 1% false alarms. It shares the simple stuck and missing rules with D1 (see below). |
| **Trust adjustment** (`src/estimator.py`) | While a sensor is flagged, its noise R_v is multiplied by 100, so the sensor is treated as 10× noisier: the filter still listens, but much less. Trust is restored only after 10 calm steps (hysteresis). The decision at step k uses the flag from step k−1, so there is no peeking. |
| **Metrics** (`src/metrics.py`) | Precision, recall, false-alarm rate, after-fault flag rate, detection delay, RMSE, max error, and RMSE over the fault window plus 120 s of recovery. A hand-checked self-test covers every metric. |
| **Experiments** (`experiments/`) | 5 conditions × 4 methods × 50 test runs, paired comparisons and Wilcoxon signed-rank tests, final figures and tables. |

### Configurations compared

| | Sensor | Estimator |
|---|---|---|
| **C1** | healthy | fixed trust |
| **C2** | faulty | fixed trust (no protection) |
| **C3** | faulty | **D1** + trust adjustment |
| **C4** | faulty | **D2** + trust adjustment |
| extra | faulty | pure D2 (Isolation Forest without the stuck rule) |

---

## Design decisions worth knowing

These came out of the experiments rather than being planned up front. They are part of the results.

1. **Textbook thresholds do not give textbook false-alarm rates.** The chi-square 99% thresholds flagged **20%** of healthy steps instead of 1%. The cause is U-turns: the constant-velocity model cannot predict a turn, so the filter's surprise is naturally higher there. All thresholds are therefore **calibrated on separate healthy validation runs**. We used 100 runs, because 30 gave unstable tails.
2. **Detectors watch a separate fixed-trust reference filter.** The first version let the detector watch the *adjusted* filter, which caused a runaway feedback loop. One false alarm on a turn reduced trust, the filter lagged the turn, the next readings looked more surprising, and more flags followed. Healthy false alarms jumped from 1% to 15.6%. With a reference filter, detection stays exactly as calibrated.
3. **D1's windowed NIS-sum test was switched off, but kept in the code** (`D1_USE_WINDOW = False`). It caught nothing the other rules missed, fired mainly on U-turns, and used up false-alarm budget that the position-fix rule needed. This ablation is documented.
4. **D2 gets the same simple stuck and missing rules as D1.** An Isolation Forest can only split between the smallest and largest values seen in training. On healthy runs, "identical readings in a row" is *always* 1, so the forest can never use that feature, and a frozen sensor ("too quiet") is never seen in training. Pure D2 catches only 58% of stuck faults (10.27 m vs 6.21 m with the rule). Giving both detectors the same trivial rules makes the comparison isolate what the *learned* part adds. Pure D2 is still reported as an extra row.
5. **R_v inflation instead of skipping readings.** Ignoring flagged readings completely was worse than doing nothing for bias (7.32 m vs 5.94 m on validation runs), because trust stays reduced long after a fault and skipping discards healthy data too.
6. **Strictly separated random seeds:**

   | Seeds | Used for |
   |---|---|
   | 0–49 | training D2 (healthy runs) |
   | 100–199 | calibrating thresholds (healthy runs) |
   | 300–319 | development checks |
   | **1000–1049** | **final results only, run once at the end** |

   This mattered. On development runs, D2 seemed to beat D1 on the default bias (p = 0.02). On the untouched test runs the difference disappeared (p = 0.24).

---

## Results in more detail

### Every condition (change in RMSE vs fixed trust)

![Effect of detection in every condition](results/final_conditions.png)

| Condition | Fault | Fixed | D1 | D2 | Better detector (Wilcoxon) |
|---|---|---|---|---|---|
| default | bias | 6.03 | 3.49 | 3.38 | no difference (p = 0.24) |
| default | stuck | 13.81 | 5.69 | 6.21 | D1 (50/50, p < 0.0001) |
| default | missing | 4.22 | 4.09 | 4.11 | D1 (p = 0.003) |
| bias rate 0.001 (slow) | bias | 3.26 | 2.78 | 2.60 | D2 (33/50, p = 0.002) |
| bias rate 0.005 (fast) | bias | 14.64 | 5.84 | 7.61 | D1 (50/50, p < 0.0001) |
| onset 300 s (late) | bias | 5.90 | 3.81 | 5.49 | D1 (50/50, p < 0.0001) |
| onset 300 s | stuck | 3.38 | 2.10 | 2.13 | no difference (p = 0.65) |
| onset 300 s | missing | 1.99 | 2.06 | 2.08 | no difference |
| duration 60 s (short) | bias | 2.01 | 2.11 | 2.08 | no difference (bias too small to detect) |
| duration 60 s | stuck | 2.16 | 1.83 | 1.94 | D1 (p = 0.03) |
| duration 60 s | missing | 1.72 | 1.80 | 1.85 | no difference |

*Mean whole-run RMSE in metres over 50 test runs. Full tables, including standard deviations, detection rates, delays and all 36 Wilcoxon tests, are in [`results/final_tables.md`](results/final_tables.md).*

### What the experiments taught us

- **The gain comes mostly from faster recovery, not from preventing the error.** A slow bias is detected late, after a median of 90–100 s in a 120 s fault, so most of the drift has already happened. But once trust is reduced, the filter's own uncertainty grows, and it starts listening to the position fixes again. Without detection, the filter stays overconfident and takes minutes to recover.
- **What helps recovery depends on what the fault broke.** D1 keeps trust reduced after a fault, while its position-fix rule still sees a large error. That helps after a stuck fault, where the remaining error is in *position*, but hurts after a bias, where the remaining error is in *velocity* and the sensor is honest again.
- **Detection cannot create information.** During a stuck fault on a U-turn, no velocity source is correct, so the maximum error (about 31 m) is the same with or without detection. Detection shortens the damage; it cannot avoid it.
- **U-turns dominate everything.** The constant-velocity model is wrong on turns. That single fact explains the uncalibrated false alarms, the switched-off window rule, D2's threshold, and D2's dependence on fault timing.

| Bias onset | Fault window has a U-turn | D1 detected | D2 detected | D2 first flags on a U-turn |
|---|---|---|---|---|
| 150 s | yes | 48/50 | 49/50 | 47/49 |
| 300 s | no | 36/50 | **3/50** | 0/3 |

*D2's threshold (0.621) is set by healthy U-turns. On straight legs a bias only lifts its score to about 0.50–0.57; on a turn it reaches about 0.68.*

---

## Repository structure

```
sensortrust/
├── src/
│   ├── config.py          # every tunable number in one place (noise, faults, thresholds, seeds)
│   ├── simulator.py       # route, ground truth, noisy sensors
│   ├── faults.py          # bias / stuck / missing injection + labels
│   ├── estimator.py       # Kalman filter + trust adjustment
│   ├── features.py        # sliding-window features for D2
│   ├── detectors.py       # D1 (statistical) and D2 (Isolation Forest), calibration
│   ├── metrics.py         # detection and position-error metrics (+ self-test)
│   └── plotting.py        # NIS plots and shared helpers
├── experiments/
│   ├── run_experiments.py # all conditions × methods × seeds, Wilcoxon tests (--final = test seeds)
│   ├── make_figures.py    # final report figures and tables
│   ├── trust_demo.py      # demo: fixed trust vs D1 + trust adjustment
│   └── d2_demo.py         # demo: train D2 and compare its detection with D1
├── results/               # generated figures (.png), CSVs and final_tables.md
├── requirements.txt
└── README.md
```

---

## Getting started

Requires **Python 3.11+**. Developed on macOS (Apple Silicon); it uses only standard scientific Python packages.

```bash
git clone https://github.com/RuchaPanhale/sensortrust-auv-fault-detection.git
cd sensortrust-auv-fault-detection
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy, scipy, matplotlib, pandas, scikit-learn
```

Run every command from the project folder with `python -m ...`, so the `src` imports work.

### Reproduce the final results

```bash
python -m experiments.run_experiments --final   # 50 test seeds × 5 conditions × 4 methods (~1.5 min on an M2)
python -m experiments.make_figures              # final figures + results/final_tables.md (~30 s)
```

Every run is seeded (`numpy.random.default_rng`), so the numbers above are reproduced exactly.

### Explore step by step

| Command | What you see |
|---|---|
| `python -m src.simulator` | true path, noisy readings, dead-reckoning drift |
| `python -m src.estimator` | Kalman filter on a healthy run (RMSE, NIS consistency) |
| `python -m src.faults` | the damage each fault does to a fixed-trust filter |
| `python -m src.plotting` | NIS over time: why bias is "absorbed" and stuck is "too quiet" |
| `python -m src.detectors` | D1 thresholds: textbook vs calibrated, with and without the window rule |
| `python -m src.features` | the 8 D2 features on healthy, bias and stuck runs |
| `python -m src.metrics` | metric self-test + one scored example |
| `python -m experiments.trust_demo` | fixed trust vs D1 + trust adjustment, inflate vs skip |
| `python -m experiments.d2_demo` | D2 training, calibration and detection vs D1 |
| `python -m experiments.run_experiments` | the full comparison on development seeds |

---

## Limitations

- **Simulation only:** one 2D route, a linear Kalman filter and abstract position fixes. There are no ocean currents, acoustics or real sensor data.
- **One fault per run**, on the velocity sensor only. Position fixes are assumed healthy.
- **The constant-velocity model struggles on U-turns.** A turn-aware model would change the false-alarm picture for both detectors.
- **D2's settings were not tuned** (10 s window, 200 trees, fixed feature list). Other learned detectors might behave differently.
- **Recovery is not fault-type aware:** the same trust rule is used after every fault.
- **The position-fix interval was fixed at 30 s.** Changing it would require recalibrating D1 and retraining D2.

## Future work

- A turn-aware motion model (e.g. coordinated turn) to reduce surprises on U-turns.
- Estimating the bias inside the filter (state augmentation) instead of only down-weighting the sensor.
- Recovery logic that depends on what the fault broke, e.g. inflating the position uncertainty after a detected fault.
- Anomaly detectors that handle "extreme in a new way" signals better than Isolation Forest.

---

## References

1. R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems," *Journal of Basic Engineering*, 82(1), 35–45, 1960. [doi:10.1115/1.3662552](https://doi.org/10.1115/1.3662552)
2. Y. Bar-Shalom, X. R. Li, T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001.
3. F. T. Liu, K. M. Ting, Z.-H. Zhou, "Isolation Forest," *Proc. IEEE ICDM*, 413–422, 2008. [doi:10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17)
4. J. Sternby, E. Thormarker, M. Liljenstam, "Anomaly Detection Forest," *ECAI 2020*, FAIA vol. 325, 1507–1514, 2020. [doi:10.3233/FAIA200258](https://doi.org/10.3233/FAIA200258)
5. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR* 12, 2825–2830, 2011.

Built with Python, NumPy, SciPy, pandas, Matplotlib and scikit-learn.