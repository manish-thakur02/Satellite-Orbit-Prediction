# Satellite Orbit Prediction

**Scientific Computing · Numerical Analysis · Orbital Mechanics**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB) ![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243) ![SGP4](https://img.shields.io/badge/SGP4-Orbit%20Propagation-475569) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)

## Overview

A scientific computing project that predicts satellite trajectories by solving orbital differential equations and benchmarks four numerical integrators against SGP4 reference trajectories generated from authentic Two-Line Element (TLE) records. It investigates accuracy, computational cost, convergence, physical conservation and reconstruction from sparse observations.

Developed as an academic Numerical Analysis project, with numerical solvers and interpolation algorithms implemented using NumPy, reproducible experiments and an interactive Streamlit dashboard.

![3D satellite orbit comparison](figures/fig1_3d_orbit_comparison.png)

## Key features

- CelesTrak TLE acquisition, validation and reproducible offline fallback.
- Two-body gravity and Earth's J2 oblateness perturbation.
- Euler, Velocity Verlet, RK4 and adaptive Dormand–Prince RK45 implemented using NumPy.
- Convergence verification, energy and angular momentum analysis.
- Local Lagrange interpolation and natural cubic spline reconstruction.
- Interactive Plotly dashboard, CSV benchmarks and numerical regression tests.

## System architecture

```mermaid
flowchart TD
    A[CelesTrak TLE or historical snapshot] --> B[Validation and SGP4 propagation]
    B --> C[Reference ephemeris and initial state]
    C --> D[Two-body and J2 dynamics]
    D --> E[Euler / Verlet / RK4 / RK45]
    C --> F[Sparse observation sampling]
    F --> G[Lagrange and cubic spline reconstruction]
    C --> H[Accuracy and numerical validation]
    E --> H
    G --> H
    H --> I[Figures and benchmark CSVs]
    E --> J[Interactive dashboard]
```

## Mathematical model

The six-dimensional state consists of position and velocity. The governing equations are

$$
\dot{\mathbf r}=\mathbf v,\qquad \dot{\mathbf v}=-\frac{\mu\mathbf r}{\|\mathbf r\|^3}+\mathbf a_{J_2}(\mathbf r).
$$

The J2 term accounts for Earth's oblateness and can be disabled for the two-body model. Positions are in km, velocities in km/s and time in seconds.

| Numerical method | Formal global order | Purpose |
|---|---:|---|
| Forward Euler | 1 | Baseline explicit integrator |
| Velocity Verlet | 2 | Geometric integration and conservation |
| Classical RK4 | 4 | Accurate fixed-step integration |
| Dormand–Prince RK45 | 5 | Adaptive integration using an embedded fourth-order estimate |

RK45 uses a scaled RMS local error estimate:

$$
E=\sqrt{\frac{1}{6}\sum_{i=1}^{6}\left(\frac{e_i}{\mathrm{atol}_i+\mathrm{rtol}\max(|y_{n,i}|,|y_{n+1,i}^{(5)}|)}\right)^2}.
$$

A step is accepted when $E\leq1$, using the fifth-order state. All four solvers are implemented without SciPy's ODE solvers.

## Data and experimental setup

| Satellite | NORAD ID | Role |
|---|---:|---|
| International Space Station (ISS) | 25544 | Primary benchmark |
| Molniya 2-14 | 8195 | Additional eccentric orbit |

The default batch run uses 60-second reference sampling, 15-minute sparse observations, at least three orbital periods and a maximum 30-second fixed integration step. Source TLEs and provenance are retained in `data/` and the [run manifest](results/run_manifest.json).

**Scientific distinction:** SGP4 produces modeled ephemerides, not measured telemetry or exact ground truth. Sparse observations are noiseless samples of the reference. Offline simulations use historical TLE epochs, not current satellite locations.

## Experiments and results

### 1. Orbit propagation

Compare numerical trajectories from a common initial Cartesian state using position RMSE, maximum error, final drift and runtime. Errors against SGP4 include both numerical error and force-model mismatch.

![Position error against SGP4](figures/fig2_real_data_position_error.png)

### 2. Physical conservation

Compare relative energy and angular momentum drift over ten initial osculating Kepler periods under two-body gravity.

![Energy and angular momentum conservation](figures/fig3_energy_conservation.png)

### 3. Numerical convergence

Benchmark Euler, Verlet and RK4 against an independent analytical elliptic Kepler solution, comparing measured convergence slopes with theoretical orders 1, 2 and 4.

![Numerical convergence study](figures/fig4_convergence_loglog.png)

### 4. Sparse trajectory reconstruction

Compare local cubic Lagrange interpolation and natural cubic splines at held-out reference epochs. The spline tridiagonal system is solved using the Thomas algorithm.

![Trajectory interpolation comparison](figures/fig5_interpolation_comparison.png)

**Saved quantitative results:** [Experiment report](results/experiment_report.md) · [Metrics summary](results/metrics_summary.csv) · [Convergence results](results/convergence.csv) · [Validation summary](results/validation_summary.json)

## Installation and usage

Requires Python 3.10 or newer. From the project root, on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS/Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

**Run reproducible offline experiments:**

```powershell
.\.venv\Scripts\python.exe main.py --offline --output-dir demo_offline
```

**Run with live TLE acquisition (internet required):**

```powershell
.\.venv\Scripts\python.exe main.py --output-dir demo_live
```

Separate output directories preserve the committed experiment artifacts. See `main.py --help` for additional options.

## Interactive dashboard

Select satellites and solvers, toggle J2, configure step sizes and RK45 tolerances, and inspect interactive 3D orbit comparisons. The dashboard uses historical TLEs for offline simulations.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Open the local URL printed in the terminal.

## Testing and validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

See [VALIDATION.md](VALIDATION.md) for numerical validation details. The historical `requirements-lock.txt` records the original experiment environment; use `requirements.txt` with the dashboard dependencies for installation.

## Repository structure

```text
Satellite-Orbit-Prediction/
├── main.py                # Batch experiment entry point
├── dashboard.py           # Interactive Streamlit application
├── data_loader.py         # TLE acquisition and SGP4 propagation
├── orbital_physics.py     # Gravity models and invariants
├── ode_solvers.py         # Numerical integrators
├── interpolators.py       # Trajectory reconstruction
├── run_experiments.py     # Benchmarks and result exports
├── visualize.py           # Scientific figures
├── data/                  # TLEs, ephemerides and provenance
├── figures/               # Experimental plots
├── results/               # Metrics, reports and validation
├── tests/                 # Numerical regression tests
├── requirements.txt
├── requirements-lock.txt
├── VALIDATION.md
├── .gitignore
└── README.md
```

## Limitations

- The simplified gravity model and fixed-TEME approximation do not capture all SGP4 effects.
- Atmospheric drag modeling, maneuvers, measurement noise and operational orbit determination are outside scope.
- Runtime is hardware-dependent. This project is intended for educational scientific computing, not operational satellite navigation.

## References

- [CelesTrak — General Perturbations data formats](https://celestrak.org/NORAD/documentation/gp-data-formats.php)
- [Python SGP4 documentation](https://pypi.org/project/sgp4/)
- [Vallado et al. — Revisiting Spacetrack Report #3](https://celestrak.org/publications/AIAA/2006-6753/AIAA-2006-6753.pdf) and [verification records](https://raw.githubusercontent.com/brandon-rhodes/python-sgp4/master/sgp4/SGP4-VER.TLE)
- [Dormand and Prince — A family of embedded Runge–Kutta formulae (1980)](https://doi.org/10.1016/0771-050X(80)90013-3)
