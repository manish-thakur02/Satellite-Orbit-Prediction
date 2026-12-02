# Numerical Methods in Satellite Orbit Prediction using Real Telemetry Data

## Data provenance

The project title follows the assignment. The actual data are SGP4-modeled ephemerides from authentic TLEs, not measured telemetry or exact physical ground truth.

- **iss: ISS (ZARYA) (NORAD 25544)**; source `historical_fallback`; TLE epoch **2019-12-09T16:38:29.363423+00:00**.
  280 dense rows, 20 sparse rows, mean-motion period 92.897 min, TLE eccentricity 0.0007417.
  [Source](https://pypi.org/project/sgp4/). Historical ISS example, epoch 2019-12-09; offline teaching data.
- **companion: MOLNIYA 2-14 (NORAD 8195)**; source `historical_fallback`; TLE epoch **2006-06-25T07:58:18.143616+00:00**.
  2156 dense rows, 145 sparse rows, mean-motion period 718.235 min, TLE eccentricity 0.6877146.
  [Source](https://raw.githubusercontent.com/brandon-rhodes/python-sgp4/master/sgp4/SGP4-VER.TLE). Historical Molniya verification case, epoch 2006-06-25; offline teaching data.

Dense spacing: 60 s. Sparse spacing: 15 min. ISS duration: 279.00 min (3.00333 mean-motion orbits).
Dense sampling rounds up to cover three full periods by default. Sparse observations include the final endpoint; the final gap may be shorter. All states are in TEME, using km and km/s, with elapsed seconds measured from each satellite's own TLE epoch.

## Propagation against the SGP4 reference

Fixed methods use a maximum internal step of 30 s. RK45 uses rtol=1e-08 and component absolute tolerances of 1e-8 km and 1e-11 km/s. All methods start at the same SGP4 Cartesian state and land on identical output epochs.

| Method | Physics | RMSE (km) | Max (km) | Final (km) | Runtime (ms) |
|---|---|---:|---:|---:|---:|
| Euler | J2 | 10931.4 | 16347.8 | 9911.36 | 11.339 |
| Velocity Verlet | J2 | 28.9471 | 49.8489 | 49.1213 | 23.215 |
| RK4 | J2 | 0.129394 | 0.321757 | 0.315854 | 48.752 |
| Adaptive RK45 | J2 | 0.132348 | 0.328538 | 0.322689 | 104.437 |
| Two-body RK4 | two_body | 78.3933 | 141.274 | 124.627 | 39.725 |

Runtime measures one integration call with `perf_counter`; acquisition, reference generation, plotting, and exports are excluded. It is hardware dependent. Each Verlet acceleration evaluation is counted as one evaluation in `nfev`, while other methods count full RHS evaluations; these are not identical work units.

J2 captures leading oblateness effects. It does not include all of SGP4's drag, higher harmonics, mean-element treatment, or deep-space effects. The numerical model uses the specified WGS84-like constants; SGP4 uses its standard WGS72 constants. TEME is treated as a fixed inertial frame for this short educational comparison. Remaining differences therefore cannot be attributed solely to integration error. A slightly smaller SGP4 discrepancy for RK4 than RK45 can reflect cancellation between integration error and model bias; it does not establish a more accurate numerical integration.

## Two-body conservation over ten Kepler periods

| Method | Max relative energy error | Max relative angular momentum drift |
|---|---:|---:|
| Euler | 0.584958 | 0.545511 |
| Velocity Verlet | 1.07725e-06 | 3.35665e-15 |
| RK4 | 7.76264e-08 | 3.88128e-08 |

Velocity Verlet is symplectic for fixed steps and position-only forces; energy error is generally bounded and oscillatory, not exactly zero. The last step may be shortened to hit the experiment endpoint. RK4 is high order but not symplectic. The two-body energy and full angular momentum magnitude are tested only with J2 disabled.

## Convergence against an independent analytical Kepler solution

Every step-size experiment spans the same quarter of the initial osculating Kepler period (1391.971466 s). Error is the maximum 3D position error across its integration mesh. This short horizon keeps even Euler in a useful asymptotic regime.

| Method | Theory | Fitted order | Fit steps (s) | Check |
|---|---:|---:|---|---|
| Euler | 1 | 0.9917 | 1–10 | PASS |
| Velocity Verlet | 2 | 2.0001 | 1–10 | PASS |
| RK4 | 4 | 4.0278 | 5–40 | PASS |

All seven step sizes (1, 2, 5, 10, 20, 40, 60 s) are exported. The fit windows are fixed in advance: Euler/Verlet 1–10 s and RK4 5–40 s, avoiding the finest RK4 steps where roundoff can compete with truncation error. The automatic check requires the observed exponent to be within 0.15 of theory. The reference solves the elliptic Kepler equation, rather than integrating another ODE.

## Interpolation on sparse observations

| Method | Held-out RMSE (km) | Held-out max error (km) | Held-out samples |
|---|---:|---:|---:|
| Local cubic Lagrange | 118.443 | 270.307 | 260 |
| Natural cubic spline | 72.5285 | 392.497 | 260 |

These scores exclude the input observation nodes. Additional all-epoch and interior-only scores appear in `metrics_summary.csv`. All interpolation uses position alone; observed velocity is not used. Natural cubic splines impose zero endpoint second derivatives, which is not generally physically correct for an orbit; boundary error can dominate. No extrapolation is performed.

Figure 5 includes global Lagrange interpolation on a real-data subset. A separate, clearly labeled synthetic Runge-function panel demonstrates the classic oscillation phenomenon, which is not guaranteed for every orbital coordinate or window.

## Presentation assets

- `figures/fig1_3d_orbit_comparison.png`: three-dimensional orbit and Earth.
- `figures/fig2_real_data_position_error.png`: two-body/J2 discrepancy against SGP4.
- `figures/fig3_energy_conservation.png`: energy and angular momentum drift.
- `figures/fig4_convergence_loglog.png`: measured convergence and theoretical slopes.
- `figures/fig5_interpolation_comparison.png`: reconstruction, edge sensitivity, and Runge example.
- `results/presentation_tables.tex`: three ready-to-input Beamer frames.

## Scope

The companion dataset supplies an eccentric Molniya example by default (or GPS BIIR-2 with `--companion-id 24876`). The four required benchmarks operate on ISS. In offline mode, Molniya uses a historical verification record at its 2006 epoch; ISS uses the documented 2019 example. Neither historical record is propagated to today's date.
