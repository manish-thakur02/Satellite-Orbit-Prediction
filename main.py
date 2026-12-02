"""Run the complete project: python main.py [--offline] [--brief-sampling]."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform

from data_loader import build_datasets
from run_experiments import run_experiments, export_results
from visualize import make_figures, export_beamer_tables


def format_table(frame, columns):
    return frame[columns].to_string(index=False, float_format=lambda x: f"{x:.6g}")


def write_report(e, datasets, output):
    m, meta = e.metrics, datasets["iss"].metadata
    propagation = m[m.experiment == "1_propagation"]
    interpolation = m[(m.experiment == "4_interpolation") & (m.evaluation_set == "held-out epochs")]
    lines = ["# Numerical Methods in Satellite Orbit Prediction using Real Telemetry Data", "",
             "## Data provenance", "",
             "The project title follows the assignment. The actual data are SGP4-modeled ephemerides from authentic TLEs, not measured telemetry or exact physical ground truth.", ""]
    for label, dataset in datasets.items():
        d = dataset.metadata
        lines += [f"- **{label}: {d['name']} (NORAD {d['norad_id']})**; source `{d['source']}`; TLE epoch **{d['tle_epoch_utc']}**.",
                  f"  {d['dense_rows']} dense rows, {d['sparse_rows']} sparse rows, mean-motion period {d['tle_mean_motion_period_sec']/60:.3f} min, TLE eccentricity {d['tle_eccentricity']:.7f}.",
                  f"  [Source]({d['source_url']}). {d['notice']}"]
    lines += ["", f"Dense spacing: {meta['sample_sec']:g} s. Sparse spacing: {meta['sparse_sec']/60:g} min. "
              f"ISS duration: {meta['actual_duration_sec']/60:.2f} min ({meta['covered_mean_motion_orbits']:.5f} mean-motion orbits).",
              "Dense sampling rounds up to cover three full periods by default. Sparse observations include the final endpoint; the final gap may be shorter. All states are in TEME, using km and km/s, with elapsed seconds measured from each satellite's own TLE epoch.", "",
              "## Propagation against the SGP4 reference", "",
              f"Fixed methods use a maximum internal step of {e.dt:g} s. RK45 uses rtol={e.rk45_rtol:g} and component absolute tolerances of 1e-8 km and 1e-11 km/s. All methods start at the same SGP4 Cartesian state and land on identical output epochs.", "",
              "| Method | Physics | RMSE (km) | Max (km) | Final (km) | Runtime (ms) |",
              "|---|---|---:|---:|---:|---:|"]
    for _, r in propagation.iterrows():
        lines.append(f"| {r.method} | {r.physics} | {r.position_rmse_km:.6g} | {r.max_position_error_km:.6g} | {r.final_drift_km:.6g} | {r.runtime_ms:.3f} |")
    lines += ["", "Runtime measures one integration call with `perf_counter`; acquisition, reference generation, plotting, and exports are excluded. It is hardware dependent. Each Verlet acceleration evaluation is counted as one evaluation in `nfev`, while other methods count full RHS evaluations; these are not identical work units.", "",
              "J2 captures leading oblateness effects. It does not include all of SGP4's drag, higher harmonics, mean-element treatment, or deep-space effects. The numerical model uses the specified WGS84-like constants; SGP4 uses its standard WGS72 constants. TEME is treated as a fixed inertial frame for this short educational comparison. Remaining differences therefore cannot be attributed solely to integration error. A slightly smaller SGP4 discrepancy for RK4 than RK45 can reflect cancellation between integration error and model bias; it does not establish a more accurate numerical integration.", "",
              "## Two-body conservation over ten Kepler periods", "",
              "| Method | Max relative energy error | Max relative angular momentum drift |",
              "|---|---:|---:|"]
    for _, r in m[m.experiment == "2_conservation"].iterrows():
        lines.append(f"| {r.method} | {r.max_relative_energy_error:.6g} | {r.max_relative_h_drift:.6g} |")
    lines += ["", "Velocity Verlet is symplectic for fixed steps and position-only forces; energy error is generally bounded and oscillatory, not exactly zero. The last step may be shortened to hit the experiment endpoint. RK4 is high order but not symplectic. The two-body energy and full angular momentum magnitude are tested only with J2 disabled.", "",
              "## Convergence against an independent analytical Kepler solution", "",
              f"Every step-size experiment spans the same quarter of the initial osculating Kepler period ({0.25*e.numerical_period:.6f} s). Error is the maximum 3D position error across its integration mesh. This short horizon keeps even Euler in a useful asymptotic regime.", "",
              "| Method | Theory | Fitted order | Fit steps (s) | Check |", "|---|---:|---:|---|---|"]
    for _, r in e.convergence.drop_duplicates("method").iterrows():
        lines.append(f"| {r.method} | {r.theoretical_order:g} | {r.fitted_order:.4f} | {r.fit_min_dt_sec:g}–{r.fit_max_dt_sec:g} | {'PASS' if r.order_check_pass else 'REVIEW'} |")
    lines += ["", "All seven step sizes (1, 2, 5, 10, 20, 40, 60 s) are exported. The fit windows are fixed in advance: Euler/Verlet 1–10 s and RK4 5–40 s, avoiding the finest RK4 steps where roundoff can compete with truncation error. The automatic check requires the observed exponent to be within 0.15 of theory. The reference solves the elliptic Kepler equation, rather than integrating another ODE.", "",
              "## Interpolation on sparse observations", "",
              "| Method | Held-out RMSE (km) | Held-out max error (km) | Held-out samples |", "|---|---:|---:|---:|"]
    for _, r in interpolation.iterrows():
        lines.append(f"| {r.method} | {r.position_rmse_km:.6g} | {r.max_position_error_km:.6g} | {int(r.samples)} |")
    lines += ["", "These scores exclude the input observation nodes. Additional all-epoch and interior-only scores appear in `metrics_summary.csv`. All interpolation uses position alone; observed velocity is not used. Natural cubic splines impose zero endpoint second derivatives, which is not generally physically correct for an orbit; boundary error can dominate. No extrapolation is performed.", "",
              "Figure 5 includes global Lagrange interpolation on a real-data subset. A separate, clearly labeled synthetic Runge-function panel demonstrates the classic oscillation phenomenon, which is not guaranteed for every orbital coordinate or window.", "",
              "## Presentation assets", "",
              "- `figures/fig1_3d_orbit_comparison.png`: three-dimensional orbit and Earth.",
              "- `figures/fig2_real_data_position_error.png`: two-body/J2 discrepancy against SGP4.",
              "- `figures/fig3_energy_conservation.png`: energy and angular momentum drift.",
              "- `figures/fig4_convergence_loglog.png`: measured convergence and theoretical slopes.",
              "- `figures/fig5_interpolation_comparison.png`: reconstruction, edge sensitivity, and Runge example.",
              "- `results/presentation_tables.tex`: three ready-to-input Beamer frames.", "",
              "## Scope", "",
              "The companion dataset supplies an eccentric Molniya example by default (or GPS BIIR-2 with `--companion-id 24876`). The four required benchmarks operate on ISS. In offline mode, Molniya uses a historical verification record at its 2006 epoch; ISS uses the documented 2019 example. Neither historical record is propagated to today's date.", ""]
    (output/"results"/"experiment_report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Satellite orbit prediction numerical methods project")
    parser.add_argument("--offline", action="store_true", help="Use authentic bundled historical TLEs, without requests")
    parser.add_argument("--refresh", action="store_true", help="Bypass the six-hour CelesTrak cache")
    parser.add_argument("--sample-sec", type=float, default=60, help="Reference sampling interval (default: 60)")
    parser.add_argument("--sparse-min", type=float, default=15, help="Sparse observation interval (default: 15)")
    parser.add_argument("--brief-sampling", action="store_true", help="Use the attachment's original 30 s / 12 min sampling")
    parser.add_argument("--dt", type=float, default=30, help="Maximum fixed integration step in seconds")
    parser.add_argument("--rtol", type=float, default=1e-8, help="Adaptive RK45 relative tolerance")
    parser.add_argument("--orbits", type=float, default=3, help="Reference duration in TLE mean-motion periods")
    parser.add_argument("--companion-id", type=int, choices=[8195, 24876], default=8195)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    if args.offline and args.refresh:
        parser.error("--offline and --refresh cannot be combined")
    if args.offline and args.companion_id != 8195:
        parser.error("The bundled offline companion is Molniya 2-14 (8195); GPS requires live or cached data")
    if any(not math.isfinite(value) or value <= 0 for value in (args.dt, args.rtol, args.orbits)):
        parser.error("dt, rtol, and orbits must be positive")
    sample_sec, sparse_sec = (30, 720) if args.brief_sampling else (args.sample_sec, args.sparse_min*60)
    if not math.isfinite(sample_sec) or not math.isfinite(sparse_sec) or sample_sec <= 0 or sparse_sec <= sample_sec:
        parser.error("Sampling must be positive and sparse spacing must exceed dense spacing")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print("Numerical Methods in Satellite Orbit Prediction using Real Telemetry Data")
    print("Reference: SGP4 modeled states from authentic TLEs; frame: TEME.\n")
    datasets = build_datasets(output, sample_sec=sample_sec, sparse_sec=sparse_sec, orbits=args.orbits,
                              offline=args.offline, refresh=args.refresh, companion_id=args.companion_id)
    for label, dataset in datasets.items():
        meta = dataset.metadata
        print(f"{label.upper()}: {meta['name']} | {meta['source']} | TLE epoch {meta['tle_epoch_utc']}")
        print(f"  {meta['dense_rows']} dense / {meta['sparse_rows']} sparse rows; period {meta['tle_mean_motion_period_sec']/60:.3f} min")
        if meta["notice"]:
            print("  "+meta["notice"])
    print("\nRunning propagation, conservation, convergence, and interpolation experiments...")
    e = run_experiments(datasets["iss"], dt=args.dt, rtol=args.rtol)
    export_results(e, datasets["iss"], output)
    make_figures(e, datasets["iss"], output)
    export_beamer_tables(e, datasets["iss"], output)
    write_report(e, datasets, output)
    manifest = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "python_version": platform.python_version(), "platform": platform.platform(),
                "dependencies": {name: version(name) for name in ["numpy", "pandas", "matplotlib", "sgp4", "requests"]},
                "arguments": {**vars(args), "output_dir": str(output)},
                "data": {label: d.metadata for label, d in datasets.items()},
                "numerical_gravity_constants": {"mu_km3_s2": 398600.4418, "earth_radius_km": 6378.137, "J2": 1.08262668e-3},
                "rk45_absolute_tolerances": {"position_km": 1e-8, "velocity_kms": 1e-11},
                "convergence_horizon_sec": 0.25*e.numerical_period,
                "conservation_period_sec": e.numerical_period,
                "convergence_check_passed": bool(e.convergence.order_check_pass.all())}
    (output/"results"/"run_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print("\nPropagation against SGP4 (all positions in km):")
    print(format_table(e.metrics[e.metrics.experiment == "1_propagation"],
                       ["method", "position_rmse_km", "max_position_error_km", "final_drift_km", "runtime_ms"]))
    print("\nObserved convergence orders:")
    print(format_table(e.convergence.drop_duplicates("method"), ["method", "fitted_order", "theoretical_order", "order_check_pass"]))
    print("\nInterpolation (held-out epochs):")
    print(format_table(e.metrics[(e.metrics.experiment == "4_interpolation") & (e.metrics.evaluation_set == "held-out epochs")],
                       ["method", "position_rmse_km", "max_position_error_km"]))
    print(f"\nSaved data, five 300-dpi figures, metrics, report, and Beamer tables to {output}")
    if not manifest["convergence_check_passed"]:
        raise RuntimeError("A convergence order check failed; inspect results/convergence.csv.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
