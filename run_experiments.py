"""Four experiments separating model discrepancy from numerical error."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from data_loader import Dataset, STATE_COLUMNS
from interpolators import local_lagrange, global_lagrange, NaturalCubicSpline
from ode_solvers import solve_fixed, solve_rk45
from orbital_physics import (rhs, acceleration, orbital_period, specific_energy,
                             angular_momentum, kepler_reference, time_grid)

METHODS = {"euler": "Euler", "verlet": "Velocity Verlet", "rk4": "RK4"}
STEPS = np.array([1, 2, 5, 10, 20, 40, 60], dtype=float)


@dataclass
class Experiments:
    metrics: pd.DataFrame
    propagation: dict
    conservation: dict
    convergence: pd.DataFrame
    interpolation: dict
    period: float
    numerical_period: float
    dt: float
    rk45_rtol: float


def position_metrics(prediction, reference):
    error = np.linalg.norm(prediction[:, :3]-reference[:, :3], axis=1)
    return {"position_rmse_km": float(np.sqrt(np.mean(error**2))),
            "max_position_error_km": float(np.max(error)),
            "final_drift_km": float(error[-1])}, error


def run_experiments(dataset: Dataset, *, dt: float = 30, rtol: float = 1e-8) -> Experiments:
    t, reference = dataset.times, dataset.states
    y0 = reference[0]
    period = dataset.metadata["tle_mean_motion_period_sec"]
    numerical_period = orbital_period(y0)
    rows, propagation, conservation, convergence_rows = [], {}, {}, []
    # Experiment 1: same initial Cartesian state and same SGP4 output epochs.
    fun, acc = partial(rhs, j2=True), partial(acceleration, j2=True)
    for key, name in [*METHODS.items(), ("rk45", "Adaptive RK45")]:
        start = perf_counter()
        if key == "rk45":
            sol = solve_rk45(fun, y0, t, rtol=rtol,
                             atol=np.array([1e-8]*3+[1e-11]*3), initial_step=dt)
        else:
            sol = solve_fixed(fun, y0, t, dt, key, accel=acc)
        elapsed = (perf_counter()-start)*1000
        metrics, error = position_metrics(sol.y, reference)
        propagation[name] = {"states": sol.y, "error": error}
        rows.append({"experiment": "1_propagation", "method": name, "physics": "J2",
                     "reference": "SGP4", "dt_sec": dt if key != "rk45" else np.nan,
                     "rtol": rtol if key == "rk45" else np.nan, **metrics, "runtime_ms": elapsed,
                     "samples": len(t), "nfev": sol.nfev, "accepted_steps": sol.accepted_steps,
                     "rejected_steps": sol.rejected_steps, "evaluation_set": "all reference epochs"})
    start = perf_counter()
    two_body = solve_fixed(rhs, y0, t, dt, "rk4")
    elapsed = (perf_counter()-start)*1000
    metrics, error = position_metrics(two_body.y, reference)
    propagation["Two-body RK4"] = {"states": two_body.y, "error": error}
    rows.append({"experiment": "1_propagation", "method": "Two-body RK4", "physics": "two_body",
                 "reference": "SGP4", "dt_sec": dt, **metrics, "runtime_ms": elapsed,
                 "samples": len(t), "nfev": two_body.nfev,
                 "accepted_steps": two_body.accepted_steps, "rejected_steps": 0,
                 "evaluation_set": "all reference epochs"})

    # Experiment 2: two-body invariants over ten osculating Kepler periods.
    tc = time_grid(10*numerical_period, dt)
    for key, name in METHODS.items():
        start = perf_counter()
        sol = solve_fixed(rhs, y0, tc, dt, key, accel=acceleration)
        elapsed = (perf_counter()-start)*1000
        energy, momentum = specific_energy(sol.y), angular_momentum(sol.y)
        energy_error = np.abs((energy-energy[0])/energy[0])
        momentum_error = np.abs((momentum-momentum[0])/momentum[0])
        conservation[name] = {"time": tc, "states": sol.y, "energy_error": energy_error,
                              "momentum_error": momentum_error}
        rows.append({"experiment": "2_conservation", "method": name, "physics": "two_body",
                     "reference": "initial invariants", "dt_sec": dt, "runtime_ms": elapsed,
                     "samples": len(tc), "max_relative_energy_error": float(energy_error.max()),
                     "final_relative_energy_error": float(energy_error[-1]),
                     "max_relative_h_drift": float(momentum_error.max()),
                     "final_relative_h_drift": float(momentum_error[-1]),
                     "evaluation_set": "10 osculating Kepler periods"})

    # Experiment 3: maximum global position error on each solver's own mesh.
    # A quarter orbit keeps Euler in its asymptotic regime even at coarse dt;
    # the duration is identical at every step size, with an exact final time.
    for key, name in METHODS.items():
        for step in STEPS:
            tg = time_grid(0.25*numerical_period, step)
            exact = kepler_reference(y0, tg)
            start = perf_counter()
            sol = solve_fixed(rhs, y0, tg, step, key, accel=acceleration)
            elapsed = (perf_counter()-start)*1000
            metrics, _ = position_metrics(sol.y, exact)
            convergence_rows.append({"experiment": "3_convergence", "method": name,
                                     "physics": "two_body", "reference": "analytical Kepler",
                                     "dt_sec": step, **metrics, "runtime_ms": elapsed,
                                     "samples": len(tg), "duration_sec": tg[-1],
                                     "evaluation_set": "all internal mesh nodes; quarter orbit"})
    convergence = pd.DataFrame(convergence_rows)
    for name, order in [("Euler", 1), ("Velocity Verlet", 2), ("RK4", 4)]:
        mask = convergence.method == name
        # Predetermined fit windows, reported explicitly. RK4's finest meshes
        # approach double-precision roundoff and are shown but excluded.
        fit = mask & (convergence.dt_sec.between(5, 40) if name == "RK4"
                      else convergence.dt_sec.between(1, 10))
        slope, intercept = np.polyfit(np.log(convergence.loc[fit, "dt_sec"]),
                                     np.log(convergence.loc[fit, "max_position_error_km"]), 1)
        convergence.loc[mask, "fitted_order"] = slope
        convergence.loc[mask, "theoretical_order"] = order
        convergence.loc[mask, "fit_min_dt_sec"] = convergence.loc[fit, "dt_sec"].min()
        convergence.loc[mask, "fit_max_dt_sec"] = convergence.loc[fit, "dt_sec"].max()
        convergence.loc[mask, "fit_intercept_log"] = intercept
        convergence.loc[mask, "order_check_pass"] = abs(slope-order) < 0.15
        convergence.loc[mask, "used_in_order_fit"] = fit[mask].to_numpy()
    rows.extend(convergence.to_dict("records"))

    # Experiment 4: interpolation evaluated only at held-out epochs for the
    # principal score, so exactly matched training nodes cannot dilute RMSE.
    nodes = dataset.sparse.time_sec.to_numpy()
    positions = dataset.sparse[STATE_COLUMNS[:3]].to_numpy()
    training_mask = np.isin(t, nodes)
    heldout = ~training_mask
    if not np.any(heldout):
        raise ValueError("Interpolation needs held-out epochs; sparse_sec must exceed sample_sec.")
    reconstructions, errors = {}, {}
    for name in ("Local cubic Lagrange", "Natural cubic spline"):
        start = perf_counter()
        if name.startswith("Local"):
            reconstructed = local_lagrange(nodes, positions, t)
        else:
            reconstructed = NaturalCubicSpline(nodes, positions)(t)
        elapsed = (perf_counter()-start)*1000
        error = np.linalg.norm(reconstructed-reference[:, :3], axis=1)
        reconstructions[name], errors[name] = reconstructed, error
        # Interior score excludes the first and last observation intervals:
        # the natural zero-curvature boundary conditions can dominate edges.
        interior = heldout & (t >= nodes[1]) & (t <= nodes[-2])
        for mask, label in [(heldout, "held-out epochs"),
                            (np.ones(len(t), dtype=bool), "all epochs incl nodes"),
                            (interior, "held-out interior epochs")]:
            if not np.any(mask):
                continue
            rows.append({"experiment": "4_interpolation", "method": name,
                         "physics": "interpolation", "reference": "SGP4",
                         "position_rmse_km": float(np.sqrt(np.mean(error[mask]**2))),
                         "max_position_error_km": float(error[mask].max()),
                         "runtime_ms": elapsed, "samples": int(np.sum(mask)),
                         "evaluation_set": label})

    # A single high-degree polynomial on up to 17 equally spaced real nodes
    # illustrates edge sensitivity without claiming every function is Runge's.
    regular_nodes = dataset.sparse.iloc[:-1] if dataset.metadata["extra_endpoint_in_sparse"] else dataset.sparse
    subset = regular_nodes.iloc[:17]
    if len(subset) < 2:
        subset = dataset.sparse
    global_t = t[(t >= subset.time_sec.iloc[0]) & (t <= subset.time_sec.iloc[-1])]
    global_prediction = global_lagrange(subset.time_sec.to_numpy(), subset[STATE_COLUMNS[:3]].to_numpy(), global_t)
    exact_part = reference[(t >= global_t[0]) & (t <= global_t[-1]), :3]
    global_error = np.linalg.norm(global_prediction-exact_part, axis=1)
    # The canonical Runge function is included as a separate, labeled inset;
    # this guarantees an honest illustration of Runge's phenomenon.
    runge_x = np.linspace(-1, 1, 17)
    runge_q = np.linspace(-1, 1, 801)
    runge_values = 1/(1+25*runge_x**2)
    interpolation = {"time": t, "reference": reference[:, :3], "nodes": nodes,
                     "node_positions": positions, "heldout": heldout,
                     "predictions": reconstructions, "errors": errors,
                     "global_time": global_t, "global_prediction": global_prediction,
                     "global_error": global_error, "global_degree": len(subset)-1,
                     "runge_x": runge_x, "runge_values": runge_values, "runge_q": runge_q,
                     "runge_exact": 1/(1+25*runge_q**2),
                     "runge_polynomial": global_lagrange(runge_x, runge_values, runge_q)}
    return Experiments(pd.DataFrame(rows), propagation, conservation, convergence,
                       interpolation, period, numerical_period, dt, rtol)


def export_results(experiments: Experiments, dataset: Dataset, output: Path):
    results = output/"results"
    results.mkdir(parents=True, exist_ok=True)
    experiments.metrics.to_csv(results/"metrics_summary.csv", index=False, float_format="%.12g")
    experiments.convergence.to_csv(results/"convergence.csv", index=False, float_format="%.12g")
    propagation = pd.DataFrame({"time_sec": dataset.times})
    for j, column in enumerate(STATE_COLUMNS):
        propagation[f"sgp4_{column}"] = dataset.states[:, j]
    for method, values in experiments.propagation.items():
        slug = method.lower().replace(" ", "_").replace("-", "_")
        for j, column in enumerate(STATE_COLUMNS):
            propagation[f"{slug}_{column}"] = values["states"][:, j]
        propagation[f"{slug}_position_error_km"] = values["error"]
    propagation.to_csv(results/"propagation_history.csv", index=False, float_format="%.12g")
    for method, values in experiments.conservation.items():
        slug = method.lower().replace(" ", "_")
        pd.DataFrame({"time_sec": values["time"], "relative_energy_error": values["energy_error"],
                      "relative_h_drift": values["momentum_error"]}).to_csv(
                          results/f"conservation_{slug}.csv", index=False, float_format="%.12g")
    data = experiments.interpolation
    interpolation = pd.DataFrame({"time_sec": data["time"], "is_heldout": data["heldout"]})
    for method, prediction in data["predictions"].items():
        slug = method.lower().replace(" ", "_")
        for j, axis in enumerate("xyz"):
            interpolation[f"{slug}_{axis}_km"] = prediction[:, j]
        interpolation[f"{slug}_error_km"] = data["errors"][method]
    interpolation.to_csv(results/"interpolation_history.csv", index=False, float_format="%.12g")
