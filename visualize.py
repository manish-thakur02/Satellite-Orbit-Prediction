"""Five academic figures and self-contained Beamer benchmark frames."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_loader import Dataset
from orbital_physics import R_E
from run_experiments import Experiments

COLORS = {"Euler": "#C8463D", "Velocity Verlet": "#148071", "RK4": "#2A61A8",
          "Adaptive RK45": "#8254A6", "Two-body RK4": "#D28B27",
          "Local cubic Lagrange": "#2A61A8", "Natural cubic spline": "#148071"}


def _style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.titlesize": 13, "axes.labelsize": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.22,
                         "legend.frameon": False, "figure.dpi": 120,
                         "savefig.dpi": 300, "figure.facecolor": "white"})


def _save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figures(experiments: Experiments, dataset: Dataset, output: Path):
    _style()
    directory = output/"figures"
    directory.mkdir(parents=True, exist_ok=True)
    e, reference = experiments, dataset.states
    orbit_time = dataset.times/e.period
    source_label = {"celestrak_live": "CelesTrak live", "celestrak_cache": "CelesTrak cached",
                    "historical_fallback": "Historical fallback"}.get(dataset.metadata["source"], "Cached fallback")
    provenance = f"{dataset.metadata['name']} | TLE epoch {dataset.metadata['tle_epoch_utc'][:10]} | {source_label}"

    fig = plt.figure(figsize=(10.5, 8.3), layout="constrained")
    ax = fig.add_subplot(111, projection="3d")
    u, v = np.meshgrid(np.linspace(0, 2*np.pi, 64), np.linspace(0, np.pi, 33))
    ax.plot_surface(R_E*np.cos(u)*np.sin(v), R_E*np.sin(u)*np.sin(v), R_E*np.cos(v),
                    color="#B9CEE2", alpha=0.25, linewidth=0, shade=True)
    ax.plot(*reference[:, :3].T, color="#192B3B", lw=2.1, label="SGP4 reference")
    positions = [reference[:, :3]]
    for name, ls in [("Euler", "--"), ("Velocity Verlet", "-."), ("RK4", ":")]:
        values = e.propagation[name]["states"][:, :3]
        positions.append(values)
        ax.plot(*values.T, color=COLORS[name], ls=ls, lw=1.5, label=name+" + J2")
    ax.scatter(*reference[0, :3], c="black", s=25, label="Initial state")
    bound = max(R_E, np.max(np.abs(np.vstack(positions))))*1.06
    ax.set(xlim=(-bound, bound), ylim=(-bound, bound), zlim=(-bound, bound),
           xlabel="TEME x (km)", ylabel="TEME y (km)", zlabel="TEME z (km)")
    ax.set_box_aspect((1, 1, 1))
    tick_bound = np.floor(bound/1000)*1000
    ticks = np.linspace(-tick_bound, tick_bound, 5)
    # Omit the x endpoint label that coincides with the y endpoint in this view.
    ax.set_xticks(ticks[:-1])
    ax.set_yticks(ticks)
    ax.set_zticks(ticks)
    ax.tick_params(labelsize=9, pad=1)
    ax.view_init(elev=25, azim=38)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"ISS orbit propagation | fixed step {e.dt:g} s\n{provenance}", pad=16, fontsize=12)
    _save(fig, directory/"fig1_3d_orbit_comparison.png")

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=True, layout="constrained")
    ax = axes[0]
    for name, label in [("Two-body RK4", "Two-body RK4"), ("RK4", "J2 RK4"),
                        ("Adaptive RK45", "J2 adaptive RK45")]:
        ax.plot(orbit_time, e.propagation[name]["error"], color=COLORS[name],
                ls="--" if name == "Adaptive RK45" else "-", lw=1.8, label=label)
    ax.set(ylabel="3D discrepancy (km)",
           title="Gravity model discrepancy against SGP4", xlim=(0, orbit_time[-1]))
    ax.legend(loc="upper left")
    for name, label in [("RK4", "J2 RK4"), ("Adaptive RK45", "J2 adaptive RK45")]:
        axes[1].plot(orbit_time, 1000*e.propagation[name]["error"], color=COLORS[name],
                     ls="--" if name == "Adaptive RK45" else "-", lw=1.8, label=label)
    axes[1].set(xlabel="Time / TLE mean-motion period (orbits)", ylabel="3D discrepancy (m)",
                title="J2 detail: residual model and numerical differences")
    axes[1].legend(loc="upper left")
    fig.supxlabel("J2 omits drag and other SGP4 terms; a smaller ODE step cannot remove model discrepancy.", fontsize=9)
    _save(fig, directory/"fig2_real_data_position_error.png")

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.3), sharex=True, layout="constrained")
    for name, values in e.conservation.items():
        x = values["time"]/e.numerical_period
        # Exact zeros are omitted on log axes; no positive errors are replaced.
        for ax, key in zip(axes, ("energy_error", "momentum_error")):
            values_for_plot = np.where(values[key] > 0, values[key], np.nan)
            ax.semilogy(x, values_for_plot, color=COLORS[name], lw=1.5, label=name)
    axes[0].set(ylabel=r"Relative energy error $|\Delta\epsilon/\epsilon_0|$",
                title=f"Two-body invariants over ten orbits | step {e.dt:g} s")
    axes[0].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=9)
    axes[1].set(xlabel="Time / osculating Kepler period (orbits)",
                ylabel=r"Relative angular momentum drift $|\Delta h/h_0|$")
    axes[1].set_xlim(0, 10)
    fig.supxlabel("Verlet: bounded energy oscillation; angular momentum is conserved to roundoff for central forces.", fontsize=9)
    _save(fig, directory/"fig3_energy_conservation.png")

    fig, ax = plt.subplots(figsize=(10.5, 6.2), layout="constrained")
    for name in ("Euler", "Velocity Verlet", "RK4"):
        data = e.convergence[e.convergence.method == name]
        slope, order = data.fitted_order.iloc[0], data.theoretical_order.iloc[0]
        x, y = data.dt_sec.to_numpy(), data.max_position_error_km.to_numpy()
        ax.loglog(x, y, "o-", color=COLORS[name], lw=1.8,
                  label=f"{name}: fitted p = {slope:.3f}")
        anchor = int(np.argmin(abs(x-10)))
        guide = y[anchor]*0.4*(x/x[anchor])**order
        ax.loglog(x, guide, "--", lw=1, color=COLORS[name], alpha=0.65,
                  label=rf"Reference $O(\Delta t^{int(order)})$")
    ax.set(xlabel=r"Maximum internal step $\Delta t$ (s)", ylabel="Maximum global position error (km)",
           title="Convergence against the analytical two-body Kepler solution")
    ax.set_xticks([1, 2, 5, 10, 20, 40, 60], labels=["1", "2", "5", "10", "20", "40", "60"])
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=9)
    fig.supxlabel("Same quarter-orbit horizon. Fit: Euler/Verlet 1–10 s; RK4 5–40 s to avoid roundoff at small steps.", fontsize=9)
    _save(fig, directory/"fig4_convergence_loglog.png")

    d = e.interpolation
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), layout="constrained")
    ax = axes[0, 0]
    ax.plot(d["time"]/60, d["reference"][:, 0], color="#192B3B", lw=2, label="SGP4 reference")
    for name, values in d["predictions"].items():
        ax.plot(d["time"]/60, values[:, 0], color=COLORS[name], lw=1.25,
                ls="--" if name.startswith("Local") else ":", label=name)
    ax.scatter(d["nodes"]/60, d["node_positions"][:, 0], color="black", marker="o", s=15,
               zorder=4, label="Sparse observation nodes")
    ax.set(xlabel="Time (min)", ylabel="TEME x (km)", title="Coordinate reconstruction")
    low, high = d["reference"][:, 0].min(), d["reference"][:, 0].max()
    ax.set_ylim(low-0.08*(high-low), high+0.28*(high-low))
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    ax = axes[1, 0]
    for name, error in d["errors"].items():
        ax.plot(d["time"]/60, error, color=COLORS[name], lw=1.5, label=name)
    ax.set(xlabel="Time (min)", ylabel="3D position error (km)", title="Pointwise interpolation error against SGP4")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    ax.plot(d["global_time"]/60, d["global_error"], color="#8254A6", lw=1.5)
    ax.set(xlabel="Time (min)", ylabel="3D position error (km)",
           title=f"Real-data global Lagrange | degree {d['global_degree']}")
    ax.text(0.5, 0.78, "High degree can magnify edge error.\nThe effect depends on the data and interval.",
            transform=ax.transAxes, va="top", ha="center", fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    ax = axes[1, 1]
    ax.plot(d["runge_q"], d["runge_exact"], color="#192B3B", lw=2, label=r"$1/(1+25x^2)$")
    ax.plot(d["runge_q"], d["runge_polynomial"], color="#8254A6", lw=1.2, label="Degree-16 polynomial")
    ax.scatter(d["runge_x"], d["runge_values"], s=13, color="black", zorder=4)
    ax.set(xlabel="Dimensionless x", ylabel="Function value",
           title="Canonical Runge demonstration (synthetic)")
    ax.legend(fontsize=8, loc="lower center")
    fig.suptitle(f"Sparse orbit reconstruction | observations every {dataset.metadata['sparse_sec']/60:g} min", fontsize=15)
    _save(fig, directory/"fig5_interpolation_comparison.png")


def _num(value):
    value = float(value)
    if value == 0:
        return "0"
    if abs(value) < 0.001 or abs(value) >= 10000:
        mantissa, exponent = f"{value:.2e}".split("e")
        return rf"${mantissa}\times10^{{{int(exponent)}}}$"
    return f"{value:.4f}"


def export_beamer_tables(experiments: Experiments, dataset: Dataset, output: Path):
    """Frames can be input after begin{document}; no booktabs package needed."""
    m = experiments.metrics
    lines = ["% Auto-generated. Use \\input{results/presentation_tables.tex} inside a Beamer document.",
             "% Units: km, seconds, milliseconds. SGP4 is a model reference, not measured ground truth.",
             r"\begin{frame}{ISS propagation against SGP4}", r"\centering\scriptsize",
             r"\begin{tabular}{lrrrr}", r"\hline",
             r"Method & RMSE (km) & Max (km) & Final (km) & Time (ms) \\", r"\hline"]
    for _, row in m[m.experiment == "1_propagation"].iterrows():
        lines.append(row.method+" & "+" & ".join(_num(row[c]) for c in
                     ["position_rmse_km", "max_position_error_km", "final_drift_km", "runtime_ms"])+r" \\")
    lines += [r"\hline\end{tabular}", r"\par\medskip",
              f"Fixed step: {experiments.dt:g} s; RK45 relative tolerance: "+_num(experiments.rk45_rtol)+".",
              r"\par J2 for all methods except Two-body RK4. Timing is one wall-clock run.",
              r"\end{frame}", "",
              r"\begin{frame}{Two-body conservation and observed order}", r"\centering\scriptsize",
              r"\begin{tabular}{lrrrr}", r"\hline",
              r"Method & Max $|\Delta E/E_0|$ & Max $|\Delta h/h_0|$ & Fitted $p$ & Theory \\",
              r"\hline"]
    for name in ("Euler", "Velocity Verlet", "RK4"):
        row = m[(m.experiment == "2_conservation") & (m.method == name)].iloc[0]
        conv = experiments.convergence[experiments.convergence.method == name].iloc[0]
        lines.append(name+" & "+_num(row.max_relative_energy_error)+" & "+_num(row.max_relative_h_drift)
                     +f" & {conv.fitted_order:.3f} & {conv.theoretical_order:g}"+r" \\")
    lines += [r"\hline\end{tabular}", r"\par\medskip Conservation: ten Kepler periods, two-body gravity only.",
              r"\par Order: quarter-orbit analytical Kepler reference, no SciPy.",
              r"\par Fits: Euler/Verlet 1--10 s; RK4 5--40 s.", r"\end{frame}", "",
              r"\begin{frame}{Reconstructing sparse orbit observations}", r"\centering\scriptsize",
              r"\begin{tabular}{lrr}", r"\hline",
              r"Method & Held-out RMSE (km) & Held-out max (km) \\", r"\hline"]
    for _, row in m[(m.experiment == "4_interpolation") & (m.evaluation_set == "held-out epochs")].iterrows():
        lines.append(row.method+" & "+_num(row.position_rmse_km)+" & "+_num(row.max_position_error_km)+r" \\")
    lines += [r"\hline\end{tabular}", r"\par\medskip",
              f"Observation spacing: {dataset.metadata['sparse_sec']/60:g} min; dense spacing: {dataset.metadata['sample_sec']:g} s.",
              r"\par Noiseless SGP4 subsamples; observation nodes are excluded from the principal score.",
              r"\par Natural endpoint curvature is zero; this can increase boundary error.",
              r"\end{frame}", ""]
    results = output/"results"
    results.mkdir(parents=True, exist_ok=True)
    (results/"presentation_tables.tex").write_text("\n".join(lines), encoding="utf-8")
