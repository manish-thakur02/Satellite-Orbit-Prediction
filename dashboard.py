"""Run with python -m streamlit run dashboard.py."""
from functools import partial
from pathlib import Path
from time import perf_counter

import streamlit as st

st.set_page_config(page_title="Satellite Orbit Prediction", layout="wide")
st.title("Satellite Orbit Prediction")
st.caption("Compare numerical orbit solvers against a model-based SGP4 reference.")

try:
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go

    from data_loader import fetch_tle, propagate_record
    from ode_solvers import solve_fixed, solve_rk45
    from orbital_physics import J2, MU, R_E, acceleration, angular_momentum, rhs, specific_energy
    from run_experiments import position_metrics
except ImportError as error:
    st.error(f"Unable to load a dependency or project module. {error}")
    st.code("python -m pip install -r requirements.txt plotly", language="powershell")
    st.stop()

ROOT = Path(__file__).resolve().parent
SATELLITES = {"ISS": 25544, "Molniya 2-14": 8195}
SOLVERS = {"Euler": "euler", "Velocity Verlet": "verlet", "RK4": "rk4", "Adaptive RK45": "rk45"}

@st.cache_data(show_spinner=False)
def load_reference(satellite, periods):
    tle = fetch_tle(SATELLITES[satellite], ROOT / "data" / "tle_cache", offline=True)
    return propagate_record(tle, sample_sec=60, sparse_sec=900, orbits=periods)
def orbit_figure(reference, predictions):
    longitude, latitude = np.meshgrid(np.linspace(0, 2 * np.pi, 45), np.linspace(-np.pi / 2, np.pi / 2, 23))
    fig = go.Figure(go.Surface(
        x=R_E * np.cos(latitude) * np.cos(longitude),
        y=R_E * np.cos(latitude) * np.sin(longitude),
        z=R_E * np.sin(latitude),
        colorscale=[[0, "#28547a"], [1, "#75a5ca"]],
        surfacecolor=np.sin(latitude),
        showscale=False, hoverinfo="skip", name="Earth", opacity=0.88,
    ))
    for name, states in {"SGP4 reference": reference, **predictions}.items():
        fig.add_scatter3d(x=states[:, 0], y=states[:, 1], z=states[:, 2],
                          mode="lines", name=name, line=dict(width=5))
    fig.update_layout(
        height=530, margin=dict(l=0, r=0, t=28, b=0), legend=dict(orientation="h"),
        scene=dict(aspectmode="data", xaxis_title="X (km)", yaxis_title="Y (km)", zaxis_title="Z (km)"),
    )
    return fig


def conservation(states, use_j2):
    energy = specific_energy(states)
    if use_j2:
        position = states[:, :3]
        radius = np.linalg.norm(position, axis=1)
        energy += (MU * J2 * R_E**2 / (2 * radius**3)) * (3 * (position[:, 2] / radius)**2 - 1)
        momentum = np.cross(position, states[:, 3:])[:, 2]
    else:
        momentum = angular_momentum(states)
    return np.abs((energy - energy[0]) / energy[0]), np.abs((momentum - momentum[0]) / momentum[0])


with st.sidebar:
    st.header("Simulation settings")
    with st.form("simulation"):
        satellite = st.selectbox("Satellite", list(SATELLITES))
        methods = st.multiselect("Solvers", list(SOLVERS), default=["RK4", "Adaptive RK45"])
        use_j2 = st.checkbox("Include J₂ perturbation", value=True)
        periods = st.slider("Orbital periods", 0.5, 3.0, 1.0, 0.5)
        step = st.number_input("Maximum integration step (s)", min_value=1, max_value=120, value=30)
        with st.expander("RK45 accuracy"):
            rtol_exp = st.slider("Relative tolerance exponent", -12, -3, -8, format="1e%d")
            atol_r_exp = st.slider("Position tolerance exponent (km)", -13, -3, -8, format="1e%d")
            atol_v_exp = st.slider("Velocity tolerance exponent (km/s)", -14, -3, -11, format="1e%d")
        run = st.form_submit_button("Run simulation", type="primary")
    st.caption("Offline mode uses bundled historical TLEs.")

if run:
    if not methods:
        st.warning("Choose at least one solver.")
    else:
        try:
            with st.spinner("Calculating orbits…"):
                data = load_reference(satellite, periods)
                y0 = data.states[0]
                force = partial(rhs, j2=use_j2)
                accel = partial(acceleration, j2=use_j2)
                predictions, errors, rows, failures = {}, {}, [], []
                for name in methods:
                    try:
                        start = perf_counter()
                        if SOLVERS[name] == "rk45":
                            solution = solve_rk45(
                                force, y0, data.times, rtol=10.0**rtol_exp,
                                atol=np.repeat([10.0**atol_r_exp, 10.0**atol_v_exp], 3),
                                initial_step=step, max_step=step,
                            )
                        else:
                            solution = solve_fixed(force, y0, data.times, step, SOLVERS[name], accel)
                        runtime_ms = (perf_counter() - start) * 1000
                        metrics, errors[name] = position_metrics(solution.y, data.states)
                        predictions[name] = solution.y
                        rows.append({
                            "Solver": name, "RMSE (km)": metrics["position_rmse_km"],
                            "Max error (km)": metrics["max_position_error_km"],
                            "Final error (km)": metrics["final_drift_km"], "Runtime (ms)": runtime_ms,
                            "Accepted steps": solution.accepted_steps, "Rejected steps": solution.rejected_steps,
                        })
                    except (ArithmeticError, ValueError, RuntimeError) as error:
                        failures.append(f"{name}: {error}")
                st.session_state.orbit_result = (satellite, use_j2, data, predictions, errors, rows, failures)
        except (ArithmeticError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Could not prepare the offline trajectory. {error}")
            
            orbit_tab, conservation_tab, results_tab = st.tabs(["Orbit & accuracy", "Conservation", "Project experiments"])
result = st.session_state.get("orbit_result")
orbit_tab, conservation_tab, results_tab = st.tabs(
    ["Orbit & accuracy", "Conservation", "Project experiments"]
)
result = st.session_state.get("orbit_result")

with orbit_tab:
    if result is None:
        st.info("Choose a satellite and click **Run simulation** in the sidebar to display its orbit.")
    else:
        # Keep your existing orbit display code here, indented.
        name, j2, data, predictions, errors, rows, failures = result
        st.subheader(f"{name} · {'Two-body + J₂' if j2 else 'Two-body'}")
        st.caption(f"Historical TLE epoch {data.metadata['tle_epoch_utc']} · TEME · 60 s output spacing")
        for failure in failures:
            st.warning(failure)
        st.plotly_chart(orbit_figure(data.states, predictions), config={"displaylogo": False})
        if rows:
            st.subheader("Solver comparison")
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption("Runtime measures integration only. Final error is the position discrepancy at the last epoch.")
            st.line_chart(pd.DataFrame(errors, index=pd.Index(data.times / 60, name="Elapsed time (min)")),
                          y_label="3D position error (km)")
            
with conservation_tab:
    if result is None or not result[3]:
        st.info("Run a simulation to see conservation plots.")
    else:
        _, j2, data, predictions, _, _, _ = result

        drift = {
            name: conservation(states, j2)
            for name, states in predictions.items()
        }

        time = data.times / 60

        def drift_chart(component):
            fig = go.Figure()

            for name, values in drift.items():
                error = values[component]

                fig.add_trace(go.Scatter(
                    x=time,
                    y=np.maximum(error, 1e-16),
                    mode="lines",
                    name=name,
                    line=dict(width=2)
                ))

            
            fig.update_layout(
                xaxis_title="Elapsed time (minutes)",
                yaxis_title="Relative drift (log scale)",
                yaxis_type="log",
                legend=dict(
                    orientation="h",
                    yanchor="top",
                    y=-0.28,
                    xanchor="center",
                    x=0.5
                ),
                margin=dict(l=65, r=20, t=25, b=120),
                height=480
)

            fig.update_yaxes(exponentformat="e")

            return fig

        left, right = st.columns(2)

        with left:
            st.subheader("Specific energy")
            st.plotly_chart(
                drift_chart(0),
                use_container_width=True
            )

        with right:
            st.subheader(
                "Axial angular momentum (h_z)"
                if j2 else "Angular momentum magnitude"
            )
            st.plotly_chart(
                drift_chart(1),
                use_container_width=True
            )

        st.caption(
            "Logarithmic scale: errors below 1e-16 "
            "are displayed at 1e-16 for visualization."
        )            
with results_tab:
    st.caption("Saved ISS experiments from the original project. These figures are independent of the current settings.")
    for title, filename in (
        ("Log–log convergence against the Kepler solution", "fig4_convergence_loglog.png"),
        ("Lagrange and cubic spline trajectory reconstruction", "fig5_interpolation_comparison.png"),
    ):
        st.subheader(title)
        figure = ROOT / "figures" / filename
        if figure.is_file():
            st.image(str(figure))
        else:
            st.info(f"Missing project figure: figures/{filename}")
            