# Validation of the delivered project

Validated on Python 3.14.7 with the exact packages listed in `requirements-lock.txt`.

- **15 offline regression tests passed.** These check circular and eccentric Kepler reference states, J2 against a potential gradient, fixed-solver orders, Verlet invariants, adaptive RK45 accuracy and rejected steps, interpolation properties, tridiagonal solves, valid TLEs, sampling, and network-failure fallback.
- **Live CelesTrak run passed:** ISS and Molniya TLEs were fetched successfully on 2026-10-17. The final packaged results reuse those same records through the six-hour cache, with 60-second reference sampling and 15-minute sparse observations.
- **Full offline run passed:** authentic historical TLEs, 30-second sampling, 12-minute sparse observations, all four experiments, and all five figures. This alternate run was kept outside the delivered project to avoid mixing results.
- **Convergence checks passed:** measured live-data orders 0.9917, 2.0001, and 4.0272 for Euler, Verlet, and RK4 respectively.
- **Artifact checks passed:** 35 metric rows; seven-column state CSVs; finite data; cadences and endpoint inclusion; exact compatibility-copy equality; propagation and held-out interpolation metrics independently recalculated from exported histories; five 300-dpi PNGs.
- **Visual checks completed:** all five figures inspected for layout and labels. The model-comparison figure includes a magnified J2 panel to make its residual visible.
- **Beamer structure checked:** three balanced frames and tables. A LaTeX compiler was not run.

`results/validation_summary.json` records the final artifact checks and image dimensions. `results/run_manifest.json` records runtime versions, parameters, TLEs, epochs, and data sources. The main benchmark operates on ISS; the companion ephemeris is supplied as an additional dataset.

These checks validate the implementation and experiment outputs. The SGP4 reference is modeled from TLEs and is not a measurement of physical satellite truth.
