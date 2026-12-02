"""Offline scientific regression checks. Run python -m unittest discover -s tests -v."""
from functools import partial
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import requests

from data_loader import FALLBACK, validate_record, parse_tle, fetch_tle, propagate_record, build_datasets
from interpolators import local_lagrange, global_lagrange, NaturalCubicSpline, thomas_solve
from ode_solvers import solve_fixed, solve_rk45
from orbital_physics import MU, R_E, J2, acceleration, rhs, orbital_period, kepler_reference, specific_energy, angular_momentum


class NumericalTests(unittest.TestCase):
    def setUp(self):
        radius = 7000.0
        self.circular = np.array([radius, 0, 0, 0, np.sqrt(MU/radius), 0])
        self.period = orbital_period(self.circular)

    def test_kepler_matches_analytic_circular_orbit(self):
        t = np.linspace(0, 3*self.period, 151)
        state = kepler_reference(self.circular, t)
        phase = 2*np.pi*t/self.period
        exact = 7000*np.column_stack((np.cos(phase), np.sin(phase), np.zeros_like(t)))
        np.testing.assert_allclose(state[:, :3], exact, atol=1e-9)
        np.testing.assert_allclose(specific_energy(state), specific_energy(self.circular), atol=1e-11)

    def test_kepler_eccentric_orbit_invariants_and_period_return(self):
        a, e = 26560, 0.7
        radius = a*(1-e)
        state = np.array([radius, 0, 0, 0, np.sqrt(MU*(1+e)/radius), 0])
        period = orbital_period(state)
        result = kepler_reference(state, np.linspace(0, 2*period, 201))
        np.testing.assert_allclose(result[-1], state, atol=2e-8)
        np.testing.assert_allclose(specific_energy(result), specific_energy(state), rtol=1e-12)
        np.testing.assert_allclose(angular_momentum(result), angular_momentum(state), rtol=1e-12)

    def test_j2_matches_negative_potential_gradient(self):
        r = np.array([5100., -3200., 4300.])
        def potential(p):
            radius = np.linalg.norm(p)
            return -MU/radius*(1-J2*(R_E/radius)**2*0.5*(3*(p[2]/radius)**2-1))
        eps = 0.01
        gradient = np.array([(potential(r+np.eye(3)[i]*eps)-potential(r-np.eye(3)[i]*eps))/(2*eps) for i in range(3)])
        np.testing.assert_allclose(acceleration(0, r, True), -gradient, rtol=2e-9)

    def test_fixed_solver_orders_against_closed_form(self):
        times = np.array([0, self.period/5])
        exact = kepler_reference(self.circular, times)[-1, :3]
        for method, theory in [("euler", 1), ("verlet", 2), ("rk4", 4)]:
            errors = []
            for step in [20, 10]:
                sol = solve_fixed(rhs, self.circular, times, step, method, accel=acceleration)
                errors.append(np.linalg.norm(sol.y[-1, :3]-exact))
            order = np.log2(errors[0]/errors[1])
            self.assertAlmostEqual(order, theory, delta=0.12, msg=method)

    def test_verlet_central_angular_momentum_and_bounded_energy(self):
        t = np.arange(0, self.period*10, 30)
        sol = solve_fixed(rhs, self.circular, t, 30, "verlet", accel=acceleration)
        energy_error = np.abs(specific_energy(sol.y)/specific_energy(self.circular)-1)
        h_error = np.abs(angular_momentum(sol.y)/angular_momentum(self.circular)-1)
        self.assertLess(energy_error.max(), 1e-5)
        self.assertLess(h_error.max(), 1e-12)

    def test_rk45_accuracy_rejection_and_tolerance_response(self):
        times = np.array([0., self.period/3])
        exact = kepler_reference(self.circular, times)[-1, :3]
        errors, counts = [], []
        for tol in [1e-6, 1e-10]:
            sol = solve_rk45(rhs, self.circular, times, rtol=tol, atol=tol*0.001,
                             initial_step=1000, max_step=1000)
            errors.append(np.linalg.norm(sol.y[-1, :3]-exact))
            counts.append(sol.accepted_steps)
            self.assertGreater(sol.rejected_steps, 0)
            self.assertEqual(sol.nfev, 7*(sol.accepted_steps+sol.rejected_steps))
        self.assertLess(errors[1], 1e-4)
        self.assertLess(errors[1], errors[0]/100)
        self.assertGreater(counts[1], counts[0])

    def test_lagrange_reproduces_cubic_and_nodes(self):
        x = np.array([0, 0.2, 0.8, 1.4, 2.7, 3.0])
        polynomial = lambda z: z**3-2*z*z+4*z-1
        q = np.linspace(x[0], x[-1], 101)
        np.testing.assert_allclose(local_lagrange(x, polynomial(x), q), polynomial(q), atol=1e-12)
        np.testing.assert_allclose(global_lagrange(x, polynomial(x), q), polynomial(q), atol=1e-12)

    def test_spline_linear_nodes_and_natural_boundary(self):
        x = np.array([0, 0.4, 1.1, 2, 3.5])
        y = np.column_stack((3*x-1, -2*x+4))
        spline = NaturalCubicSpline(x, y)
        q = np.linspace(0, 3.5, 101)
        np.testing.assert_allclose(spline(q), np.column_stack((3*q-1, -2*q+4)), atol=1e-12)
        curved = NaturalCubicSpline(x, np.sin(x))
        np.testing.assert_allclose(curved(x), np.sin(x), atol=1e-12)
        np.testing.assert_array_equal(curved.M[[0, -1]], 0)
        # Interior second derivatives satisfy the actual spline equations.
        h = np.diff(x)
        for i in range(1, len(x)-1):
            residual = h[i-1]*curved.M[i-1]+2*(h[i-1]+h[i])*curved.M[i]+h[i]*curved.M[i+1]
            expected = 6*((np.sin(x[i+1])-np.sin(x[i]))/h[i]-(np.sin(x[i])-np.sin(x[i-1]))/h[i-1])
            np.testing.assert_allclose(residual, expected, atol=1e-12)

    def test_tridiagonal_against_independent_dense_solver(self):
        lower, diag, upper = np.array([1, 2, 3.]), np.array([5, 6, 7, 8.]), np.array([2, 1, 4.])
        matrix = np.diag(diag)+np.diag(lower, -1)+np.diag(upper, 1)
        b = np.arange(8.).reshape(4, 2)
        np.testing.assert_allclose(thomas_solve(lower, diag, upper, b), np.linalg.solve(matrix, b))

    def test_invalid_solver_and_interpolation_inputs(self):
        with self.assertRaises(ValueError):
            solve_fixed(rhs, self.circular, [0, 0], 10)
        with self.assertRaises(ValueError):
            solve_fixed(rhs, self.circular, [0, 1], 10, "verlet")
        with self.assertRaises(ValueError):
            local_lagrange([0, 1], [0, 1], [-0.1])
        with self.assertRaises(ValueError):
            NaturalCubicSpline([0, 0], [0, 1])


class DataTests(unittest.TestCase):
    def test_authentic_fallbacks_and_sampling(self):
        for record in FALLBACK.values():
            validate_record(record)
            data = propagate_record(record)
            np.testing.assert_allclose(np.diff(data.times), 60)
            self.assertGreaterEqual(data.metadata["covered_mean_motion_orbits"], 3)
            self.assertEqual(data.sparse.time_sec.iloc[-1], data.times[-1])
            self.assertTrue(np.all(np.isin(data.sparse.time_sec, data.times)))
            self.assertEqual(data.metadata["frame"], "TEME")

    def test_bad_response_and_catalog_mismatch(self):
        with self.assertRaises(ValueError):
            parse_tle("<html>No data</html>", 25544, "test")
        record = FALLBACK[25544]
        with self.assertRaises(ValueError):
            parse_tle(record.line1+"\n"+record.line2, 24876, "test")
        with self.assertRaises(ValueError):
            parse_tle(record.line1[:-1]+"2\n"+record.line2, 25544, "test")

    def test_offline_never_requests_and_exports_schema(self):
        with tempfile.TemporaryDirectory() as folder, patch("data_loader.requests.get", side_effect=AssertionError("Network used")):
            datasets = build_datasets(Path(folder), offline=True)
            self.assertEqual(list(datasets["iss"].dense),
                             ["time_sec", "x_km", "y_km", "z_km", "vx_kms", "vy_kms", "vz_kms"])
            self.assertTrue((Path(folder)/"data"/"iss_metadata.json").exists())
            self.assertEqual(datasets["iss"].metadata["source"], "historical_fallback")

    def test_failed_network_falls_back(self):
        with tempfile.TemporaryDirectory() as folder, patch("data_loader.requests.get", side_effect=requests.ConnectionError("simulated outage")):
            with self.assertWarns(UserWarning):
                record = fetch_tle(25544, Path(folder))
            self.assertEqual(record.source, "historical_fallback")
            self.assertIn("simulated outage", record.notice)

    def test_brief_sampling(self):
        data = propagate_record(FALLBACK[25544], sample_sec=30, sparse_sec=720)
        np.testing.assert_allclose(np.diff(data.times), 30)
        np.testing.assert_allclose(np.diff(data.sparse.time_sec)[:-1], 720)


if __name__ == "__main__":
    unittest.main()
