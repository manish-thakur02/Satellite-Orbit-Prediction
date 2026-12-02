"""Cartesian gravity, invariants, and an independent elliptic Kepler reference.

Units are km, s, and km/s throughout. The short-arc numerical comparison
treats the axes of TEME as inertially fixed; no TEME-to-GCRF transformation
or rotating-frame terms are included.
"""
from __future__ import annotations

import numpy as np

MU = 398600.4418
R_E = 6378.137
J2 = 1.08262668e-3


def acceleration(t: float, r: np.ndarray, j2: bool = False) -> np.ndarray:
    """Central gravity plus the optional Cartesian J2 correction."""
    r = np.asarray(r, dtype=float)
    radius = np.linalg.norm(r)
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("Position must have a finite, nonzero radius.")
    a = -MU * r / radius**3
    if j2:
        z2_r2 = (r[2] / radius)**2
        factor = 1.5 * J2 * MU * R_E**2 / radius**5
        a += factor * r * np.array([5*z2_r2-1, 5*z2_r2-1, 5*z2_r2-3])
    return a


def rhs(t: float, y: np.ndarray, j2: bool = False) -> np.ndarray:
    return np.concatenate((y[3:], acceleration(t, y[:3], j2)))


def specific_energy(states: np.ndarray) -> np.ndarray:
    """Two-body specific mechanical energy; not an invariant with J2 enabled."""
    states = np.asarray(states, dtype=float)
    return np.sum(states[..., 3:]**2, axis=-1)/2 - MU/np.linalg.norm(states[..., :3], axis=-1)


def angular_momentum(states: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=float)
    return np.linalg.norm(np.cross(states[..., :3], states[..., 3:]), axis=-1)


def orbital_period(y0: np.ndarray) -> float:
    energy = float(specific_energy(y0))
    if energy >= 0:
        raise ValueError("An elliptic orbit is required.")
    a = -MU/(2*energy)
    return float(2*np.pi*np.sqrt(a**3/MU))


def time_grid(duration: float, step: float, *, cover: bool = False) -> np.ndarray:
    """Start at zero; either end exactly or round up to the next regular sample.

    cover=True keeps every interval exactly `step` and covers at least duration.
    Otherwise the last interval may be shortened to end exactly at duration.
    """
    if not np.isfinite(duration) or duration <= 0 or not np.isfinite(step) or step <= 0:
        raise ValueError("Duration and step must be finite and positive.")
    if cover:
        return np.arange(int(np.ceil(duration/step))+1, dtype=float)*step
    n = int(np.floor(duration/step))
    t = np.arange(n+1, dtype=float)*step
    if duration - t[-1] > 1e-10:
        t = np.append(t, duration)
    else:
        t[-1] = duration
    return t


def kepler_reference(y0: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Analytical elliptic two-body solution via eccentric anomaly and f,g.

    Solves only Kepler's scalar algebraic equation using Newton iteration.
    No numerical ODE solver or SciPy is used. This avoids comparing two
    integrations of the same discretized differential equation.
    """
    y0 = np.asarray(y0, dtype=float)
    times = np.asarray(times, dtype=float)
    r0, v0 = y0[:3], y0[3:]
    rmag = np.linalg.norm(r0)
    energy = float(specific_energy(y0))
    if energy >= 0:
        raise ValueError("Kepler reference supports bound elliptic states only.")
    a = -MU/(2*energy)
    n = np.sqrt(MU/a**3)
    # e cos(E0), e sin(E0) remain regular in the circular-orbit limit.
    ec = 1-rmag/a
    es = np.dot(r0, v0)/np.sqrt(MU*a)
    e = np.hypot(ec, es)
    if e >= 1:
        raise ValueError("An eccentricity below one is required.")
    E0 = np.arctan2(es, ec) if e > 1e-14 else 0.0
    M0 = E0-es
    M = M0+n*times
    # Keep phase bounded to preserve accuracy over multiple revolutions.
    M = (M+np.pi) % (2*np.pi)-np.pi
    E = M+0.85*e*np.sign(np.sin(M))
    for _ in range(100):
        correction = (E-e*np.sin(E)-M)/(1-e*np.cos(E))
        E -= correction
        if np.max(np.abs(correction), initial=0) < 2e-14:
            break
    else:
        raise RuntimeError("Kepler equation did not converge.")
    dE = E-E0
    c, s = np.cos(dE), np.sin(dE)
    radius = a*(1-e*np.cos(E))
    f = 1-a/rmag*(1-c)
    # g = dt - (dE-sin(dE))/n, written without revolution cancellation.
    g = (s-e*(np.sin(E)-np.sin(E0)))/n
    fdot = -np.sqrt(MU*a)*s/(radius*rmag)
    gdot = 1-a/radius*(1-c)
    r = f[:, None]*r0+g[:, None]*v0
    v = fdot[:, None]*r0+gdot[:, None]*v0
    return np.column_stack((r, v))
