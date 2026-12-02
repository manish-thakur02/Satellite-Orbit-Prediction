"""Barycentric Lagrange and natural cubic splines, implemented with NumPy."""
from __future__ import annotations

import numpy as np


def _validate(x, y, query):
    x, y, query = np.asarray(x, float), np.asarray(y, float), np.asarray(query, float)
    if x.ndim != 1 or len(x) < 2 or y.ndim not in (1, 2) or len(y) != len(x):
        raise ValueError("At least two nodes and matching scalar/vector values are required.")
    if query.ndim != 1 or np.any(~np.isfinite(query)):
        raise ValueError("Queries must be a finite one-dimensional array.")
    if np.any(~np.isfinite(x)) or np.any(np.diff(x) <= 0) or np.any(~np.isfinite(y)):
        raise ValueError("Nodes must be finite, distinct, and increasing; values must be finite.")
    if len(query) and (query.min() < x[0] or query.max() > x[-1]):
        raise ValueError("Extrapolation is disabled: queries must be inside the data interval.")
    scalar = y.ndim == 1
    return x, y[:, None] if scalar else y, query, scalar


def _barycentric(x, y, query):
    # Affine normalization avoids huge products when x is in seconds.
    z = (x-x[0])/(x[-1]-x[0])
    q = (query-x[0])/(x[-1]-x[0])
    differences = z[:, None]-z[None, :]
    np.fill_diagonal(differences, 1)
    weights = 1/np.prod(differences, axis=1)
    weights /= np.max(np.abs(weights))
    out = np.empty((len(q), y.shape[1]))
    for i, value in enumerate(q):
        delta = value-z
        exact = np.flatnonzero(np.abs(delta) <= 4*np.finfo(float).eps)
        if len(exact):
            out[i] = y[exact[0]]
        else:
            terms = weights/delta
            denominator = np.sum(terms)
            if denominator == 0:
                raise FloatingPointError("Global Lagrange interpolation is ill-conditioned.")
            out[i] = terms@y/denominator
    return out


def global_lagrange(x, y, query):
    """Single high-degree polynomial. Use small subsets: conditioning degrades."""
    x, y, q, scalar = _validate(x, y, query)
    out = _barycentric(x, y, q)
    return out[:, 0] if scalar else out


def local_lagrange(x, y, query, points: int = 4):
    """Piecewise cubic by a sliding four-node window (fewer if unavailable)."""
    x, y, q, scalar = _validate(x, y, query)
    if points < 2 or int(points) != points:
        raise ValueError("Window size must be an integer >= 2.")
    count = min(int(points), len(x))
    left = np.searchsorted(x, q, side="right")-1
    starts = np.clip(left-(count-2)//2, 0, len(x)-count)
    out = np.empty((len(q), y.shape[1]))
    for start in np.unique(starts):
        mask = starts == start
        out[mask] = _barycentric(x[start:start+count], y[start:start+count], q[mask])
    return out[:, 0] if scalar else out


def thomas_solve(lower, diagonal, upper, rhs):
    """Solve a tridiagonal system without forming an inverse or dense matrix."""
    diagonal, rhs = np.array(diagonal, float, copy=True), np.array(rhs, float, copy=True)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    n = len(diagonal)
    if len(lower) != max(0, n-1) or len(upper) != max(0, n-1) or len(rhs) != n:
        raise ValueError("Invalid tridiagonal dimensions.")
    if n == 0:
        return rhs
    for i in range(1, n):
        if abs(diagonal[i-1]) < np.finfo(float).tiny:
            raise ValueError("Zero pivot in tridiagonal solve.")
        factor = lower[i-1]/diagonal[i-1]
        diagonal[i] -= factor*upper[i-1]
        rhs[i] -= factor*rhs[i-1]
    if abs(diagonal[-1]) < np.finfo(float).tiny:
        raise ValueError("Zero pivot in tridiagonal solve.")
    rhs[-1] /= diagonal[-1]
    for i in range(n-2, -1, -1):
        rhs[i] = (rhs[i]-upper[i]*rhs[i+1])/diagonal[i]
    return rhs


class NaturalCubicSpline:
    """C2 spline with zero second derivatives at the two endpoints."""
    def __init__(self, x, y):
        self.x, self.y, _, self.scalar = _validate(x, y, np.empty(0))
        h = np.diff(self.x)
        self.M = np.zeros_like(self.y)
        if len(self.x) > 2:
            slopes = np.diff(self.y, axis=0)/h[:, None]
            rhs = 6*np.diff(slopes, axis=0)
            self.M[1:-1] = thomas_solve(h[1:-1], 2*(h[:-1]+h[1:]), h[1:-1], rhs)

    def __call__(self, query):
        _, _, q, _ = _validate(self.x, self.y, query)
        i = np.clip(np.searchsorted(self.x, q, side="right")-1, 0, len(self.x)-2)
        h = self.x[i+1]-self.x[i]
        a = (self.x[i+1]-q)/h
        b = (q-self.x[i])/h
        out = a[:, None]*self.y[i]+b[:, None]*self.y[i+1]
        out += ((a**3-a)[:, None]*self.M[i]+(b**3-b)[:, None]*self.M[i+1])*(h*h/6)[:, None]
        return out[:, 0] if self.scalar else out
