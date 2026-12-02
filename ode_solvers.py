"""NumPy implementations of Euler, velocity Verlet, RK4, and DP5(4).

All solvers land on requested output times. They never linearly interpolate
an adaptive solution, which would mask high-order accuracy. Velocity Verlet
requires acceleration independent of velocity. Its energy error is typically
bounded for stable fixed steps; it does not conserve energy exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

RHS = Callable[[float, np.ndarray], np.ndarray]


@dataclass
class Solution:
    t: np.ndarray
    y: np.ndarray
    nfev: int
    accepted_steps: int
    rejected_steps: int
    step_sizes: np.ndarray


def _inputs(y0: np.ndarray, times: np.ndarray, dt: float):
    y0 = np.asarray(y0, dtype=float)
    t = np.asarray(times, dtype=float)
    if y0.shape != (6,) or not np.all(np.isfinite(y0)):
        raise ValueError("Initial state must have six finite components.")
    if t.ndim != 1 or len(t) == 0 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("Output times must be a finite, strictly increasing vector.")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Step size must be positive and finite.")
    return y0.copy(), t


def euler_step(fun: RHS, t: float, y: np.ndarray, h: float) -> np.ndarray:
    return y+h*fun(t, y)


def rk4_step(fun: RHS, t: float, y: np.ndarray, h: float) -> np.ndarray:
    k1 = fun(t, y)
    k2 = fun(t+h/2, y+h*k1/2)
    k3 = fun(t+h/2, y+h*k2/2)
    k4 = fun(t+h, y+h*k3)
    return y+h*(k1+2*k2+2*k3+k4)/6


def velocity_verlet_step(accel: RHS, t: float, y: np.ndarray, h: float) -> np.ndarray:
    a0 = accel(t, y[:3])
    r1 = y[:3]+h*y[3:]+0.5*h*h*a0
    a1 = accel(t+h, r1)
    v1 = y[3:]+0.5*h*(a0+a1)
    return np.concatenate((r1, v1))


def solve_fixed(fun: RHS, y0: np.ndarray, times: np.ndarray, dt: float = 30,
                method: str = "rk4", accel: RHS | None = None) -> Solution:
    y, times = _inputs(y0, times, dt)
    if method not in {"euler", "verlet", "rk4"}:
        raise ValueError("Method must be euler, verlet, or rk4.")
    if method == "verlet" and accel is None:
        raise ValueError("Velocity Verlet requires a position-only acceleration function.")
    output = np.empty((len(times), 6))
    output[0] = y
    t, sizes = float(times[0]), []
    for i, target in enumerate(times[1:], 1):
        # Avoid an unintended microscopic extra step when times differ by rounding.
        while target-t > 1e-10:
            h = min(dt, float(target-t))
            if method == "verlet":
                y = velocity_verlet_step(accel, t, y, h)
            elif method == "euler":
                y = euler_step(fun, t, y, h)
            else:
                y = rk4_step(fun, t, y, h)
            t += h
            sizes.append(h)
        t = float(target)
        output[i] = y
    if not np.all(np.isfinite(output)):
        raise FloatingPointError("Integration produced a nonfinite state.")
    calls = {"euler": 1, "verlet": 2, "rk4": 4}[method]*len(sizes)
    return Solution(times, output, calls, len(sizes), 0, np.asarray(sizes))


# Dormand-Prince coefficients: the fifth-order solution and embedded fourth
# order estimate share stages. Explicit entries make the tableau reviewable.
_C = (0, 1/5, 3/10, 4/5, 8/9, 1, 1)
_A = ((), (1/5,), (3/40, 9/40), (44/45, -56/15, 32/9),
      (19372/6561, -25360/2187, 64448/6561, -212/729),
      (9017/3168, -355/33, 46732/5247, 49/176, -5103/18656),
      (35/384, 0, 500/1113, 125/192, -2187/6784, 11/84))
_B5 = np.array([35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0])
_B4 = np.array([5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40])


def solve_rk45(fun: RHS, y0: np.ndarray, times: np.ndarray, *, rtol: float = 1e-8,
               atol: float | np.ndarray = 1e-10, initial_step: float = 30,
               max_step: float = 300, max_attempts: int = 1_000_000) -> Solution:
    """Adaptive DP5(4); accept the fifth-order state using a scaled RMS norm.

    scale_i = atol_i + rtol * max(|y_i|, |y_new_i|). Absolute tolerances
    therefore have each component's units; rtol and the error norm are unitless.
    Endpoint/output truncation can limit accepted steps independently of error.
    """
    y, times = _inputs(y0, times, initial_step)
    atol = np.broadcast_to(np.asarray(atol, dtype=float), y.shape)
    if not np.isfinite(rtol) or rtol <= 0 or np.any(~np.isfinite(atol)) or np.any(atol <= 0):
        raise ValueError("Tolerances must be finite and positive.")
    if not np.isfinite(max_step) or max_step <= 0 or max_attempts <= 0:
        raise ValueError("max_step and max_attempts must be positive.")
    out = np.empty((len(times), 6))
    out[0] = y
    t, proposed = float(times[0]), min(initial_step, max_step)
    accepted, rejected, attempts, sizes = 0, 0, 0, []
    for i, target in enumerate(times[1:], 1):
        while target-t > 1e-10:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError("RK45 exceeded its allowed step attempts.")
            h = min(proposed, max_step, float(target-t))
            if h < 10*np.spacing(max(abs(t), 1.0)):
                raise RuntimeError("RK45 step underflow; inspect the state and tolerances.")
            stages = []
            for c, row in zip(_C, _A):
                increment = sum((a*k for a, k in zip(row, stages)), start=np.zeros(6))
                stages.append(fun(t+c*h, y+h*increment))
            K = np.stack(stages)
            candidate = y+h*(_B5@K)
            local_error = h*((_B5-_B4)@K)
            scale = atol+rtol*np.maximum(np.abs(y), np.abs(candidate))
            norm = np.sqrt(np.mean((local_error/scale)**2))
            if not np.isfinite(norm) or not np.all(np.isfinite(candidate)):
                raise FloatingPointError("RK45 produced a nonfinite error or state.")
            factor = 5.0 if norm == 0 else float(np.clip(0.9*norm**(-0.2), 0.2, 5.0))
            if norm <= 1:
                y = candidate
                t += h
                accepted += 1
                sizes.append(h)
            else:
                rejected += 1
                factor = min(1.0, factor)
            proposed = h*factor
        t = float(target)
        out[i] = y
    return Solution(times, out, 7*attempts, accepted, rejected, np.asarray(sizes))
