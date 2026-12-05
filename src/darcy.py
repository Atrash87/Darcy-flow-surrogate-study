"""Cell-centred finite-volume solver for steady, isotropic Darcy flow.

Problem
-------
    -div(k(x, y) grad(p)) = 0 in (0, 1) x (0, 1)

Boundary conditions
-------------------
    p = 1 on x = 0 (left)
    p = 0 on x = 1 (right)
    n . k grad(p) = 0 on y = 0 and y = 1 (top/bottom)

Parameterization
----------------
    params = (logk_mean, logk_amp, pattern_angle_deg)

The angle rotates the spatial scalar heterogeneity pattern. It does not
represent an anisotropic permeability tensor.

The implementation preserves the return signature:
    pressure, X, Y, q_left = solve_darcy(...)
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def make_logk_field(
    X: np.ndarray,
    Y: np.ndarray,
    params: tuple[float, float, float],
) -> np.ndarray:
    """Evaluate scalar log-permeability at cell centres."""
    if len(params) != 3:
        raise ValueError("params must be (logk_mean, logk_amp, pattern_angle_deg)")

    logk_mean, logk_amp, angle_deg = map(float, params)
    theta = np.deg2rad(angle_deg)

    xr = np.cos(theta) * X + np.sin(theta) * Y
    yr = -np.sin(theta) * X + np.cos(theta) * Y

    basis = (
        np.sin(2.0 * np.pi * xr) * np.cos(2.0 * np.pi * yr)
        + 0.5 * np.sin(4.0 * np.pi * xr) * np.sin(2.0 * np.pi * yr)
        + 0.3 * np.cos(6.0 * np.pi * xr) * np.cos(2.0 * np.pi * yr)
    )
    return logk_mean + logk_amp * basis


def _solve_cell_permeability(k: np.ndarray, p_left: float, p_right: float) -> np.ndarray:
    """Solve -div(k grad p) = 0 for a cell-centred permeability array k[ny, nx].

    Harmonic averaging at interior faces, Dirichlet p_left / p_right on the left
    and right boundary (half-cell distance), no flow through top and bottom.
    The matrix is assembled with array operations (same discretization as the
    original loop version, checked to agree to about 1e-13).
    """
    ny, nx = k.shape
    hx, hy = 1.0 / nx, 1.0 / ny
    kx = 2.0 * k[:, :-1] * k[:, 1:] / (k[:, :-1] + k[:, 1:])
    ky = 2.0 * k[:-1, :] * k[1:, :] / (k[:-1, :] + k[1:, :])
    gx = kx / hx**2          # (ny, nx-1) between (j,i) and (j,i+1)
    gy = ky / hy**2          # (ny-1, nx) between (j,i) and (j+1,i)
    gl = 2.0 * k[:, 0] / hx**2
    gr = 2.0 * k[:, -1] / hx**2

    ids = np.arange(nx * ny).reshape(ny, nx)
    diag = np.zeros((ny, nx))
    diag[:, :-1] += gx
    diag[:, 1:] += gx
    diag[:-1, :] += gy
    diag[1:, :] += gy
    diag[:, 0] += gl
    diag[:, -1] += gr
    rhs = np.zeros((ny, nx))
    rhs[:, 0] += gl * p_left
    rhs[:, -1] += gr * p_right

    a, b = ids[:, :-1].ravel(), ids[:, 1:].ravel()
    c, d = ids[:-1, :].ravel(), ids[1:, :].ravel()
    rows = np.concatenate([ids.ravel(), a, b, c, d])
    cols = np.concatenate([ids.ravel(), b, a, d, c])
    vals = np.concatenate([diag.ravel(), -gx.ravel(), -gx.ravel(), -gy.ravel(), -gy.ravel()])
    A = coo_matrix((vals, (rows, cols)), shape=(nx * ny, nx * ny)).tocsc()
    return spsolve(A, rhs.ravel()).reshape(ny, nx)


solve_from_permeability = _solve_cell_permeability  # public alias (used by v2 fracture cases)


def solve_darcy(
    nx: int = 64,
    ny: int = 64,
    params: tuple[float, float, float] = (0.0, 1.0, 0.0),
    *,
    p_left: float = 1.0,
    p_right: float = 0.0,
):
    """Solve steady scalar Darcy flow; return pressure, coordinates and inflow."""
    if not isinstance(nx, (int, np.integer)) or not isinstance(ny, (int, np.integer)):
        raise TypeError("nx and ny must be integers")
    if nx < 2 or ny < 2:
        raise ValueError("nx and ny must both be at least 2")
    if not np.isfinite(p_left) or not np.isfinite(p_right):
        raise ValueError("Boundary pressures must be finite")

    hx, hy = 1.0 / nx, 1.0 / ny
    x = (np.arange(nx, dtype=float) + 0.5) * hx
    y = (np.arange(ny, dtype=float) + 0.5) * hy
    X, Y = np.meshgrid(x, y)

    logk = make_logk_field(X, Y, params)
    with np.errstate(over="raise", invalid="raise"):
        k = np.exp(logk)
    if not np.all(np.isfinite(k)) or np.any(k <= 0.0):
        raise ValueError("Permeability must be finite and strictly positive")

    pressure = _solve_cell_permeability(k, p_left, p_right)
    q_left = float(np.sum(k[:, 0] * (p_left - pressure[:, 0]) / (0.5 * hx)) * hy)
    return pressure, X, Y, q_left


def boundary_fluxes(
    p: np.ndarray,
    params: tuple[float, float, float],
    nx: int | None = None,
    ny: int | None = None,
    *,
    p_left: float = 1.0,
    p_right: float = 0.0,
) -> tuple[float, float]:
    """Return positive left inflow and positive right outflow."""
    p = np.asarray(p, dtype=float)
    if p.ndim != 2:
        raise ValueError("p must be a two-dimensional pressure array")
    inferred_ny, inferred_nx = p.shape
    nx = inferred_nx if nx is None else nx
    ny = inferred_ny if ny is None else ny
    if (ny, nx) != p.shape:
        raise ValueError("nx and ny must match the shape of p")

    hx, hy = 1.0 / nx, 1.0 / ny
    x = (np.arange(nx, dtype=float) + 0.5) * hx
    y = (np.arange(ny, dtype=float) + 0.5) * hy
    X, Y = np.meshgrid(x, y)
    k = np.exp(make_logk_field(X, Y, params))

    q_left = float(np.sum(k[:, 0] * (p_left - p[:, 0]) / (0.5 * hx)) * hy)
    q_right = float(np.sum(k[:, -1] * (p[:, -1] - p_right) / (0.5 * hx)) * hy)
    return q_left, q_right


def interior_flux_mean(p: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Flux through the domain, averaged over all interior vertical faces.

    p, k: arrays of shape (n_cases, ny, nx) (cell-centred pressure and
    permeability). For an exact discrete solution every face carries the same
    flux, equal to the boundary inflow. For an approximate pressure field the
    face fluxes scatter around the true value, and averaging over the nx - 1
    faces cancels much of that scatter, whereas the boundary inflow uses only
    the first half-cell. Returns an array of shape (n_cases,).
    """
    p = np.asarray(p, dtype=float)
    k = np.asarray(k, dtype=float)
    n, ny, nx = p.shape
    hx, hy = 1.0 / nx, 1.0 / ny
    kx = 2.0 * k[:, :, :-1] * k[:, :, 1:] / (k[:, :, :-1] + k[:, :, 1:])
    q = (kx * (p[:, :, :-1] - p[:, :, 1:]) / hx).sum(axis=1) * hy   # (n, nx-1)
    return q.mean(axis=1)


if __name__ == "__main__":
    p, X, Y, q = solve_darcy(nx=32, ny=24, params=(0.0, 0.0, 0.0))
    p_exact = 1.0 - X
    q_left, q_right = boundary_fluxes(p, (0.0, 0.0, 0.0))
    print("Constant-k verification")
    print(f"max pressure error : {np.max(np.abs(p - p_exact)):.3e}")
    print(f"left/right flux    : {q_left:.12f} / {q_right:.12f}")
