"""Version 2: Darcy flow with high-permeability fracture channels.

Permeability: log k = a * Psi_0(x, y) + ln(10) * c * F(x, y), with the same background
pattern Psi_0 as version 1 (angle 0, mean 0) and F a smooth fracture indicator
(max over fractures of exp(-(d / w)^2), d = distance to the fracture segment, w = fracture
half-width in cells times the cell size).

Parameters (unit cube -> physical):
    amp   a      in [0.2, 0.8]   background heterogeneity strength
    n     number of fractures in {1, 2, 3} (fixed template centres, first n used)
    L     fracture length in [0.3, 0.9]
    phi   orientation in degrees, [0, 180), measured from the flow (x) direction
    c     log10 permeability contrast fracture / matrix, in [1, 3]  (aperture proxy)
The fracture width is a fixed setting (default 1.5 cells), varied only in the sharpness study.
Flow: p = 1 left, p = 0 right, no flow top and bottom, as in version 1.
"""
from __future__ import annotations
import numpy as np
from darcy import make_logk_field, solve_from_permeability

NAMES = ["amp", "n_fractures", "length", "angle_deg", "log10_contrast"]
LOW = np.array([0.2, 1.0, 0.3, 0.0, 1.0])
HIGH = np.array([0.8, 3.0, 0.9, 180.0, 3.0])
CENTRES = np.array([[0.50, 0.50], [0.30, 0.72], [0.70, 0.28]])
NX = 64


def to_physical(U: np.ndarray) -> np.ndarray:
    U = np.atleast_2d(U)
    P = LOW + U * (HIGH - LOW)
    P[:, 1] = np.minimum(np.floor(1.0 + U[:, 1] * 3.0), 3.0)   # integer fracture count
    return P


def features(U: np.ndarray) -> np.ndarray:
    """Regression inputs: orientation is periodic (0 and 180 degrees are the same fracture), so it enters as
    (cos 2phi, sin 2phi). Order: amp, n, length, log10 contrast, cos2phi, sin2phi (all scaled to about [0, 1])."""
    P = to_physical(U); a = np.deg2rad(2.0 * P[:, 3])
    return np.column_stack([U[:, 0], (P[:, 1] - 1) / 2, U[:, 2], U[:, 4], 0.5 + 0.5 * np.cos(a), 0.5 + 0.5 * np.sin(a)])


def logk_field(p: np.ndarray, nx: int = NX, width_cells: float = 1.5) -> np.ndarray:
    amp, n, length, phi, c = p
    x = (np.arange(nx) + 0.5) / nx
    X, Y = np.meshgrid(x, x)
    base = make_logk_field(X, Y, (0.0, amp, 0.0))
    w = width_cells / nx
    u = np.array([np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))])
    F = np.zeros_like(X)
    for cx, cy in CENTRES[: int(n)]:
        dx, dy = X - cx, Y - cy
        t = np.clip(dx * u[0] + dy * u[1], -length / 2, length / 2)
        d2 = (dx - t * u[0]) ** 2 + (dy - t * u[1]) ** 2
        F = np.maximum(F, np.exp(-d2 / w**2))
    return base + np.log(10.0) * c * F


def solve_many(U: np.ndarray, nx: int = NX, width_cells: float = 1.5):
    """Return pressure snapshots (n, nx*nx), permeability fields (n, nx, nx), boundary flux (n,)."""
    P = to_physical(U)
    S, K, Q = [], [], []
    h = 1.0 / nx
    for p in P:
        k = np.exp(logk_field(p, nx, width_cells))
        pr = solve_from_permeability(k, 1.0, 0.0)
        S.append(pr.ravel()); K.append(k)
        Q.append(float(np.sum(k[:, 0] * (1.0 - pr[:, 0]) / (0.5 * h)) * h))
    return np.array(S), np.array(K), np.array(Q)


if __name__ == "__main__":
    import time
    from scipy.stats import qmc
    U = qmc.LatinHypercube(d=5, seed=1).random(20)
    t = time.time(); S, K, Q = solve_many(U); print("20 solves", round(time.time() - t, 2), "s")
    from darcy import interior_flux_mean
    qi = np.array([interior_flux_mean(s.reshape(1, NX, NX), k[None])[0] for s, k in zip(S, K)])
    print("flux range", Q.min(), Q.max(), " boundary vs interior-mean max rel diff", np.max(np.abs(qi - Q) / Q))
    print("k range", K.min(), K.max())
