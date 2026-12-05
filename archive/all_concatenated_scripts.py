#!/usr/bin/env python
"""
Bayesian parameter inference with the POD-GPR Darcy surrogate
==============================================================

Question
--------
Given noisy pressure readings at a few sensors, which permeability-pattern
parameters (amplitude, angle) produced them -- and does using the surrogate
instead of the full solver distort the answer?

Why this fits the rest of the study
-----------------------------------
Earlier experiments measured surrogate accuracy as a *field error*.  Here the
same surrogate is judged by a downstream task: does its error bias or
over-sharpen a Bayesian posterior?  The POD ranks 8 / 32 / 64 are compared, so
the rank findings are tested in an inference setting too.

What is computed
----------------
* Unknowns: u = (logk_amp, pattern_angle) with a uniform prior on the study box.
  logk_mean is not inferred: pressure does not depend on it (see README).
* Data:  y = p_full(sensors; u_true) + N(0, sigma^2 I)   (generated with the FULL solver)
* Posteriors (all by MCMC, uniform prior):
    - "full solver"          reference (exact model, no surrogate)
    - "surrogate, naive"     likelihood ignores surrogate error
    - "surrogate, discrepancy"  Kennedy-O'Hagan style: surrogate error is modelled
                             as Gaussian with mean/covariance estimated from the
                             validation set at the sensors
* Checks:
    - case studies (3 truths x 3 noise levels): surrogate vs full-solver posterior
    - calibration over many truths drawn from the prior (simulation-based
      calibration style): coverage of credible intervals and PIT histograms
    - MCMC diagnostics (split R-hat, ESS, acceptance) and a multimodality flag

Outputs (in --out, default bayesian_inversion_results/)
-------------------------------------------------------
    figures/*.png, bayesian_inversion_results.xlsx, tables/*.csv, summary.md

Usage (from the folder that contains darcy.py and experiment_a.py)
------------------------------------------------------------------
    PYTHONPATH=src python src/bayesian_inversion.py --quick     # ~2-4 min check
    PYTHONPATH=src python src/bayesian_inversion.py             # full run

Honest limits (also written to summary.md)
------------------------------------------
* Synthetic data from the same solver family: this tests the surrogate, not a
  real-world measurement model.  Noise is i.i.d. Gaussian and known.
* The discrepancy model is stationary (one covariance for the whole parameter
  box) although surrogate error varies in space.
* Reference chains are short; check R-hat/ESS in the Diagnostics sheet.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.interpolate import RectBivariateSpline  # noqa: E402
from scipy.linalg import solve_triangular  # noqa: E402
from scipy.ndimage import maximum_filter  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from scipy.stats import gaussian_kde, wasserstein_distance  # noqa: E402
from sklearn.covariance import LedoitWolf  # noqa: E402

import experiment_a as ea  # noqa: E402
from darcy import solve_darcy  # noqa: E402
from pod_rank_sensitivity import fit_rank_limited_pod  # noqa: E402

PHYS_LOW = ea.LOW[1:].copy()  # amp, angle
PHYS_SPAN = (ea.HIGH - ea.LOW)[1:].copy()
PARAM_LABELS = ["logk_amp", "pattern_angle (deg)"]

# validated categorical slots (dataviz reference palette) + ink
COL = {"ref": "#0b0b0b", "naive": "#eb6834", "disc": "#2a78d6", "grid": "#e4e3df", "muted": "#52514e"}
RANK_LS = ["-", "--", ":"]
KIND_LABEL = {"naive": "surrogate, naive", "disc": "surrogate, with discrepancy", "ref": "full solver (reference)"}

CASES = {
    "A_well_identified": (1.00, 60.0),
    "B_low_amplitude": (0.35, 120.0),
    "C_near_boundary": (1.30, 170.0),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_phys(u: np.ndarray) -> np.ndarray:
    return PHYS_LOW + np.asarray(u) * PHYS_SPAN


def to_unit(p: np.ndarray) -> np.ndarray:
    return (np.asarray(p) - PHYS_LOW) / PHYS_SPAN


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def make_config(args: argparse.Namespace) -> dict[str, Any]:
    if args.quick:
        cfg = dict(
            nx=24, n_train=64, n_val=48, ranks=(4, 8, 12), grid=(41, 61), n_side=4,
            sigmas_case=(1e-2, 1e-3, 1e-4), sigmas_cal=(1e-2, 1e-3, 1e-4), n_cal=16,
            chains=4, warm1=150, warm2=150, n_sample=600,
            ref_chains=4, ref_warm=120, ref_sample=300, ref_sigmas=(1e-2, 1e-3), ref_cases=("A_well_identified",),
        )
    else:
        cfg = dict(
            nx=ea.NX, n_train=ea.FINAL_N, n_val=ea.N_VALIDATION, ranks=(8, 32, 64), grid=(131, 181), n_side=6,
            sigmas_case=(1e-2, 1e-3, 1e-4), sigmas_cal=(1e-2, 3e-3, 1e-3, 3e-4, 1e-4), n_cal=100,
            chains=4, warm1=400, warm2=400, n_sample=2000,
            ref_chains=4, ref_warm=250, ref_sample=800, ref_sigmas=(1e-2, 1e-3, 1e-4), ref_cases=tuple(CASES),
        )
    if args.ranks:
        cfg["ranks"] = tuple(int(r) for r in args.ranks.split(","))
    if args.cal_cases:
        cfg["n_cal"] = int(args.cal_cases)
    cfg["quick"] = bool(args.quick)
    cfg["seed"] = int(args.seed)
    cfg["workers"] = int(args.workers)
    cfg["skip_reference"] = bool(args.skip_reference)
    return cfg


# --------------------------------------------------------------------------- #
# Full solver at sensors (also used inside worker processes)
# --------------------------------------------------------------------------- #
def sensor_indices(nx: int, n_side: int) -> tuple[np.ndarray, np.ndarray]:
    pos = np.round(np.linspace(0.12, 0.88, n_side) * (nx - 1)).astype(int)
    jj, ii = np.meshgrid(pos, pos, indexing="ij")
    idx = (jj * nx + ii).ravel()
    xy = np.column_stack([((ii.ravel() + 0.5) / nx), ((jj.ravel() + 0.5) / nx)])
    return idx, xy


def full_sensor_values(u2: np.ndarray, nx: int, idx: np.ndarray) -> np.ndarray:
    p_amp, p_ang = to_phys(u2)
    p = solve_darcy(nx=nx, ny=nx, params=(0.0, float(p_amp), float(p_ang)),
                    p_left=ea.P_LEFT, p_right=ea.P_RIGHT)[0]
    return np.asarray(p).ravel()[idx]


# --------------------------------------------------------------------------- #
# MCMC (vectorised over cases x chains) and diagnostics
# --------------------------------------------------------------------------- #
def run_mcmc(loglike, x0: np.ndarray, cov0: np.ndarray, warm1: int, warm2: int, n_sample: int,
             rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Random-walk Metropolis, uniform prior on the unit square.

    x0: (n_cases, chains, 2); cov0: (n_cases, 2, 2) starting proposal covariance.
    loglike(X) -> (n_cases, chains).  Warm-up adapts the proposal scale (target
    acceptance 0.3) and re-estimates the proposal covariance from the previous
    block; the sampling block uses a frozen proposal, so the retained draws are a
    valid Metropolis chain.
    """
    nc, C, d = x0.shape
    x = np.clip(x0, 1e-6, 1 - 1e-6).copy()

    def lp(X):
        inside = np.all((X >= 0.0) & (X <= 1.0), axis=-1)
        ll = loglike(np.clip(X, 0.0, 1.0))
        return np.where(inside, ll, -np.inf)

    ll = lp(x)
    scale = np.full(nc, 2.38 / np.sqrt(d))
    cov = cov0.copy()

    def block(n: int, adapt: bool, Lc: np.ndarray):
        nonlocal x, ll, scale
        out = np.empty((n, nc, C, d))
        acc_tot = np.zeros(nc)
        acc_win = np.zeros(nc)
        for t in range(n):
            z = rng.standard_normal((nc, C, d))
            prop = x + scale[:, None, None] * np.einsum("nij,ncj->nci", Lc, z)
            llp = lp(prop)
            with np.errstate(invalid="ignore"):
                acc = np.log(rng.random((nc, C))) < (llp - ll)
            x = np.where(acc[..., None], prop, x)
            ll = np.where(acc, llp, ll)
            a = acc.mean(axis=1)
            acc_tot += a
            acc_win += a
            if adapt and (t + 1) % 50 == 0:
                scale = scale * np.exp(acc_win / 50.0 - 0.3)
                acc_win[:] = 0
            out[t] = x
        return out, acc_tot / n

    def chol(c):
        return np.linalg.cholesky(c + 1e-16 * np.eye(d)[None])

    for nb in (warm1, warm2, warm2):
        samp, _ = block(nb, True, chol(cov))
        tail = samp[nb // 2:].transpose(1, 0, 2, 3).reshape(nc, -1, d)
        for i in range(nc):
            c = np.cov(tail[i].T)
            if np.all(np.isfinite(c)) and np.linalg.eigvalsh(c).min() > 1e-14:
                cov[i] = c
        scale = np.full(nc, 2.38 / np.sqrt(d)) * np.clip(scale / (2.38 / np.sqrt(d)), 0.3, 3.0)
    samples, acc = block(n_sample, False, chol(cov))
    return {"samples": samples.transpose(1, 2, 0, 3), "acc": acc}  # (nc, C, n, d)


def rhat_ess(chains: np.ndarray) -> tuple[float, float]:
    """Split R-hat and ESS (Geyer initial positive sequence) for chains of shape (C, n)."""
    C, n = chains.shape
    half = n // 2
    sp = np.concatenate([chains[:, :half], chains[:, half:2 * half]], axis=0)
    m, nn = sp.shape
    W = sp.var(axis=1, ddof=1).mean()
    if not np.isfinite(W) or W <= 0:
        return float("nan"), float("nan")
    B = nn * sp.mean(axis=1).var(ddof=1)
    var_hat = (nn - 1) / nn * W + B / nn
    rhat = float(np.sqrt(var_hat / W))
    x = sp - sp.mean(axis=1, keepdims=True)
    f = np.fft.rfft(x, n=2 * nn, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :nn] / nn
    rho = 1.0 - (W - acov.mean(axis=0)) / var_hat
    rho[0] = 1.0
    s, t = 0.0, 1
    while t + 1 < nn:
        pair = rho[t] + rho[t + 1]
        if pair < 0:
            break
        s += pair
        t += 2
    tau = 1.0 + 2.0 * (s + 0.0) - 0.0
    tau = max(tau, 1.0 / np.log10(m * nn)) if np.isfinite(tau) else 1.0
    return rhat, float(m * nn / tau)


# --------------------------------------------------------------------------- #
# Surrogate on sensors, tabulated + cubic spline
# --------------------------------------------------------------------------- #
class SensorSurrogate:
    def __init__(self, u1: np.ndarray, u2: np.ndarray, T: np.ndarray):
        self.u1, self.u2, self.T = u1, u2, T
        self.g1, self.g2, self.ns = len(u1), len(u2), T.shape[1]
        self.splines = [RectBivariateSpline(u1, u2, T[:, s].reshape(self.g1, self.g2), kx=3, ky=3, s=0)
                        for s in range(self.ns)]

    def eval(self, U: np.ndarray) -> np.ndarray:
        out = np.empty((len(U), self.ns))
        for s, spl in enumerate(self.splines):
            out[:, s] = spl.ev(U[:, 0], U[:, 1])
        return out

    def jac(self, u: np.ndarray) -> np.ndarray:
        J = np.empty((self.ns, 2))
        for s, spl in enumerate(self.splines):
            J[s, 0] = spl.ev(u[0], u[1], dx=1)
            J[s, 1] = spl.ev(u[0], u[1], dy=1)
        return J

    def grid_loglik(self, y: np.ndarray, lik: "Likelihood") -> np.ndarray:
        R = (y - lik.m - self.T) @ lik.W.T
        return (-0.5 * np.sum(R * R, axis=1)).reshape(self.g1, self.g2)


class Likelihood:
    """Gaussian likelihood y ~ N(s(u) + m, sigma^2 I + Sigma_extra)."""

    def __init__(self, sigma: float, ns: int, m: np.ndarray | None = None, Sigma_extra: np.ndarray | None = None):
        Sigma = sigma**2 * np.eye(ns)
        if Sigma_extra is not None:
            Sigma = Sigma + Sigma_extra
        L = np.linalg.cholesky(Sigma)
        self.W = solve_triangular(L, np.eye(ns), lower=True)
        self.m = np.zeros(ns) if m is None else m
        self.sigma = sigma


def find_modes(sur: SensorSurrogate, lik: Likelihood, y: np.ndarray, max_starts: int = 4) -> dict[str, Any]:
    ll = sur.grid_loglik(y, lik)
    mf = maximum_filter(ll, size=3, mode="nearest")
    peaks = np.argwhere(ll == mf)
    order = np.argsort(-ll[tuple(peaks.T)])[:max_starts]

    def fun(u):
        return lik.W @ (y - lik.m - sur.eval(u[None])[0])

    def jac(u):
        return -lik.W @ sur.jac(u)

    sols = []
    for i, j in peaks[order]:
        u0 = np.array([sur.u1[i], sur.u2[j]])
        u0 = np.clip(u0, 1e-6, 1 - 1e-6)
        try:
            r = least_squares(fun, u0, jac=jac, bounds=(0.0, 1.0), x_scale="jac", method="trf",
                              xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=80)
            sols.append((r.x, -r.cost, r.jac))
        except Exception:  # pragma: no cover - defensive
            continue
    if not sols:
        i, j = np.unravel_index(np.argmax(ll), ll.shape)
        u = np.array([sur.u1[i], sur.u2[j]])
        sols = [(u, ll[i, j], jac(u))]
    sols.sort(key=lambda s: -s[1])
    distinct = []
    for u, lp_, J in sols:
        if all(np.linalg.norm(u - v[0]) > 1e-3 for v in distinct):
            distinct.append((u, lp_, J))
    best = distinct[0]
    significant = [s for s in distinct if s[1] >= best[1] - 4.6]
    prec = best[2].T @ best[2] + 4.0 * np.eye(2)  # weak regularisation (proposal only)
    cov = np.linalg.inv(prec)
    return {"u_map": best[0], "cov": cov, "modes": [s[0] for s in significant], "n_modes": len(significant)}


def make_loglike(sur: SensorSurrogate, lik: Likelihood, Y: np.ndarray):
    nc, ns = Y.shape

    def f(X):
        C = X.shape[1]
        S = sur.eval(X.reshape(-1, 2)).reshape(nc, C, ns)
        R = (Y[:, None, :] - lik.m - S) @ lik.W.T
        return -0.5 * np.sum(R * R, axis=-1)

    return f


def run_arm(sur: SensorSurrogate, lik: Likelihood, Y: np.ndarray, cfg: dict[str, Any],
            rng: np.random.Generator) -> dict[str, Any]:
    """Posterior sampling for every data vector in Y with one surrogate/likelihood."""
    nc = Y.shape[0]
    C = cfg["chains"]
    x0 = np.empty((nc, C, 2))
    cov0 = np.empty((nc, 2, 2))
    n_modes = np.empty(nc, dtype=int)
    umap = np.empty((nc, 2))
    for i in range(nc):
        md = find_modes(sur, lik, Y[i])
        Lc = np.linalg.cholesky(md["cov"])
        for c in range(C):
            base = md["modes"][c % len(md["modes"])]
            x0[i, c] = base + Lc @ rng.standard_normal(2)
        cov0[i] = md["cov"]
        n_modes[i] = md["n_modes"]
        umap[i] = md["u_map"]
    res = run_mcmc(make_loglike(sur, lik, Y), x0, cov0, cfg["warm1"], cfg["warm2"], cfg["n_sample"], rng)
    S = res["samples"]
    rh = np.full((nc, 2), np.nan)
    es = np.full((nc, 2), np.nan)
    for i in range(nc):
        for j in range(2):
            rh[i, j], es[i, j] = rhat_ess(S[i, :, :, j])
    return {"samples": S, "acc": res["acc"], "rhat": rh, "ess": es, "n_modes": n_modes, "u_map": umap}


# --------------------------------------------------------------------------- #
# Full-solver reference posterior (worker; runs in a separate process)
# --------------------------------------------------------------------------- #
def ref_worker(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    nx, idx, y, sigma = job["nx"], job["idx"], job["y"], job["sigma"]
    nsolve = [0]

    def s_full(u):
        nsolve[0] += 1
        return full_sensor_values(np.clip(u, 0.0, 1.0), nx, idx)

    def fun(u):
        return (y - s_full(u)) / sigma

    def jac(u):
        h = 2e-5
        J = np.empty((len(y), 2))
        for k in range(2):
            e = np.zeros(2)
            e[k] = h
            up = np.clip(u + e, 0, 1)
            um = np.clip(u - e, 0, 1)
            J[:, k] = -(s_full(up) - s_full(um)) / (up[k] - um[k]) / sigma
        return J

    sols = []
    for u0 in job["inits"]:
        u0 = np.clip(np.asarray(u0, dtype=float), 1e-6, 1 - 1e-6)
        r = least_squares(fun, u0, jac=jac, bounds=(0.0, 1.0), x_scale="jac", method="trf",
                          xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=40)
        sols.append((r.x, -r.cost, r.jac))
    sols.sort(key=lambda s: -s[1])
    distinct = []
    for u, lp_, J in sols:
        if all(np.linalg.norm(u - v[0]) > 1e-3 for v in distinct):
            distinct.append((u, lp_, J))
    best = distinct[0]
    significant = [s for s in distinct if s[1] >= best[1] - 4.6]
    cov = np.linalg.inv(best[2].T @ best[2] + 4.0 * np.eye(2))
    Lc = np.linalg.cholesky(cov)
    rng = np.random.default_rng(job["seed"])
    C = job["chains"]
    x0 = np.empty((1, C, 2))
    for c in range(C):
        x0[0, c] = significant[c % len(significant)][0] + Lc @ rng.standard_normal(2)

    def loglike(X):
        out = np.empty(X.shape[:2])
        for c in range(X.shape[1]):
            r = (y - s_full(X[0, c])) / sigma
            out[0, c] = -0.5 * float(r @ r)
        return out

    res = run_mcmc(loglike, x0, cov[None], job["warm"], job["warm"], job["n_sample"], rng)
    S = res["samples"]
    rh = [rhat_ess(S[0, :, :, j])[0] for j in range(2)]
    es = [rhat_ess(S[0, :, :, j])[1] for j in range(2)]
    return {"key": job["key"], "samples": S[0], "acc": float(res["acc"][0]), "rhat": rh, "ess": es,
            "n_modes": len(significant), "u_map": best[0], "n_solves": nsolve[0],
            "seconds": time.perf_counter() - t0}


# --------------------------------------------------------------------------- #
# Posterior summaries and comparisons
# --------------------------------------------------------------------------- #
def gauss_kl(m0, S0, m1, S1) -> float:
    """KL( N(m0,S0) || N(m1,S1) )."""
    S1i = np.linalg.inv(S1)
    d = len(m0)
    dm = m1 - m0
    return float(0.5 * (np.trace(S1i @ S0) + dm @ S1i @ dm - d + np.log(np.linalg.det(S1) / np.linalg.det(S0))))


def joint_p(S: np.ndarray, truth_u: np.ndarray) -> float:
    mu = S.mean(0)
    Ci = np.linalg.inv(np.cov(S.T) + 1e-30 * np.eye(2))
    d2s = np.einsum("ni,ij,nj->n", S - mu, Ci, S - mu)
    dt = (truth_u - mu) @ Ci @ (truth_u - mu)
    return float(np.mean(d2s < dt))


def post_summary(S_chains: np.ndarray, truth_u: np.ndarray) -> dict[str, float]:
    """S_chains: (C, n, 2) in unit space.  Returns physical-unit summary."""
    S = S_chains.reshape(-1, 2)
    P = to_phys(S)
    tp = to_phys(truth_u)
    out: dict[str, float] = {}
    for j, nm in enumerate(["amp", "angle"]):
        q = np.quantile(P[:, j], [0.05, 0.25, 0.5, 0.75, 0.95])
        out[f"{nm}_truth"] = float(tp[j])
        out[f"{nm}_mean"] = float(P[:, j].mean())
        out[f"{nm}_sd"] = float(P[:, j].std(ddof=1))
        out[f"{nm}_q05"], out[f"{nm}_q25"], out[f"{nm}_q50"], out[f"{nm}_q75"], out[f"{nm}_q95"] = map(float, q)
        out[f"{nm}_pit"] = float(np.mean(P[:, j] < tp[j]))
        out[f"{nm}_in50"] = float(out[f"{nm}_q25"] <= tp[j] <= out[f"{nm}_q75"])
        out[f"{nm}_in90"] = float(out[f"{nm}_q05"] <= tp[j] <= out[f"{nm}_q95"])
        out[f"{nm}_z"] = float((out[f"{nm}_mean"] - tp[j]) / max(out[f"{nm}_sd"], 1e-300))
    pj = joint_p(S, truth_u)
    out["joint_p"] = pj
    out["joint_in90"] = float(pj <= 0.9)
    out["joint_in50"] = float(pj <= 0.5)
    return out


def compare_to_ref(S_arm: np.ndarray, S_ref: np.ndarray) -> dict[str, float]:
    A, R = S_arm.reshape(-1, 2), S_ref.reshape(-1, 2)
    mA, mR = A.mean(0), R.mean(0)
    cA, cR = np.cov(A.T), np.cov(R.T)
    sdA, sdR = A.std(0, ddof=1), R.std(0, ddof=1)
    cRi = np.linalg.inv(cR + 1e-30 * np.eye(2))
    out = {
        "shift_mahal_ref": float(np.sqrt((mA - mR) @ cRi @ (mA - mR))),
        "shift_amp_in_ref_sd": float((mA[0] - mR[0]) / sdR[0]),
        "shift_angle_in_ref_sd": float((mA[1] - mR[1]) / sdR[1]),
        "sd_ratio_amp": float(sdA[0] / sdR[0]),
        "sd_ratio_angle": float(sdA[1] / sdR[1]),
        "kl_ref_to_arm": gauss_kl(mR, cR, mA, cA),
        "kl_arm_to_ref": gauss_kl(mA, cA, mR, cR),
    }
    for j, nm in enumerate(["amp", "angle"]):
        out[f"w1_{nm}_in_ref_sd"] = float(wasserstein_distance(A[::4, j], R[::4, j]) / sdR[j])
    return out


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def prepare_data(cfg: dict[str, Any], cache: Path) -> dict[str, Any]:
    nx = cfg["nx"]
    ea.NX = nx
    ea.NY = nx
    key = f"nx{nx}_N{cfg['n_train']}_V{cfg['n_val']}"
    f = cache / f"data_{key}.npz"
    if f.exists():
        z = np.load(f)
        log(f"Loaded cached solver data ({key}).")
        return {k: z[k] for k in z.files}
    log(f"Running {cfg['n_train'] + cfg['n_val']} full solves for training/validation ({nx}x{nx})...")
    U_tr = ea.make_lhs(cfg["n_train"], ea.FINAL_TRAIN_SEED)
    U_va = ea.make_lhs(cfg["n_val"], ea.VALIDATION_SEED)
    S_tr, _, _ = ea.solve_many(U_tr)
    S_va, _, _ = ea.solve_many(U_va)
    np.savez(f, U_tr=U_tr, U_va=U_va, S_tr=S_tr, S_va=S_va)
    return {"U_tr": U_tr, "U_va": U_va, "S_tr": S_tr, "S_va": S_va}


def build_surrogate(rank: int, data: dict[str, Any], idx: np.ndarray, cfg: dict[str, Any],
                    cache: Path) -> dict[str, Any]:
    g1, g2 = cfg["grid"]
    f = cache / f"table_nx{cfg['nx']}_N{cfg['n_train']}_V{cfg['n_val']}_r{rank}_g{g1}x{g2}_s{len(idx)}.npz"
    if f.exists():
        z = np.load(f)
        log(f"Loaded cached surrogate table (rank {rank}).")
        info = {k: z[k] for k in z.files}
    else:
        t0 = time.perf_counter()
        cols = list(ea.PRESSURE_INPUT_COLUMNS)
        X_tr = data["U_tr"][:, cols]
        X_va = data["U_va"][:, cols]
        pod = fit_rank_limited_pod(data["S_tr"], rank)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predict, _, _ = ea.fit_candidate("GPR", {"kernel_name": "RBF"}, X_tr, pod["coefficients"], ea.MASTER_SEED)
        fit_s = time.perf_counter() - t0
        u1, u2 = np.linspace(0, 1, g1), np.linspace(0, 1, g2)
        G = np.column_stack([a.ravel() for a in np.meshgrid(u1, u2, indexing="ij")])
        coef = predict(G)
        T = pod["mean_field"][idx] + coef @ pod["phi"][idx].T
        coef_v = predict(X_va)
        P_va = pod["mean_field"] + coef_v @ pod["phi"].T
        val_sens = P_va[:, idx]
        rel = float(np.linalg.norm(P_va - data["S_va"]) / np.linalg.norm(data["S_va"]))
        info = {"T": T, "val_sens_pred": val_sens, "val_rel_l2": np.array(rel),
                "fit_seconds": np.array(fit_s), "captured_energy": np.array(pod["captured_energy"])}
        np.savez(f, **info)
        log(f"Rank {rank}: GP bank fitted in {fit_s:.0f}s, validation field rel. L2 = {rel:.2e}")
    u1, u2 = np.linspace(0, 1, g1), np.linspace(0, 1, g2)
    sur = SensorSurrogate(u1, u2, info["T"])
    resid = data["S_va"][:, idx] - info["val_sens_pred"]
    lw = LedoitWolf().fit(resid)
    return {
        "rank": rank, "sur": sur, "resid": resid, "m_delta": resid.mean(axis=0), "Sigma_delta": lw.covariance_,
        "val_rel_l2": float(info["val_rel_l2"]), "fit_seconds": float(info["fit_seconds"]),
        "captured_energy": float(info["captured_energy"]),
        "rms_sensor_resid": float(np.sqrt(np.mean(resid**2))),
        "rms_sensor_resid_centered": float(np.sqrt(np.mean((resid - resid.mean(0))**2))),
    }


# --------------------------------------------------------------------------- #
# Self-tests
# --------------------------------------------------------------------------- #
def self_tests(cfg: dict[str, Any], surs: list[dict[str, Any]], data: dict[str, Any], idx: np.ndarray) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(0)

    # 1. sampler on a correlated Gaussian
    m = np.array([0.4, 0.6])
    sd = np.array([0.05, 0.03])
    rho = 0.6
    cov = np.array([[sd[0]**2, rho * sd[0] * sd[1]], [rho * sd[0] * sd[1], sd[1]**2]])
    Ci = np.linalg.inv(cov)

    def ll(X):
        d = X - m
        return -0.5 * np.einsum("nci,ij,ncj->nc", d, Ci, d)

    x0 = m + rng.standard_normal((1, 4, 2)) * sd * 2
    res = run_mcmc(ll, x0, np.array([cov * 4]), 300, 300, 4000, rng)
    S = res["samples"][0].reshape(-1, 2)
    em = np.abs(S.mean(0) - m) / sd
    ec = np.abs(np.cov(S.T) / cov - 1).max()
    rows.append(("MCMC recovers a known 2D Gaussian", f"max mean error {em.max():.3f} sd, max cov error {ec:.1%}",
                 bool(em.max() < 0.15 and ec < 0.2)))

    # 2. spline table vs the full solver at the sensors (interpolation + GP error); uses validation points
    s0 = surs[len(surs) // 2]
    Uv = data["U_va"][:10][:, list(ea.PRESSURE_INPUT_COLUMNS)]
    spline_vals = s0["sur"].eval(Uv)
    gp_err = np.abs(spline_vals - data["S_va"][:10][:, idx]).max()
    rows.append((f"Spline table vs full solver at sensors (rank {s0['rank']}, 10 validation points)",
                 f"max abs error {gp_err:.2e}", bool(gp_err < 0.05)))

    # 3. worker solver path equals batch solver path
    u = Uv[0]
    a = full_sensor_values(u, cfg["nx"], idx)
    b = data["S_va"][0][idx]
    rows.append(("Single-point solver path equals batch solver path", f"max abs diff {np.abs(a - b).max():.1e}",
                 bool(np.abs(a - b).max() < 1e-10)))

    # 4. spline Jacobian vs finite differences
    u = np.array([0.4, 0.55])
    J = s0["sur"].jac(u)
    h = 1e-6
    Jfd = np.column_stack([(s0["sur"].eval((u + e)[None]) - s0["sur"].eval((u - e)[None]))[0] / (2 * h)
                           for e in (np.array([h, 0]), np.array([0, h]))])
    err = np.abs(J - Jfd).max() / max(np.abs(Jfd).max(), 1e-12)
    rows.append(("Spline Jacobian equals finite differences", f"relative error {err:.1e}", bool(err < 1e-4)))

    df = pd.DataFrame(rows, columns=["test", "result", "passed"])
    for _, r in df.iterrows():
        log(f"  self-test [{'ok' if r['passed'] else 'FAIL'}] {r['test']}: {r['result']}")
    if not df["passed"].all():
        raise SystemExit("A self-test failed; stopping before any results are produced.")
    return df


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #
def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
        "axes.edgecolor": COL["muted"], "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
        "xtick.color": COL["muted"], "ytick.color": COL["muted"], "axes.grid": True, "grid.color": COL["grid"],
        "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
    })


def hpd_contours(ax, S_u: np.ndarray, xlim, ylim, color, ls="-") -> None:
    P = to_phys(S_u.reshape(-1, 2))
    P = P[:: max(1, len(P) // 2500)]
    try:
        kde = gaussian_kde(P.T)
        gx, gy = np.linspace(*xlim, 130), np.linspace(*ylim, 130)
        GX, GY = np.meshgrid(gx, gy)
        Z = kde(np.vstack([GX.ravel(), GY.ravel()])).reshape(GX.shape)
        zs = np.sort(Z.ravel())[::-1]
        cs = np.cumsum(zs) / zs.sum()
        lv = sorted({float(zs[min(np.searchsorted(cs, m), len(zs) - 1)]) for m in (0.5, 0.9)})
        if len(lv) == 2:
            ax.contour(GX, GY, Z, levels=lv, colors=[color], linestyles=ls, linewidths=[1.0, 1.8])
    except Exception:
        ax.plot(P[:, 0], P[:, 1], ".", ms=1.5, color=color, alpha=0.4)


def panel_limits(sample_sets, truth_p):
    allp = np.vstack([to_phys(s.reshape(-1, 2)) for s in sample_sets])
    lo = np.quantile(allp, 0.003, axis=0)
    hi = np.quantile(allp, 0.997, axis=0)
    lo = np.minimum(lo, truth_p)
    hi = np.maximum(hi, truth_p)
    pad = 0.25 * np.maximum(hi - lo, 1e-9)
    lo = np.maximum(lo - pad, PHYS_LOW)
    hi = np.minimum(hi + pad, PHYS_LOW + PHYS_SPAN)
    return (lo[0], hi[0]), (lo[1], hi[1])


# --------------------------------------------------------------------------- #
# Main workflow
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small, fast configuration to test the workflow")
    ap.add_argument("--out", default="bayesian_inversion_results")
    ap.add_argument("--ranks", default="", help="comma list of POD ranks, e.g. 8,32,64")
    ap.add_argument("--cal-cases", default="", help="number of prior-drawn truths for calibration")
    ap.add_argument("--workers", type=int, default=min(2, max(1, (mp.cpu_count() or 1))),
                    help="processes for the full-solver reference chains")
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--skip-reference", action="store_true", help="skip the (slow) full-solver reference posteriors")
    ap.add_argument("--fresh", action="store_true", help="ignore cached solver data / tables / reference chains")
    args = ap.parse_args()
    cfg = make_config(args)

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    if args.fresh:
        for f in cache.glob("*.npz"):
            f.unlink()
    style()
    T_start = time.perf_counter()
    rng = np.random.default_rng(cfg["seed"])
    log(f"Configuration: {cfg}")

    # ---- data, sensors, surrogates -------------------------------------------------
    data = prepare_data(cfg, cache)
    idx, sensor_xy = sensor_indices(cfg["nx"], cfg["n_side"])
    ns = len(idx)
    surs = [build_surrogate(r, data, idx, cfg, cache) for r in cfg["ranks"]]
    mid = len(surs) // 2
    log("Running self-tests...")
    st = self_tests(cfg, surs, data, idx)

    surr_rows = [{
        "pod_rank": s["rank"], "captured_energy": s["captured_energy"], "gp_fit_seconds": s["fit_seconds"],
        "validation_field_rel_L2": s["val_rel_l2"], "sensor_residual_RMS": s["rms_sensor_resid"],
        "sensor_residual_RMS_bias_removed": s["rms_sensor_resid_centered"],
        "sensor_bias_RMS": float(np.sqrt(np.mean(s["m_delta"]**2))),
    } for s in surs]
    df_surr = pd.DataFrame(surr_rows)
    log("Surrogate quality at the sensors:\n" + df_surr.to_string(index=False))

    arms = []  # (rank index, kind)
    for si, s in enumerate(surs):
        arms.append((si, "naive"))
        arms.append((si, "disc"))

    def lik_for(si: int, kind: str, sigma: float) -> Likelihood:
        s = surs[si]
        if kind == "naive":
            return Likelihood(sigma, ns)
        return Likelihood(sigma, ns, m=s["m_delta"], Sigma_extra=s["Sigma_delta"])

    # ---- Experiment 1: case studies ----------------------------------------------
    log("Experiment 1: case studies (3 truths x noise levels)")
    case_names = list(CASES)
    U_case = np.array([to_unit(np.array(CASES[c])) for c in case_names])
    Yfull_case = np.array([full_sensor_values(u, cfg["nx"], idx) for u in U_case])
    eps_case = rng.standard_normal(Yfull_case.shape)
    case_samples: dict[tuple, np.ndarray] = {}
    case_rows, diag_rows = [], []
    case_modes: dict[tuple, list] = {}
    for sigma in cfg["sigmas_case"]:
        Y = Yfull_case + sigma * eps_case
        for si, kind in arms:
            t0 = time.perf_counter()
            res = run_arm(surs[si]["sur"], lik_for(si, kind, sigma), Y, cfg, rng)
            for ci, cn in enumerate(case_names):
                case_samples[(cn, sigma, si, kind)] = res["samples"][ci]
                row = post_summary(res["samples"][ci], U_case[ci])
                row.update({"case": cn, "sigma": sigma, "pod_rank": surs[si]["rank"], "likelihood": kind,
                            "n_modes": int(res["n_modes"][ci]), "rhat_max": float(np.nanmax(res["rhat"][ci])),
                            "ess_min": float(np.nanmin(res["ess"][ci])), "acceptance": float(res["acc"][ci]),
                            "u_map_amp": float(to_phys(res["u_map"][ci])[0]),
                            "u_map_angle": float(to_phys(res["u_map"][ci])[1])})
                case_rows.append(row)
                if si == mid and kind == "naive":
                    case_modes[(cn, sigma)] = [res["u_map"][ci]]
            log(f"  sigma={sigma:g} rank={surs[si]['rank']} {kind}: {time.perf_counter() - t0:.1f}s")
    df_case = pd.DataFrame(case_rows)

    # ---- Experiment 1b: full-solver reference -----------------------------------------
    ref: dict[tuple, dict[str, Any]] = {}
    if not cfg["skip_reference"]:
        jobs = []
        for cn in cfg["ref_cases"]:
            ci = case_names.index(cn)
            for sigma in cfg["ref_sigmas"]:
                key = f"{cn}_s{sigma:g}"
                f = cache / f"ref_nx{cfg['nx']}_{key}_{cfg['ref_warm']}_{cfg['ref_sample']}_{cfg['seed']}.npz"
                if f.exists():
                    z = np.load(f, allow_pickle=True)
                    ref[(cn, sigma)] = {k: z[k] for k in z.files}
                    continue
                inits = [case_modes[(cn, sigma)][0]]
                inits += [to_unit(np.array([row["amp_mean"], row["angle_mean"]])) for row in case_rows
                          if row["case"] == cn and row["sigma"] == sigma and row["pod_rank"] == surs[mid]["rank"]]
                jobs.append({"key": key, "cache": str(f), "case": cn, "sigma": sigma, "nx": cfg["nx"], "idx": idx,
                             "y": Yfull_case[ci] + sigma * eps_case[ci], "inits": inits, "chains": cfg["ref_chains"],
                             "warm": cfg["ref_warm"], "n_sample": cfg["ref_sample"], "seed": cfg["seed"] + 17 * (ci + 1)})
        if jobs:
            log(f"Running {len(jobs)} full-solver reference posteriors with {cfg['workers']} worker(s); "
                f"each uses ~{(3 * cfg['ref_warm'] + cfg['ref_sample']) * cfg['ref_chains']} solves (about 0.04 s each)...")
            t0 = time.perf_counter()
            if cfg["workers"] > 1 and len(jobs) > 1:
                with mp.get_context("spawn").Pool(cfg["workers"]) as pool:
                    results = []
                    for r in pool.imap_unordered(ref_worker, jobs):
                        results.append(r)
                        log(f"  reference done: {r['key']} ({r['seconds']:.0f}s, acc {r['acc']:.2f}, "
                            f"R-hat {max(r['rhat']):.3f}, ESS {min(r['ess']):.0f})")
            else:
                results = []
                for j in jobs:
                    r = ref_worker(j)
                    results.append(r)
                    log(f"  reference done: {r['key']} ({r['seconds']:.0f}s, acc {r['acc']:.2f}, "
                        f"R-hat {max(r['rhat']):.3f}, ESS {min(r['ess']):.0f})")
            by_key = {j["key"]: j for j in jobs}
            for r in results:
                j = by_key[r["key"]]
                np.savez(j["cache"], **{k: np.array(v) for k, v in r.items() if k != "key"})
                ref[(j["case"], j["sigma"])] = {k: np.array(v) for k, v in r.items() if k != "key"}
            log(f"Reference chains finished in {time.perf_counter() - t0:.0f}s")

    cmp_rows = []
    for (cn, sigma), r in ref.items():
        ci = case_names.index(cn)
        row = post_summary(r["samples"], U_case[ci])
        row.update({"case": cn, "sigma": sigma, "source": "full solver", "acceptance": float(r["acc"]),
                    "rhat_max": float(np.max(r["rhat"])), "ess_min": float(np.min(r["ess"])),
                    "n_modes": int(r["n_modes"]), "n_solves": int(r["n_solves"]), "seconds": float(r["seconds"])})
        diag_rows.append(row)
        for si, kind in arms:
            cmp = compare_to_ref(case_samples[(cn, sigma, si, kind)], r["samples"])
            cmp.update({"case": cn, "sigma": sigma, "pod_rank": surs[si]["rank"], "likelihood": kind})
            cmp_rows.append(cmp)
    df_cmp = pd.DataFrame(cmp_rows)
    df_ref = pd.DataFrame(diag_rows)

    # ---- Experiment 2: calibration over prior truths ------------------------------
    n_cal = cfg["n_cal"]
    log(f"Experiment 2: calibration with {n_cal} truths drawn from the prior")
    U_cal = rng.random((n_cal, 2))
    U3 = np.column_stack([np.full(n_cal, 0.5), U_cal])
    S_cal, _, _ = ea.solve_many(U3)
    Y_cal_clean = S_cal[:, idx]
    eps_cal = rng.standard_normal(Y_cal_clean.shape)
    cal_rows = []
    for sigma in cfg["sigmas_cal"]:
        Y = Y_cal_clean + sigma * eps_cal
        for si, kind in arms:
            t0 = time.perf_counter()
            res = run_arm(surs[si]["sur"], lik_for(si, kind, sigma), Y, cfg, rng)
            for i in range(n_cal):
                row = post_summary(res["samples"][i], U_cal[i])
                row.update({"case_id": i, "sigma": sigma, "pod_rank": surs[si]["rank"], "likelihood": kind,
                            "n_modes": int(res["n_modes"][i]), "rhat_max": float(np.nanmax(res["rhat"][i])),
                            "ess_min": float(np.nanmin(res["ess"][i])), "acceptance": float(res["acc"][i])})
                cal_rows.append(row)
            log(f"  sigma={sigma:g} rank={surs[si]['rank']} {kind}: {time.perf_counter() - t0:.1f}s")
    df_cal = pd.DataFrame(cal_rows)

    # ---- aggregate tables ----------------------------------------------------------
    grp = ["sigma", "pod_rank", "likelihood"]
    agg = df_cal.groupby(grp).agg(
        n=("case_id", "count"),
        joint_cov90=("joint_in90", "mean"), joint_cov50=("joint_in50", "mean"),
        amp_cov90=("amp_in90", "mean"), angle_cov90=("angle_in90", "mean"),
        amp_cov50=("amp_in50", "mean"), angle_cov50=("angle_in50", "mean"),
        amp_sd_mean=("amp_sd", "mean"), angle_sd_mean=("angle_sd", "mean"),
        amp_abs_err_median=("amp_z", lambda z: np.nan), angle_abs_err_median=("angle_z", lambda z: np.nan),
        rhat_gt_1p05=("rhat_max", lambda r: float(np.mean(r > 1.05))),
        ess_lt_200=("ess_min", lambda e: float(np.mean(e < 200))),
        multimodal_share=("n_modes", lambda m: float(np.mean(m > 1))),
        acceptance_mean=("acceptance", "mean"),
    ).reset_index()
    for nm in ("amp", "angle"):
        err = (df_cal[f"{nm}_mean"] - df_cal[f"{nm}_truth"]).abs()
        e = err.groupby([df_cal[c] for c in grp]).median().reset_index(name=f"{nm}_abs_err_median")
        agg = agg.drop(columns=[f"{nm}_abs_err_median"]).merge(e, on=grp)
    z_sd = df_cal.groupby(grp).agg(amp_z_sd=("amp_z", "std"), angle_z_sd=("angle_z", "std")).reset_index()
    agg = agg.merge(z_sd, on=grp)

    # ---- figures -------------------------------------------------------------------
    log("Writing figures...")
    fig_dir = out / "figures"

    # F1: set-up
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    u_demo = U_case[0]
    p_full = solve_darcy(nx=cfg["nx"], ny=cfg["nx"], params=(0.0, *to_phys(u_demo)), p_left=1.0, p_right=0.0)[0]
    im = ax[0].imshow(p_full, origin="lower", extent=(0, 1, 0, 1), cmap="Blues", vmin=0, vmax=1)
    ax[0].scatter(sensor_xy[:, 0], sensor_xy[:, 1], s=22, c="#0b0b0b", edgecolors="#fcfcfb", linewidths=0.8)
    ax[0].set_title(f"{ns} pressure sensors on the full-solver field (case A)")
    ax[0].set_xlabel("x")
    ax[0].set_ylabel("y")
    ax[0].grid(False)
    fig.colorbar(im, ax=ax[0], fraction=0.046, label="pressure")
    ranks_ = [s["rank"] for s in surs]
    ax[1].plot(ranks_, [s["rms_sensor_resid"] for s in surs], "o-", color=COL["disc"], label="surrogate RMS error at sensors")
    for sg in cfg["sigmas_cal"]:
        ax[1].axhline(sg, color=COL["muted"], lw=0.8, ls=":")
        ax[1].text(ranks_[-1], sg, f" noise {sg:g}", va="bottom", ha="right", fontsize=8, color=COL["muted"])
    ax[1].set_yscale("log")
    ax[1].set_xscale("log")
    ax[1].set_xticks(ranks_)
    ax[1].set_xticklabels([str(r) for r in ranks_])
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_xlabel("POD rank")
    ax[1].set_ylabel("pressure units")
    ax[1].set_title("Where surrogate error exceeds measurement noise\nthe naive posterior can no longer be trusted")
    ax[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_setup_sensors_and_noise.png", dpi=200)
    plt.close(fig)

    # F2: case posteriors (middle rank)
    def case_figure(rank_idx: int, sigmas, fname: str, title: str) -> None:
        nr, nc_ = len(case_names), len(sigmas)
        fig, axes = plt.subplots(nr, nc_, figsize=(3.6 * nc_ + 1, 3.0 * nr), squeeze=False)
        for ri, cn in enumerate(case_names):
            for ci_, sg in enumerate(sigmas):
                ax = axes[ri, ci_]
                sets = [case_samples[(cn, sg, rank_idx, "naive")], case_samples[(cn, sg, rank_idx, "disc")]]
                if (cn, sg) in ref:
                    sets.append(ref[(cn, sg)]["samples"])
                tp = np.array(CASES[cn])
                xl, yl = panel_limits(sets, tp)
                if (cn, sg) in ref:
                    hpd_contours(ax, ref[(cn, sg)]["samples"], xl, yl, COL["ref"], "-")
                hpd_contours(ax, sets[0], xl, yl, COL["naive"], "-")
                hpd_contours(ax, sets[1], xl, yl, COL["disc"], "--")
                ax.plot(*tp, marker="*", ms=12, color="#0b0b0b", mfc="#fcfcfb", mew=1.4, ls="none")
                ax.set_xlim(xl)
                ax.set_ylim(yl)
                if ri == 0:
                    ax.set_title(f"noise {sg:g}")
                if ci_ == 0:
                    ax.set_ylabel(f"{cn}\nangle (deg)")
                if ri == nr - 1:
                    ax.set_xlabel("logk_amp")
        handles = [Line2D([], [], color=COL["ref"], lw=1.8), Line2D([], [], color=COL["naive"], lw=1.8),
                   Line2D([], [], color=COL["disc"], lw=1.8, ls="--"),
                   Line2D([], [], marker="*", color="#0b0b0b", mfc="#fcfcfb", ls="none", ms=10)]
        labels = ["full solver" if ref else "(no reference run)", "surrogate, naive", "surrogate, discrepancy", "true value"]
        fig.legend(handles, labels, loc="lower center", ncol=4)
        fig.suptitle(title, fontweight="bold")
        fig.tight_layout(rect=(0, 0.05, 1, 0.96))
        fig.savefig(fig_dir / fname, dpi=200)
        plt.close(fig)

    case_figure(mid, cfg["sigmas_case"], "fig2_case_posteriors.png",
                f"Posterior of (amplitude, angle): 50% and 90% regions, POD rank {surs[mid]['rank']}")
    mid_sigma = cfg["sigmas_case"][len(cfg["sigmas_case"]) // 2]
    fig, axes = plt.subplots(len(case_names), len(surs), figsize=(3.6 * len(surs) + 1, 3.0 * len(case_names)), squeeze=False)
    for ri, cn in enumerate(case_names):
        for si, s in enumerate(surs):
            ax = axes[ri, si]
            sets = [case_samples[(cn, mid_sigma, si, "naive")], case_samples[(cn, mid_sigma, si, "disc")]]
            if (cn, mid_sigma) in ref:
                sets.append(ref[(cn, mid_sigma)]["samples"])
            tp = np.array(CASES[cn])
            xl, yl = panel_limits(sets, tp)
            if (cn, mid_sigma) in ref:
                hpd_contours(ax, ref[(cn, mid_sigma)]["samples"], xl, yl, COL["ref"], "-")
            hpd_contours(ax, sets[0], xl, yl, COL["naive"], "-")
            hpd_contours(ax, sets[1], xl, yl, COL["disc"], "--")
            ax.plot(*tp, marker="*", ms=12, color="#0b0b0b", mfc="#fcfcfb", mew=1.4, ls="none")
            ax.set_xlim(xl)
            ax.set_ylim(yl)
            if ri == 0:
                ax.set_title(f"POD rank {s['rank']}")
            if si == 0:
                ax.set_ylabel(f"{cn}\nangle (deg)")
            if ri == len(case_names) - 1:
                ax.set_xlabel("logk_amp")
    fig.suptitle(f"Effect of POD rank on the posterior (noise {mid_sigma:g}); black = full solver, orange = naive, blue dashed = discrepancy",
                 fontweight="bold", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fig_dir / "fig3_rank_effect_on_posterior.png", dpi=200)
    plt.close(fig)

    # F4: distance to reference
    if len(df_cmp):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        sig_list = sorted(df_cmp["sigma"].unique())
        for k, (metric, ttl) in enumerate([("shift_mahal_ref", "Posterior-mean shift vs full solver\n(in units of the reference posterior sd)"),
                                            ("sd_ratio_angle", "Posterior sd ratio vs full solver (angle)\n<1 means overconfident")]):
            ax = axes[k]
            for kind in ("naive", "disc"):
                for ri_, s in enumerate(surs):
                    sub = df_cmp[(df_cmp.likelihood == kind) & (df_cmp.pod_rank == s["rank"])]
                    mval = sub.groupby("sigma")[metric].mean().reindex(sig_list)
                    ax.plot(range(len(sig_list)), mval.values, marker="o", ls=RANK_LS[ri_ % 3], color=COL[kind], lw=1.6)
            ax.set_xticks(range(len(sig_list)))
            ax.set_xticklabels([f"{s:g}" for s in sig_list])
            ax.set_xlabel("noise sd")
            ax.set_yscale("log")
            ax.set_title(ttl)
            if metric == "sd_ratio_angle":
                ax.axhline(1.0, color=COL["ref"], lw=0.8)
        handles = [Line2D([], [], color=COL["naive"], lw=1.8), Line2D([], [], color=COL["disc"], lw=1.8)] + \
                  [Line2D([], [], color=COL["muted"], ls=RANK_LS[i % 3], lw=1.6) for i in range(len(surs))]
        axes[1].legend(handles, ["naive", "discrepancy"] + [f"rank {s['rank']}" for s in surs], loc="best", fontsize=8)
        fig.suptitle("Agreement with the full-solver posterior (mean over reference cases)", fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(fig_dir / "fig4_distance_to_full_solver_posterior.png", dpi=200)
        plt.close(fig)

    # F5: coverage vs sigma
    fig, axes = plt.subplots(1, len(surs), figsize=(3.6 * len(surs) + 0.6, 3.6), sharey=True, squeeze=False)
    band = 1.96 * np.sqrt(0.9 * 0.1 / n_cal)
    for si, s in enumerate(surs):
        ax = axes[0, si]
        ax.axhspan(0.9 - band, 0.9 + band, color=COL["grid"], zorder=0)
        ax.axhline(0.9, color=COL["muted"], lw=0.8)
        for kind in ("naive", "disc"):
            sub = agg[(agg.pod_rank == s["rank"]) & (agg.likelihood == kind)].sort_values("sigma")
            ax.plot(range(len(sub)), sub["joint_cov90"].values, "o-", color=COL[kind], lw=1.8, label=KIND_LABEL[kind])
        sg_ = sorted(cfg["sigmas_cal"])
        ax.set_xticks(range(len(sg_)))
        ax.set_xticklabels([f"{x:g}" for x in sg_], rotation=0)
        ax.set_xlabel("noise sd")
        ax.set_title(f"POD rank {s['rank']}")
        ax.set_ylim(0, 1.02)
        if si == 0:
            ax.set_ylabel("share of truths inside the 90% region")
            ax.legend(loc="lower left", fontsize=8)
    fig.suptitle(f"Calibration over {n_cal} prior-drawn truths (grey band: 95% binomial range around 0.9)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fig_dir / "fig5_calibration_coverage.png", dpi=200)
    plt.close(fig)

    # F6: PIT histograms at the smallest noise, middle rank
    sg_min = min(cfg["sigmas_cal"])
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.5), sharey=True)
    nb = 10 if n_cal >= 50 else 5
    exp = n_cal / nb
    lo_b, hi_b = exp - 1.96 * np.sqrt(exp * (1 - 1 / nb)), exp + 1.96 * np.sqrt(exp * (1 - 1 / nb))
    for r_, nm in enumerate(["amp", "angle"]):
        for c_, kind in enumerate(("naive", "disc")):
            ax = axes[r_, c_]
            sub = df_cal[(df_cal.sigma == sg_min) & (df_cal.pod_rank == surs[mid]["rank"]) & (df_cal.likelihood == kind)]
            ax.axhspan(lo_b, hi_b, color=COL["grid"], zorder=0)
            ax.hist(sub[f"{nm}_pit"], bins=np.linspace(0, 1, nb + 1), color=COL[kind], edgecolor="#fcfcfb", linewidth=1.5)
            ax.set_title(f"{PARAM_LABELS[r_]} - {KIND_LABEL[kind]}")
            if c_ == 0:
                ax.set_ylabel("count")
            if r_ == 1:
                ax.set_xlabel("posterior CDF at the true value")
    fig.suptitle(f"PIT histograms, noise {sg_min:g}, POD rank {surs[mid]['rank']} (flat = calibrated)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fig_dir / "fig6_pit_histograms.png", dpi=200)
    plt.close(fig)

    # F7: identifiability map
    sg_id = sorted(cfg["sigmas_cal"])[len(cfg["sigmas_cal"]) // 2]
    sub = df_cal[(df_cal.sigma == sg_id) & (df_cal.pod_rank == surs[mid]["rank"]) & (df_cal.likelihood == "disc")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for k, nm in enumerate(["amp", "angle"]):
        sc = axes[k].scatter(sub["amp_truth"], sub["angle_truth"], c=np.log10(sub[f"{nm}_sd"]), cmap="Blues", s=45,
                             edgecolors=COL["muted"], linewidths=0.5)
        fig.colorbar(sc, ax=axes[k], label=f"log10 posterior sd of {PARAM_LABELS[k]}")
        axes[k].set_xlabel("true logk_amp")
        axes[k].set_ylabel("true angle (deg)")
        axes[k].set_title(f"Where is {PARAM_LABELS[k].split(' ')[0]} identifiable?")
    fig.suptitle(f"Posterior width over the prior box (noise {sg_id:g}, rank {surs[mid]['rank']}, discrepancy likelihood)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(fig_dir / "fig7_identifiability_map.png", dpi=200)
    plt.close(fig)

    # F8: error vs noise
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for k, nm in enumerate(["amp", "angle"]):
        ax = axes[k]
        sgs = sorted(cfg["sigmas_cal"])
        for kind in ("naive", "disc"):
            for si, s in enumerate(surs):
                sub = agg[(agg.pod_rank == s["rank"]) & (agg.likelihood == kind)].sort_values("sigma")
                ax.plot(sub["sigma"], sub[f"{nm}_abs_err_median"], marker="o", ls=RANK_LS[si % 3], color=COL[kind], lw=1.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("noise sd")
        ax.set_ylabel(f"median |posterior mean - truth| ({'' if nm == 'amp' else 'deg'})")
        ax.set_title(PARAM_LABELS[k])
    handles = [Line2D([], [], color=COL["naive"], lw=1.8), Line2D([], [], color=COL["disc"], lw=1.8)] + \
              [Line2D([], [], color=COL["muted"], ls=RANK_LS[i % 3], lw=1.6) for i in range(len(surs))]
    axes[1].legend(handles, ["naive", "discrepancy"] + [f"rank {s['rank']}" for s in surs], fontsize=8)
    fig.suptitle("Estimation error vs measurement noise: a floor means surrogate error, not noise, limits accuracy", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fig_dir / "fig8_error_vs_noise.png", dpi=200)
    plt.close(fig)

    # ---- tables / Excel --------------------------------------------------------------
    log("Writing Excel workbook and CSV tables...")
    df_diag = pd.concat([
        df_case[["case", "sigma", "pod_rank", "likelihood", "rhat_max", "ess_min", "acceptance", "n_modes"]].assign(source="case study"),
        df_cal[["sigma", "pod_rank", "likelihood", "rhat_max", "ess_min", "acceptance", "n_modes"]].assign(source="calibration"),
    ], ignore_index=True)
    readme = pd.DataFrame({"sheet": [
        "Config", "Self_tests", "Surrogate_quality", "Case_studies", "Reference_full_solver", "Reference_comparison",
        "Calibration_summary", "Calibration_cases", "Diagnostics_summary"], "contents": [
        "Settings used for this run", "Automatic correctness checks (all must be True)",
        "Surrogate accuracy at the sensors by POD rank (validation set)",
        "Posterior summaries for 3 truths x noise levels x surrogate arms",
        "Full-solver reference posteriors (MCMC) with diagnostics",
        "Distance of each surrogate posterior to the full-solver posterior",
        "Coverage / error / width per (noise, rank, likelihood) over prior truths",
        "One row per calibration case and arm", "MCMC health: share of runs with R-hat>1.05, ESS<200, multimodal flag"]})
    diag_sum = df_diag.groupby(["source", "pod_rank", "likelihood"]).agg(
        runs=("rhat_max", "count"), rhat_gt_1p05=("rhat_max", lambda r: float(np.mean(r > 1.05))),
        ess_lt_200=("ess_min", lambda e: float(np.mean(e < 200))), multimodal=("n_modes", lambda m: float(np.mean(m > 1))),
        acceptance_mean=("acceptance", "mean")).reset_index()
    cfg_df = pd.DataFrame({"setting": [k for k in cfg], "value": [str(v) for v in cfg.values()]})
    sheets = {
        "README": readme, "Config": cfg_df, "Self_tests": st, "Surrogate_quality": df_surr, "Case_studies": df_case,
        "Reference_full_solver": df_ref, "Reference_comparison": df_cmp, "Calibration_summary": agg,
        "Calibration_cases": df_cal, "Diagnostics_summary": diag_sum,
    }
    xlsx = out / "bayesian_inversion_results.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        for nm, df in sheets.items():
            df.to_excel(xw, sheet_name=nm[:31], index=False)
            ws = xw.sheets[nm[:31]]
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:60]) + 2
                ws.column_dimensions[col[0].column_letter].width = min(max(width, 8), 60)
            for c in ws[1]:
                c.font = c.font.copy(bold=True)
            ws.freeze_panes = "A2"
    for nm, df in sheets.items():
        if nm not in ("README", "Config"):
            df.to_csv(out / "tables" / f"{nm}.csv", index=False)

    # ---- summary.md -------------------------------------------------------------------
    elapsed = time.perf_counter() - T_start
    write_summary(out, cfg, df_surr, df_case, df_ref, df_cmp, agg, df_cal, diag_sum, st, surs, mid, elapsed)
    log(f"Done in {elapsed / 60:.1f} min. Results in {out.resolve()}")


def fmt(x: float, p: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{p}g}"


def write_summary(out: Path, cfg, df_surr, df_case, df_ref, df_cmp, agg, df_cal, diag_sum, st, surs, mid, elapsed) -> None:
    n_cal = cfg["n_cal"]
    band = 1.96 * np.sqrt(0.9 * 0.1 / n_cal)
    mr = surs[mid]["rank"]
    L: list[str] = []
    L.append("# Bayesian inversion with the POD-GPR surrogate: results summary\n")
    L.append(f"*Generated automatically in {elapsed / 60:.1f} min. Mode: {'QUICK (workflow test, not research results)' if cfg['quick'] else 'full'}. "
             f"Numbers below come straight from the workbook; wording is rule-based, so check it against the figures.*\n")
    L.append("## Setup\n")
    L.append(f"- Unknowns: logk_amp and pattern angle (uniform prior on the study box). logk_mean is not inferred because pressure does not depend on it.")
    L.append(f"- Data: pressure at {cfg['n_side']**2} sensors from the full {cfg['nx']}x{cfg['nx']} solver plus Gaussian noise (known sd).")
    L.append(f"- Surrogates: POD-GPR (RBF, same settings as Experiment A) with POD ranks {', '.join(str(s['rank']) for s in surs)}, trained on {cfg['n_train']} LHS solves.")
    L.append(f"- Two likelihoods: *naive* (surrogate treated as exact) and *discrepancy* (surrogate error modelled as Gaussian from {cfg['n_val']} validation cases).")
    L.append(f"- Self-tests passed: {int(st['passed'].sum())}/{len(st)}.\n")
    L.append("## Surrogate error at the sensors vs measurement noise\n")
    L.append("| POD rank | validation field rel. L2 | sensor RMS error | bias-removed RMS |\n|---|---|---|---|")
    for _, r in df_surr.iterrows():
        L.append(f"| {int(r.pod_rank)} | {fmt(r.validation_field_rel_L2)} | {fmt(r.sensor_residual_RMS)} | {fmt(r.sensor_residual_RMS_bias_removed)} |")
    L.append("")
    cross = [s for s in cfg["sigmas_cal"] if s < surs[mid]["rms_sensor_resid"]]
    if cross:
        L.append(f"For rank {mr}, noise levels below about {fmt(surs[mid]['rms_sensor_resid'])} are smaller than the surrogate's own error at the sensors "
                 f"({', '.join(f'{s:g}' for s in cross)} in this run). That is where a naive posterior is expected to be too sharp.\n")
    else:
        L.append(f"For rank {mr}, every noise level in this run is above the surrogate's sensor error, so large naive-vs-discrepancy differences are not expected.\n")

    L.append("## Calibration over prior-drawn truths\n")
    L.append(f"Share of {n_cal} truths inside the joint 90% posterior region (target 0.90, 95% binomial range {0.9 - band:.2f}-{min(1.0, 0.9 + band):.2f}; "
             f"the 90% region is judged by posterior-sample Mahalanobis distance).\n")
    head = "| noise | " + " | ".join(f"rank {s['rank']} naive | rank {s['rank']} disc." for s in surs) + " |"
    L.append(head)
    L.append("|---|" + "---|" * (2 * len(surs)))
    for sg in sorted(cfg["sigmas_cal"]):
        cells = []
        for s in surs:
            for kind in ("naive", "disc"):
                v = agg[(agg.sigma == sg) & (agg.pod_rank == s["rank"]) & (agg.likelihood == kind)]["joint_cov90"]
                cells.append(fmt(float(v.iloc[0]), 2))
        L.append(f"| {sg:g} | " + " | ".join(cells) + " |")
    L.append("")
    smin = min(cfg["sigmas_cal"])
    for s in surs:
        vn = float(agg[(agg.sigma == smin) & (agg.pod_rank == s["rank"]) & (agg.likelihood == "naive")]["joint_cov90"].iloc[0])
        vd = float(agg[(agg.sigma == smin) & (agg.pod_rank == s["rank"]) & (agg.likelihood == "disc")]["joint_cov90"].iloc[0])
        tag_n = "within" if abs(vn - 0.9) <= band else ("below: overconfident, outside" if vn < 0.9 else "above: conservative, outside")
        tag_d = "within" if abs(vd - 0.9) <= band else ("below: overconfident, outside" if vd < 0.9 else "above: conservative, outside")
        L.append(f"- Rank {s['rank']}, noise {smin:g}: naive {vn:.2f} ({tag_n} the binomial range), discrepancy {vd:.2f} ({tag_d}).")
    L.append("")

    L.append("## Case studies vs the full-solver posterior\n")
    if len(df_cmp):
        sub = df_cmp[df_cmp.pod_rank == mr]
        L.append(f"Rank {mr}. *shift* = distance between posterior means in units of the reference posterior sd; *sd ratio* = surrogate posterior sd / reference sd (angle).\n")
        L.append("| case | noise | naive shift | disc. shift | naive sd ratio | disc. sd ratio |\n|---|---|---|---|---|---|")
        for (cn, sg), g in sub.groupby(["case", "sigma"]):
            n_ = g[g.likelihood == "naive"].iloc[0]
            d_ = g[g.likelihood == "disc"].iloc[0]
            L.append(f"| {cn} | {sg:g} | {fmt(n_.shift_mahal_ref)} | {fmt(d_.shift_mahal_ref)} | {fmt(n_.sd_ratio_angle)} | {fmt(d_.sd_ratio_angle)} |")
        L.append("")
        L.append("Reference chain health:\n")
        L.append("| case | noise | acceptance | max R-hat | min ESS | modes |\n|---|---|---|---|---|---|")
        for _, r in df_ref.iterrows():
            L.append(f"| {r.case} | {r.sigma:g} | {fmt(r.acceptance)} | {fmt(r.rhat_max, 3)} | {fmt(r.ess_min, 3)} | {int(r.n_modes)} |")
        L.append("")
    else:
        L.append("Full-solver reference posteriors were skipped in this run.\n")

    L.append("## MCMC health (all surrogate runs)\n")
    L.append("| source | rank | likelihood | runs | R-hat > 1.05 | ESS < 200 | multimodal flag |\n|---|---|---|---|---|---|---|")
    for _, r in diag_sum.iterrows():
        L.append(f"| {r.source} | {int(r.pod_rank)} | {r.likelihood} | {int(r.runs)} | {fmt(r.rhat_gt_1p05)} | {fmt(r.ess_lt_200)} | {fmt(r.multimodal)} |")
    L.append("")
    L.append("## What this does and does not show\n")
    L.append("- It tests the *surrogate* in an inference task with synthetic data from the same solver. It says nothing about real measurements, model misfit of the PDE itself, or non-Gaussian noise.")
    L.append("- The discrepancy model is stationary (one covariance for the whole box). Surrogate error is larger in some regions, so local miscalibration can remain.")
    L.append("- Calibration uses truths drawn from the prior; behaviour for a specific truth (see the case studies) can differ.")
    L.append("- Multimodality is flagged by multi-start optimisation on the grid, not proved absent. A multimodal flag with high R-hat means the chains did not mix between modes.")
    L.append("- Reference chains are short; trust them only where R-hat is close to 1 and ESS is in the hundreds.")
    L.append("- The surrogate is a single training set (one seed); no variation over training designs is estimated.\n")
    L.append("## Files\n")
    L.append("- `bayesian_inversion_results.xlsx` (all tables), `tables/*.csv`, `figures/fig1...fig8*.png`.")
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()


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

    kx = 2.0 * k[:, :-1] * k[:, 1:] / (k[:, :-1] + k[:, 1:])
    ky = 2.0 * k[:-1, :] * k[1:, :] / (k[:-1, :] + k[1:, :])

    n_cells = nx * ny
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    rhs = np.zeros(n_cells, dtype=float)

    def idx(i: int, j: int) -> int:
        return j * nx + i

    for j in range(ny):
        for i in range(nx):
            row = idx(i, j)
            diagonal = 0.0

            if i > 0:
                g = kx[j, i - 1] / hx**2
                diagonal += g
                rows.append(row); cols.append(idx(i - 1, j)); values.append(-g)
            else:
                g = 2.0 * k[j, 0] / hx**2
                diagonal += g
                rhs[row] += g * p_left

            if i < nx - 1:
                g = kx[j, i] / hx**2
                diagonal += g
                rows.append(row); cols.append(idx(i + 1, j)); values.append(-g)
            else:
                g = 2.0 * k[j, -1] / hx**2
                diagonal += g
                rhs[row] += g * p_right

            if j > 0:
                g = ky[j - 1, i] / hy**2
                diagonal += g
                rows.append(row); cols.append(idx(i, j - 1)); values.append(-g)
            if j < ny - 1:
                g = ky[j, i] / hy**2
                diagonal += g
                rows.append(row); cols.append(idx(i, j + 1)); values.append(-g)

            rows.append(row); cols.append(row); values.append(diagonal)

    A = coo_matrix((values, (rows, cols)), shape=(n_cells, n_cells)).tocsr()
    pressure = spsolve(A, rhs).reshape(ny, nx)
    if not np.all(np.isfinite(pressure)):
        raise RuntimeError("Darcy linear solve returned non-finite pressure values")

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


if __name__ == "__main__":
    p, X, Y, q = solve_darcy(nx=32, ny=24, params=(0.0, 0.0, 0.0))
    p_exact = 1.0 - X
    q_left, q_right = boundary_fluxes(p, (0.0, 0.0, 0.0))
    print("Constant-k verification")
    print(f"max pressure error : {np.max(np.abs(p - p_exact)):.3e}")
    print(f"left/right flux    : {q_left:.12f} / {q_right:.12f}")


"""Experiment A: compare regression methods on one shared POD representation.

All regressors for a given training design receive:
  * the exact same training parameter samples and pressure snapshots;
  * the exact same POD mean field, basis and retained rank;
  * the exact same validation set.

The final test set is generated independently and evaluated only after the
validation-based candidate selection is complete.

Important structural property of the supplied Darcy model
---------------------------------------------------------
For -div(k grad(p)) = 0 with fixed-pressure and no-flow boundaries, multiplying
k everywhere by exp(logk_mean) does not change p. Thus pressure depends on
(logk_amp, pattern_angle_deg), while q scales with logk_mean. By default, the
pressure regressors use columns (1, 2) of the normalized three-parameter input.
Flux is evaluated with all three physical parameters. Set
PRESSURE_INPUT_COLUMNS = (0, 1, 2) only if you deliberately want to retain the
inactive input dimension as a separate diagnostic experiment.

Run from this directory:
    python -m pip install -r requirements.txt
    python experiment_a.py
"""
from __future__ import annotations

import csv
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.stats import qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, RBF
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

from darcy import boundary_fluxes, solve_darcy


# =============================================================================
# 1. USER CONFIGURATION — REVIEW THESE VALUES BEFORE A FULL RUN
# =============================================================================

# These are the bounds in your previous study script. They are not independently
# established physical limits; replace them if your intended parameter domain differs.
LOW = np.array([-1.0, 0.2, 0.0], dtype=float)
HIGH = np.array([1.0, 1.5, 180.0], dtype=float)
PARAMETER_NAMES = ["logk_mean", "logk_amp", "pattern_angle_deg"]

# Main field surrogate: only parameters that change pressure in this model.
# Use (0, 1, 2) for a deliberately redundant 3-input diagnostic comparison.
PRESSURE_INPUT_COLUMNS = (1, 2)
PRESSURE_INPUT_NAMES = [PARAMETER_NAMES[i] for i in PRESSURE_INPUT_COLUMNS]

# Grid and boundary pressures. Match these to the solver used to generate data.
NX = 64
NY = 64
P_LEFT = 1.0
P_RIGHT = 0.0

# POD retains at least 1 - POD_TOL of the centred snapshot energy.
POD_TOL = 1e-4

# Validation study. Every size uses an independently generated LHS design.
SAMPLE_SIZES = [16, 32, 64, 128, 256]
N_REPEATS = 3
FINAL_N = 256  # align the final head-to-head budget with the previous 256-snapshot study
N_VALIDATION = 128
N_TEST = 256

# Regression training settings.
GPR_ALPHA = 1e-8
GPR_RESTARTS = 1  # one additional optimizer restart for more robust kernel tuning
GPR_LENGTH_SCALE_BOUNDS = (1e-2, 1e2)
ANN_MAX_ITER = 2500
ANN_TOL = 1e-5

# Seeds make designs and stochastic ANN fits reproducible.
MASTER_SEED = 20261111
VALIDATION_SEED = 11011
TEST_SEED = 22022
FINAL_TRAIN_SEED = 33033

OUTPUT_DIR = Path("experiment_a_results")


# =============================================================================
# 2. CONFIGURATION, DATA GENERATION AND METRICS
# =============================================================================


def validate_configuration() -> None:
    if LOW.shape != HIGH.shape or LOW.ndim != 1 or len(LOW) != 3:
        raise ValueError("LOW and HIGH must be length-3 vectors.")
    if np.any(HIGH <= LOW):
        raise ValueError("Every upper parameter bound must exceed its lower bound.")
    if any(n < 8 for n in SAMPLE_SIZES):
        raise ValueError("Use training sample sizes of at least 8 for this comparison.")
    if sorted(set(SAMPLE_SIZES)) != SAMPLE_SIZES:
        raise ValueError("SAMPLE_SIZES must be unique and sorted.")
    if FINAL_N not in SAMPLE_SIZES:
        raise ValueError("FINAL_N must be included in SAMPLE_SIZES.")
    if N_REPEATS < 2:
        raise ValueError("Use at least two independent training-design repetitions.")
    if N_VALIDATION < 16 or N_TEST < 16:
        raise ValueError("Validation and test sets should each contain at least 16 cases.")
    if not (0.0 < POD_TOL < 1.0):
        raise ValueError("POD_TOL must be between zero and one.")
    if not PRESSURE_INPUT_COLUMNS:
        raise ValueError("At least one pressure input column is required.")
    if any(i not in (0, 1, 2) for i in PRESSURE_INPUT_COLUMNS):
        raise ValueError("PRESSURE_INPUT_COLUMNS must contain indices from 0, 1, 2.")
    if len(set(PRESSURE_INPUT_COLUMNS)) != len(PRESSURE_INPUT_COLUMNS):
        raise ValueError("PRESSURE_INPUT_COLUMNS cannot contain duplicates.")


def to_physical(U: np.ndarray) -> np.ndarray:
    U = np.asarray(U, dtype=float)
    return LOW + U * (HIGH - LOW)


def make_lhs(n: int, seed: int) -> np.ndarray:
    """Generate a parameter design with a true LHS in pressure-active space.

    With PRESSURE_INPUT_COLUMNS=(1, 2), logk_amp and angle are sampled jointly
    by a 2D LHS. The pressure-inactive logk_mean is sampled independently by a
    1D LHS, so it remains available for flux diagnostics without degrading the
    active 2D design. If the user deliberately enables the 3-input ablation,
    all three inputs are generated jointly as a 3D LHS instead.
    """
    active = tuple(PRESSURE_INPUT_COLUMNS)
    inactive = tuple(i for i in range(3) if i not in active)
    U = np.empty((n, 3), dtype=float)
    U[:, active] = qmc.LatinHypercube(d=len(active), seed=seed).random(n)
    for offset, column in enumerate(inactive, start=1):
        U[:, column] = qmc.LatinHypercube(d=1, seed=seed + 1000 * offset).random(n).ravel()
    return U


def verify_parameter_structure() -> dict[str, float]:
    """Check the two structural properties used by this experiment.

    (1) Pressure is invariant to a global log-permeability shift.
    (2) The supplied heterogeneity pattern does not make the fields at the two
        angle bounds equivalent. This supports a bounded, non-periodic input.
    """
    amp = 0.5 * (LOW[1] + HIGH[1])
    angle = 0.37 * LOW[2] + 0.63 * HIGH[2]
    mean_low = tuple(float(v) for v in (LOW[0], amp, angle))
    mean_high = tuple(float(v) for v in (HIGH[0], amp, angle))
    p_low, _, _, q_low = solve_darcy(
        nx=NX, ny=NY, params=mean_low, p_left=P_LEFT, p_right=P_RIGHT
    )
    p_high, _, _, q_high = solve_darcy(
        nx=NX, ny=NY, params=mean_high, p_left=P_LEFT, p_right=P_RIGHT
    )
    pressure_mean_invariance = relative_l2(p_low.ravel()[None, :], p_high.ravel()[None, :])
    expected_flux_ratio = float(np.exp(HIGH[0] - LOW[0]))
    observed_flux_ratio = float(q_high / q_low)
    flux_scale_relative_error = abs(observed_flux_ratio - expected_flux_ratio) / abs(expected_flux_ratio)

    mid_mean = 0.5 * (LOW[0] + HIGH[0])
    p_angle_low, _, _, _ = solve_darcy(
        nx=NX, ny=NY,
        params=(float(mid_mean), float(amp), float(LOW[2])),
        p_left=P_LEFT, p_right=P_RIGHT,
    )
    p_angle_high, _, _, _ = solve_darcy(
        nx=NX, ny=NY,
        params=(float(mid_mean), float(amp), float(HIGH[2])),
        p_left=P_LEFT, p_right=P_RIGHT,
    )
    endpoint_pressure_difference = relative_l2(
        p_angle_low.ravel()[None, :], p_angle_high.ravel()[None, :]
    )

    checks = {
        "pressure_relative_difference_across_logk_mean_bounds": float(pressure_mean_invariance),
        "expected_flux_ratio_high_vs_low_logk_mean": expected_flux_ratio,
        "observed_flux_ratio_high_vs_low_logk_mean": observed_flux_ratio,
        "flux_ratio_relative_error": float(flux_scale_relative_error),
        "pressure_relative_difference_between_angle_bounds": float(endpoint_pressure_difference),
    }
    if pressure_mean_invariance > 1e-9:
        raise RuntimeError(
            "Pressure is not invariant to logk_mean at the expected numerical tolerance. "
            "Recheck the solver, equation, or boundary conditions before excluding this input."
        )
    if flux_scale_relative_error > 1e-8:
        raise RuntimeError(
            "Flux does not scale as exp(delta logk_mean). Recheck the solver before proceeding."
        )
    if endpoint_pressure_difference < 1e-8:
        raise RuntimeError(
            "The angle-bound fields are numerically indistinguishable. The current "
            "non-periodic angle interpretation should be reviewed."
        )
    return checks


def solve_many(U: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Run the full-order Darcy model; return flattened fields, left fluxes, shape."""
    U = np.asarray(U, dtype=float)
    if U.ndim != 2 or U.shape[1] != 3:
        raise ValueError("Input design must have shape (n_samples, 3).")

    snapshots: list[np.ndarray] = []
    fluxes: list[float] = []
    field_shape: tuple[int, int] | None = None

    for i, u in enumerate(U):
        params = tuple(float(v) for v in to_physical(u))
        pressure, _, _, q_left = solve_darcy(
            nx=NX, ny=NY, params=params, p_left=P_LEFT, p_right=P_RIGHT
        )
        pressure = np.asarray(pressure, dtype=float)
        if pressure.shape != (NY, NX):
            raise ValueError(
                f"Solver returned {pressure.shape}; expected {(NY, NX)}. "
                "Check NX/NY against your solver configuration."
            )
        if not np.all(np.isfinite(pressure)) or not np.isfinite(q_left):
            raise ValueError(f"Non-finite solver result at sample {i}.")
        if field_shape is None:
            field_shape = pressure.shape
        elif pressure.shape != field_shape:
            raise ValueError("Inconsistent pressure-field shapes from solver.")
        snapshots.append(pressure.ravel())
        fluxes.append(float(q_left))

    assert field_shape is not None
    return np.vstack(snapshots), np.asarray(fluxes), field_shape


def relative_l2(pred: np.ndarray, truth: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    denom = max(float(np.linalg.norm(truth)), np.finfo(float).tiny)
    return float(np.linalg.norm(pred - truth) / denom)


def field_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if pred.shape != truth.shape or pred.ndim != 2:
        raise ValueError("Field prediction and truth must have matching (cases, dofs) shapes.")
    tiny = np.finfo(float).tiny
    case_num = np.linalg.norm(pred - truth, axis=1)
    case_den = np.maximum(np.linalg.norm(truth, axis=1), tiny)
    errors = case_num / case_den
    return {
        "relative_l2_global": relative_l2(pred, truth),
        "relative_l2_case_mean": float(np.mean(errors)),
        "relative_l2_case_median": float(np.median(errors)),
        "relative_l2_case_max": float(np.max(errors)),
        "rmse_all_values": float(np.sqrt(np.mean((pred - truth) ** 2))),
        "max_absolute_error": float(np.max(np.abs(pred - truth))),
    }


def flux_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    tiny = np.finfo(float).tiny
    rel = np.abs(pred - truth) / np.maximum(np.abs(truth), tiny)
    return {
        "flux_relative_l2": relative_l2(pred, truth),
        "flux_relative_abs_error_mean": float(np.mean(rel)),
        "flux_relative_abs_error_median": float(np.median(rel)),
        "flux_relative_abs_error_max": float(np.max(rel)),
        "flux_rmse": float(np.sqrt(np.mean((pred - truth) ** 2))),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    # Use the union of fields, since optional uncertainty metrics are blank for non-GP models.
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# 3. TRAINING-ONLY POD BASIS
# =============================================================================


def fit_pod(U_train: np.ndarray, S_train: np.ndarray) -> dict[str, Any]:
    """Fit a centred POD basis using training snapshots only."""
    del U_train  # kept in the signature to make the training-only boundary explicit
    started = time.perf_counter()
    mean_field = np.mean(S_train, axis=0)
    centered = S_train - mean_field
    _, singular_values, Vt = np.linalg.svd(centered, full_matrices=False)
    energy = singular_values**2
    total_energy = float(np.sum(energy))

    if total_energy <= np.finfo(float).eps:
        phi = np.zeros((S_train.shape[1], 0), dtype=float)
        rank = 0
        captured = 1.0
    else:
        cumulative = np.cumsum(energy) / total_energy
        rank = int(np.searchsorted(cumulative, 1.0 - POD_TOL) + 1)
        rank = max(1, min(rank, Vt.shape[0]))
        phi = Vt[:rank].T.copy()
        captured = float(cumulative[rank - 1])

    coefficients = centered @ phi
    return {
        "mean_field": mean_field,
        "phi": phi,
        "coefficients": coefficients,
        "rank": rank,
        "captured_energy": captured,
        "pod_fit_seconds": time.perf_counter() - started,
    }


def project_fields(S: np.ndarray, pod: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return POD coefficients and orthogonal projection of fields onto the basis."""
    mean = pod["mean_field"]
    phi = pod["phi"]
    if phi.shape[1] == 0:
        coeff = np.zeros((len(S), 0), dtype=float)
        projected = np.repeat(mean[None, :], len(S), axis=0)
    else:
        coeff = (S - mean) @ phi
        projected = mean + coeff @ phi.T
    return coeff, projected


def reconstruct_fields(coefficients: np.ndarray, pod: dict[str, Any]) -> np.ndarray:
    mean = pod["mean_field"]
    phi = pod["phi"]
    if phi.shape[1] == 0:
        return np.repeat(mean[None, :], len(coefficients), axis=0)
    return mean + coefficients @ phi.T


# =============================================================================
# 4. REGRESSION CANDIDATES
# =============================================================================


def build_candidates() -> list[tuple[str, dict[str, Any]]]:
    """Return (family, hyperparameter configuration) pairs."""
    candidates: list[tuple[str, dict[str, Any]]] = []

    for kernel_name, nu in [("RBF", None), ("Matern_0p5", 0.5),
                            ("Matern_1p5", 1.5), ("Matern_2p5", 2.5)]:
        candidates.append(("GPR", {"kernel_name": kernel_name, "nu": nu}))

    for epsilon in (0.5, 1.0, 2.0, 4.0):
        candidates.append(("RBF_Multiquadric", {"epsilon": epsilon, "smoothing": 1e-6}))

    for smoothing in (1e-8, 1e-5, 1e-3, 1e-1):
        candidates.append(("ThinPlateSpline", {"smoothing": smoothing}))

    for n_knots in (3, 4):
        for alpha in (1e-4, 1e-2):
            candidates.append(("TensorCubicBSpline", {"n_knots": n_knots, "alpha": alpha}))

    for hidden in ((32, 32), (64, 64)):
        for alpha in (1e-4, 1e-3):
            candidates.append(("ANN", {"hidden_layer_sizes": list(hidden), "alpha": alpha}))

    for degree in (1, 2):
        for alpha in (1e-6, 1e-3):
            candidates.append(("Polynomial", {"degree": degree, "alpha": alpha}))

    return candidates


def tensor_bspline_features(
    X: np.ndarray,
    transformers: list[SplineTransformer] | None = None,
    n_knots: int = 3,
) -> tuple[np.ndarray, list[SplineTransformer]]:
    """Construct a tensor-product cubic B-spline basis for 2D or 3D inputs."""
    if transformers is None:
        transformers = [
            SplineTransformer(
                degree=3,
                knots=np.linspace(0.0, 1.0, n_knots)[:, None],
                extrapolation="constant",
                include_bias=True,
            )
            for _ in range(X.shape[1])
        ]
        one_d = [transformers[j].fit_transform(X[:, j:j + 1]) for j in range(X.shape[1])]
    else:
        one_d = [transformers[j].transform(X[:, j:j + 1]) for j in range(X.shape[1])]

    # Tensor products for arbitrary dimension; our current problem has two active inputs.
    product = one_d[0]
    for basis in one_d[1:]:
        product = (product[:, :, None] * basis[:, None, :]).reshape(len(X), -1)
    return product, transformers


def fit_candidate(
    family: str,
    config: dict[str, Any],
    X_train: np.ndarray,
    C_train: np.ndarray,
    seed: int,
) -> tuple[Callable[..., Any], float, dict[str, Any]]:
    """Fit one regression candidate to POD coefficients."""
    started = time.perf_counter()
    target_scaler = StandardScaler().fit(C_train)
    C_scaled = target_scaler.transform(C_train)
    metadata: dict[str, Any] = {}

    if family == "GPR":
        gps = []
        for k in range(C_scaled.shape[1]):
            if config["kernel_name"] == "RBF":
                base_kernel = RBF(
                    length_scale=np.full(X_train.shape[1], 0.3),
                    length_scale_bounds=GPR_LENGTH_SCALE_BOUNDS,
                )
            else:
                nu = float(config["nu"])
                base_kernel = Matern(
                    length_scale=np.full(X_train.shape[1], 0.3),
                    length_scale_bounds=GPR_LENGTH_SCALE_BOUNDS,
                    nu=nu,
                )
            kernel = ConstantKernel(1.0, (1e-2, 1e2)) * base_kernel
            gp = GaussianProcessRegressor(
                kernel=kernel,
                alpha=GPR_ALPHA,
                normalize_y=False,
                n_restarts_optimizer=GPR_RESTARTS,
                random_state=seed + k,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp.fit(X_train, C_scaled[:, k])
            gps.append(gp)

        def predict(X_query: np.ndarray, return_std: bool = False):
            means, stds = [], []
            for gp in gps:
                if return_std:
                    mean_k, std_k = gp.predict(X_query, return_std=True)
                    means.append(mean_k)
                    stds.append(std_k)
                else:
                    means.append(gp.predict(X_query))
            mean_scaled = np.column_stack(means)
            mean = target_scaler.inverse_transform(mean_scaled)
            if return_std:
                std_scaled = np.column_stack(stds)
                std = std_scaled * target_scaler.scale_[None, :]
                return mean, std
            return mean

        metadata["n_gp_models"] = len(gps)

    elif family == "RBF_Multiquadric":
        model = RBFInterpolator(
            X_train,
            C_scaled,
            kernel="multiquadric",
            epsilon=float(config["epsilon"]),
            smoothing=float(config["smoothing"]),
        )

        def predict(X_query: np.ndarray, return_std: bool = False):
            if return_std:
                raise ValueError("RBF interpolation does not provide calibrated predictive uncertainty.")
            return target_scaler.inverse_transform(np.asarray(model(X_query)))

    elif family == "ThinPlateSpline":
        model = RBFInterpolator(
            X_train,
            C_scaled,
            kernel="thin_plate_spline",
            degree=1,
            smoothing=float(config["smoothing"]),
        )

        def predict(X_query: np.ndarray, return_std: bool = False):
            if return_std:
                raise ValueError("Thin-plate spline does not provide predictive uncertainty.")
            return target_scaler.inverse_transform(np.asarray(model(X_query)))

    elif family == "TensorCubicBSpline":
        n_knots = int(config["n_knots"])
        basis_train, transformers = tensor_bspline_features(X_train, n_knots=n_knots)
        # Keep the bounded partition-of-unity basis unscaled. Standardizing rare
        # boundary basis functions can magnify extrapolation dramatically.
        model = Ridge(alpha=float(config["alpha"]), fit_intercept=False)
        model.fit(basis_train, C_scaled)

        def predict(X_query: np.ndarray, return_std: bool = False):
            if return_std:
                raise ValueError("B-spline regression does not provide predictive uncertainty.")
            B_query, _ = tensor_bspline_features(X_query, transformers=transformers)
            return target_scaler.inverse_transform(model.predict(B_query))

        metadata["spline_feature_count"] = int(basis_train.shape[1])

    elif family == "ANN":
        input_scaler = StandardScaler().fit(X_train)
        X_scaled = input_scaler.transform(X_train)
        model = MLPRegressor(
            hidden_layer_sizes=tuple(config["hidden_layer_sizes"]),
            activation="tanh",
            solver="adam",
            alpha=float(config["alpha"]),
            learning_rate_init=1e-3,
            max_iter=ANN_MAX_ITER,
            early_stopping=False,
            n_iter_no_change=150,
            tol=ANN_TOL,
            random_state=seed,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X_scaled, C_scaled)
        metadata["ann_n_iter"] = int(model.n_iter_)
        metadata["ann_convergence_warning"] = bool(
            any(issubclass(w.category, ConvergenceWarning) for w in caught)
        )

        def predict(X_query: np.ndarray, return_std: bool = False):
            if return_std:
                raise ValueError("ANN in this experiment does not provide calibrated uncertainty.")
            return target_scaler.inverse_transform(model.predict(input_scaler.transform(X_query)))

    elif family == "Polynomial":
        degree = int(config["degree"])
        polynomial = PolynomialFeatures(degree=degree, include_bias=False)
        F_train = polynomial.fit_transform(X_train)
        feature_scaler = StandardScaler().fit(F_train)
        F_scaled = feature_scaler.transform(F_train)
        model = Ridge(alpha=float(config["alpha"]), fit_intercept=True)
        model.fit(F_scaled, C_scaled)

        def predict(X_query: np.ndarray, return_std: bool = False):
            if return_std:
                raise ValueError("Polynomial regression does not provide predictive uncertainty.")
            F_query = polynomial.transform(X_query)
            return target_scaler.inverse_transform(model.predict(feature_scaler.transform(F_query)))

        metadata["polynomial_feature_count"] = int(F_train.shape[1])

    else:
        raise ValueError(f"Unknown regression family: {family}")

    return predict, time.perf_counter() - started, metadata


# =============================================================================
# 5. VALIDATION-ONLY MODEL AND HYPERPARAMETER COMPARISON
# =============================================================================


def evaluate_validation_candidate(
    family: str,
    config: dict[str, Any],
    U_train: np.ndarray,
    pod: dict[str, Any],
    U_validation: np.ndarray,
    S_validation: np.ndarray,
    repeat: int,
    seed: int,
) -> dict[str, Any]:
    C_validation, S_validation_projected = project_fields(S_validation, pod)
    X_train = U_train[:, PRESSURE_INPUT_COLUMNS]
    X_validation = U_validation[:, PRESSURE_INPUT_COLUMNS]

    candidate_id = json.dumps(config, sort_keys=True)
    base = {
        "repeat": repeat,
        "n_train": len(U_train),
        "model_family": family,
        "candidate_id": candidate_id,
        "config": candidate_id,
        "pod_rank": pod["rank"],
        "pod_captured_energy": pod["captured_energy"],
        "pod_fit_seconds": pod["pod_fit_seconds"],
    }

    if pod["rank"] == 0:
        pred_fields = np.repeat(pod["mean_field"][None, :], len(U_validation), axis=0)
        total = field_metrics(pred_fields, S_validation)
        truncation = field_metrics(S_validation_projected, S_validation)
        return {
            **base,
            **{f"validation_{k}": v for k, v in total.items()},
            "validation_regression_rel_l2": 0.0,
            "validation_pod_truncation_rel_l2": truncation["relative_l2_global"],
            "fit_seconds": 0.0,
            "predict_seconds": 0.0,
            "uncertainty_predict_seconds": "",
            "coverage90_coeff": "",
            "coverage95_coeff": "",
            "mean_width90_coeff": "",
            "mean_width95_coeff": "",
            "status": "ok_constant_field",
        }

    predictor, fit_seconds, metadata = fit_candidate(
        family, config, X_train, pod["coefficients"], seed
    )
    # Time mean inference consistently for every method, including POD-field
    # reconstruction. GP uncertainty is timed separately so it does not make
    # GPR mean prediction look slower than deterministic regressors.
    predict_started = time.perf_counter()
    C_pred = predictor(X_validation)
    S_pred = reconstruct_fields(C_pred, pod)
    predict_seconds = time.perf_counter() - predict_started

    C_std = None
    uncertainty_predict_seconds: float | str = ""
    if family == "GPR":
        uncertainty_started = time.perf_counter()
        _, C_std = predictor(X_validation, return_std=True)
        uncertainty_predict_seconds = time.perf_counter() - uncertainty_started
    total = field_metrics(S_pred, S_validation)
    regression = relative_l2(S_pred, S_validation_projected)
    truncation = field_metrics(S_validation_projected, S_validation)

    coverage90 = coverage95 = width90 = width95 = ""
    if C_std is not None:
        z90, z95 = 1.6448536269514722, 1.959963984540054
        abs_resid = np.abs(C_validation - C_pred)
        safe_std = np.maximum(C_std, 1e-14)
        coverage90 = float(np.mean(abs_resid <= z90 * safe_std))
        coverage95 = float(np.mean(abs_resid <= z95 * safe_std))
        width90 = float(np.mean(2.0 * z90 * C_std))
        width95 = float(np.mean(2.0 * z95 * C_std))

    return {
        **base,
        **{f"validation_{k}": v for k, v in total.items()},
        "validation_regression_rel_l2": regression,
        "validation_pod_truncation_rel_l2": truncation["relative_l2_global"],
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "uncertainty_predict_seconds": uncertainty_predict_seconds,
        "coverage90_coeff": coverage90,
        "coverage95_coeff": coverage95,
        "mean_width90_coeff": width90,
        "mean_width95_coeff": width95,
        "status": "ok",
        **metadata,
    }


def run_validation_experiment(
    U_validation: np.ndarray,
    S_validation: np.ndarray,
) -> list[dict[str, Any]]:
    candidates = build_candidates()
    records: list[dict[str, Any]] = []
    total_runs = N_REPEATS * len(SAMPLE_SIZES)
    run_no = 0

    for repeat in range(N_REPEATS):
        for n_train in SAMPLE_SIZES:
            run_no += 1
            seed = MASTER_SEED + repeat * 100_000 + n_train * 10
            U_train = make_lhs(n_train, seed)
            S_train, _, _ = solve_many(U_train)
            print(
                f"\n[validation {run_no}/{total_runs}] repeat={repeat + 1}/{N_REPEATS}, "
                f"N={n_train}; fitting one shared POD basis"
            )
            pod = fit_pod(U_train, S_train)

            for candidate_index, (family, config) in enumerate(candidates, start=1):
                try:
                    row = evaluate_validation_candidate(
                        family, config, U_train, pod,
                        U_validation, S_validation,
                        repeat=repeat, seed=seed + candidate_index,
                    )
                except Exception as exc:
                    row = {
                        "repeat": repeat,
                        "n_train": n_train,
                        "model_family": family,
                        "candidate_id": json.dumps(config, sort_keys=True),
                        "config": json.dumps(config, sort_keys=True),
                        "status": f"failed: {type(exc).__name__}: {exc}",
                        "validation_relative_l2_global": np.nan,
                    }
                records.append(row)
                score = row.get("validation_relative_l2_global", np.nan)
                if np.isfinite(score):
                    print(f"  {family:22s} {str(config):48s} val={score:.4e}")
                else:
                    print(f"  {family:22s} {str(config):48s} FAILED: {row.get('status', '')}")

    return records


def summarize_validation(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    successful = [r for r in records if r.get("status") == "ok"]
    groups: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for row in successful:
        key = (row["model_family"], int(row["n_train"]), row["candidate_id"])
        groups.setdefault(key, []).append(row)

    candidate_summary: list[dict[str, Any]] = []
    for (family, n_train, candidate_id), rows in groups.items():
        values = np.asarray([r["validation_relative_l2_global"] for r in rows], dtype=float)
        reg_values = np.asarray([r["validation_regression_rel_l2"] for r in rows], dtype=float)
        fit_values = np.asarray([r["fit_seconds"] for r in rows], dtype=float)
        pred_values = np.asarray([r["predict_seconds"] for r in rows], dtype=float)
        # Do not rank a candidate on a subset of repetitions: a failed fit in
        # one repeat must not give it an artificially favourable mean.
        if len(rows) != N_REPEATS:
            continue
        candidate_summary.append({
            "model_family": family,
            "n_train": n_train,
            "candidate_id": candidate_id,
            "n_successful_repeats": len(rows),
            "validation_rel_l2_mean": float(np.mean(values)),
            "validation_rel_l2_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "validation_regression_rel_l2_mean": float(np.mean(reg_values)),
            "fit_seconds_mean": float(np.mean(fit_values)),
            "predict_seconds_mean": float(np.mean(pred_values)),
            "uncertainty_predict_seconds_mean": _finite_mean([
                r.get("uncertainty_predict_seconds") for r in rows
            ]),
            "pod_rank_mean": float(np.mean([r["pod_rank"] for r in rows])),
            "pod_truncation_rel_l2_mean": float(np.mean([
                r["validation_pod_truncation_rel_l2"] for r in rows
            ])),
            "coverage90_coeff_mean": _finite_mean([r.get("coverage90_coeff") for r in rows]),
            "coverage95_coeff_mean": _finite_mean([r.get("coverage95_coeff") for r in rows]),
            "mean_width90_coeff": _finite_mean([r.get("mean_width90_coeff") for r in rows]),
            "mean_width95_coeff": _finite_mean([r.get("mean_width95_coeff") for r in rows]),
            "config": candidate_id,
        })

    # At each training size, pick the hyperparameter candidate for each family
    # using the mean validation error across independent design repetitions.
    best_by_size: list[dict[str, Any]] = []
    families_sizes = sorted({(r["model_family"], r["n_train"]) for r in candidate_summary})
    for family, n_train in families_sizes:
        candidates_here = [
            r for r in candidate_summary
            if r["model_family"] == family and r["n_train"] == n_train
        ]
        best = min(candidates_here, key=lambda r: r["validation_rel_l2_mean"])
        best_by_size.append({**best, "selection": "best candidate within family at this N"})

    return best_by_size


def _finite_mean(values: list[Any]) -> float | str:
    numeric = [float(v) for v in values if isinstance(v, (int, float, np.number)) and np.isfinite(v)]
    return float(np.mean(numeric)) if numeric else ""


def select_final_candidates(summary: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    at_final_n = [r for r in summary if int(r["n_train"]) == FINAL_N]
    selected: dict[str, dict[str, Any]] = {}
    for family in sorted({r["model_family"] for r in at_final_n}):
        rows = [r for r in at_final_n if r["model_family"] == family]
        if not rows:
            continue
        selected[family] = min(rows, key=lambda r: r["validation_rel_l2_mean"])
    return selected


# =============================================================================
# 6. FINAL COMMON-BASIS TEST — TEST SET USED ONCE
# =============================================================================


def predict_fluxes(
    pressure_fields: np.ndarray,
    U: np.ndarray,
    field_shape: tuple[int, int],
) -> np.ndarray:
    result = np.empty(len(U), dtype=float)
    for i, (field, u) in enumerate(zip(pressure_fields, U)):
        params = tuple(float(v) for v in to_physical(u))
        q_left, _ = boundary_fluxes(
            field.reshape(field_shape), params,
            nx=NX, ny=NY, p_left=P_LEFT, p_right=P_RIGHT,
        )
        result[i] = q_left
    return result


def run_final_test(
    selected: dict[str, dict[str, Any]],
    U_test: np.ndarray,
    S_test: np.ndarray,
    Q_test: np.ndarray,
    field_shape: tuple[int, int],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, Any]]:
    """Fit every selected family on one dataset and one shared POD basis."""
    U_final = make_lhs(FINAL_N, FINAL_TRAIN_SEED)
    S_final, Q_final, _ = solve_many(U_final)
    pod = fit_pod(U_final, S_final)
    X_final = U_final[:, PRESSURE_INPUT_COLUMNS]
    X_test = U_test[:, PRESSURE_INPUT_COLUMNS]
    C_test, S_test_projected = project_fields(S_test, pod)
    truncation = field_metrics(S_test_projected, S_test)

    # Shared basis checks: every regression method below receives this exact POD object.
    predictions: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    test_case_rows: list[dict[str, Any]] = []

    for family, choice in selected.items():
        config = json.loads(choice["candidate_id"])
        predictor, fit_seconds, metadata = fit_candidate(
            family, config, X_final, pod["coefficients"], FINAL_TRAIN_SEED + len(rows) + 1
        )
        # Mean prediction time includes coefficient regression and POD
        # reconstruction. GP uncertainty estimation is measured separately.
        start_pred = time.perf_counter()
        C_pred = predictor(X_test)
        S_pred = reconstruct_fields(C_pred, pod)
        predict_seconds = time.perf_counter() - start_pred
        predictions[family] = S_pred

        C_std = None
        uncertainty_predict_seconds: float | str = ""
        if family == "GPR":
            uncertainty_started = time.perf_counter()
            _, C_std = predictor(X_test, return_std=True)
            uncertainty_predict_seconds = time.perf_counter() - uncertainty_started

        total = field_metrics(S_pred, S_test)
        regression_rel = relative_l2(S_pred, S_test_projected)
        total_sq = float(np.linalg.norm(S_test - S_pred) ** 2)
        trunc_sq = float(np.linalg.norm(S_test - S_test_projected) ** 2)
        regression_sq = float(np.linalg.norm(S_test_projected - S_pred) ** 2)
        decomposition_identity_error = abs(total_sq - trunc_sq - regression_sq) / max(
            total_sq, np.finfo(float).tiny
        )
        flux_started = time.perf_counter()
        q_pred = predict_fluxes(S_pred, U_test, field_shape)
        flux_postprocess_seconds = time.perf_counter() - flux_started
        q_scores = flux_metrics(q_pred, Q_test)

        coverage90 = coverage95 = width90 = width95 = ""
        if C_std is not None:
            z90, z95 = 1.6448536269514722, 1.959963984540054
            abs_resid = np.abs(C_test - C_pred)
            safe_std = np.maximum(C_std, 1e-14)
            coverage90 = float(np.mean(abs_resid <= z90 * safe_std))
            coverage95 = float(np.mean(abs_resid <= z95 * safe_std))
            width90 = float(np.mean(2.0 * z90 * C_std))
            width95 = float(np.mean(2.0 * z95 * C_std))

        row = {
            "model_family": family,
            "selected_config": choice["candidate_id"],
            "n_train": FINAL_N,
            "n_test": len(U_test),
            "pod_rank": pod["rank"],
            "pod_captured_energy": pod["captured_energy"],
            "pod_fit_seconds": pod["pod_fit_seconds"],
            "regressor_fit_seconds": fit_seconds,
            "prediction_seconds_batch": predict_seconds,
            "prediction_ms_per_case_including_POD_reconstruction": 1000.0 * predict_seconds / len(U_test),
            "uncertainty_prediction_seconds_batch": uncertainty_predict_seconds,
            "flux_postprocess_seconds_batch": flux_postprocess_seconds,
            "total_pressure_plus_flux_ms_per_case": (
                1000.0 * (predict_seconds + flux_postprocess_seconds) / len(U_test)
            ),
            "validation_rel_l2_mean_for_selection": choice["validation_rel_l2_mean"],
            "pod_truncation_rel_l2": truncation["relative_l2_global"],
            "regression_rel_l2_vs_projection": regression_rel,
            "error_decomposition_identity_relative_error": decomposition_identity_error,
            **total,
            **q_scores,
            "coefficient_coverage90": coverage90,
            "coefficient_coverage95": coverage95,
            "coefficient_mean_width90": width90,
            "coefficient_mean_width95": width95,
            **metadata,
        }
        rows.append(row)

        case_rel = np.linalg.norm(S_pred - S_test, axis=1) / np.maximum(
            np.linalg.norm(S_test, axis=1), np.finfo(float).tiny
        )
        flux_rel = np.abs(q_pred - Q_test) / np.maximum(np.abs(Q_test), np.finfo(float).tiny)
        for i in range(len(U_test)):
            physical = to_physical(U_test[i])
            test_case_rows.append({
                "model_family": family,
                "case_index": i,
                "logk_mean": physical[0],
                "logk_amp": physical[1],
                "pattern_angle_deg": physical[2],
                "field_relative_l2": case_rel[i],
                "q_left_true": Q_test[i],
                "q_left_pred": q_pred[i],
                "flux_relative_abs_error": flux_rel[i],
            })

        print(
            f"[final test] {family:22s} field rel-L2={total['relative_l2_global']:.5e} "
            f"flux rel-L2={q_scores['flux_relative_l2']:.5e}"
        )

    final_data = {
        "U_final": U_final,
        "S_final": S_final,
        "Q_final": Q_final,
        "pod": pod,
        "S_test_projected": S_test_projected,
        "test_case_rows": test_case_rows,
    }
    return rows, predictions, final_data


# =============================================================================
# 7. PLOTS AND SAVED OUTPUTS
# =============================================================================


def plot_validation_curves(summary: list[dict[str, Any]], out_path: Path) -> None:
    families = sorted({r["model_family"] for r in summary})
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    for family in families:
        rows = sorted(
            [r for r in summary if r["model_family"] == family],
            key=lambda r: int(r["n_train"]),
        )
        if not rows:
            continue
        x = [int(r["n_train"]) for r in rows]
        y = [float(r["validation_rel_l2_mean"]) for r in rows]
        yerr = [float(r["validation_rel_l2_sd"]) for r in rows]
        ax.errorbar(x, y, yerr=yerr, marker="o", capsize=3, linewidth=1.4, label=family)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(SAMPLE_SIZES, labels=[str(n) for n in SAMPLE_SIZES])
    ax.set_xlabel("number of full-order training snapshots")
    ax.set_ylabel("validation global relative L2 error")
    ax.set_title("Regression comparison on a shared POD basis")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_final_errors(
    S_test: np.ndarray,
    predictions: dict[str, np.ndarray],
    field_shape: tuple[int, int],
    out_path: Path,
) -> None:
    families = list(predictions)
    ncols = 2
    nrows = int(math.ceil(len(families) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.5 * nrows), squeeze=False)
    for ax, family in zip(axes.ravel(), families):
        error = predictions[family] - S_test
        mean_abs = np.mean(np.abs(error), axis=0).reshape(field_shape)
        im = ax.imshow(mean_abs, origin="lower", aspect="auto")
        ax.set_title(f"{family}: mean absolute pressure error")
        ax.set_xlabel("x cell index")
        ax.set_ylabel("y cell index")
        fig.colorbar(im, ax=ax, shrink=0.82)
    for ax in axes.ravel()[len(families):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_test_parity(
    S_test: np.ndarray,
    predictions: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    families = list(predictions)
    ncols = 2
    nrows = int(math.ceil(len(families) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.5 * nrows), squeeze=False)
    stride = max(1, S_test.size // 5000)
    truth = S_test.ravel()[::stride]
    for ax, family in zip(axes.ravel(), families):
        pred = predictions[family].ravel()[::stride]
        ax.scatter(truth, pred, s=3, alpha=0.25)
        lo = float(min(np.min(truth), np.min(pred)))
        hi = float(max(np.max(truth), np.max(pred)))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_title(family)
        ax.set_xlabel("full-order pressure")
        ax.set_ylabel("surrogate pressure")
        ax.grid(True, alpha=0.25)
    for ax in axes.ravel()[len(families):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_run_summary(
    summary_rows: list[dict[str, Any]],
    final_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    lines = [
        "EXPERIMENT A — POD REGRESSION COMPARISON",
        "========================================",
        "",
        f"Parameter bounds: {dict(zip(PARAMETER_NAMES, zip(LOW.tolist(), HIGH.tolist())))}",
        f"Pressure input features: {PRESSURE_INPUT_NAMES}",
        f"Mesh: {NX} x {NY}; POD energy tolerance: {POD_TOL}",
        f"Training sizes: {SAMPLE_SIZES}; repeats: {N_REPEATS}; final common N: {FINAL_N}",
        "",
        "Validation-selected candidate at each N:",
    ]
    for row in sorted(summary_rows, key=lambda r: (r["model_family"], r["n_train"])):
        lines.append(
            f"  {row['model_family']:22s} N={int(row['n_train']):4d} "
            f"val={row['validation_rel_l2_mean']:.6e} "
            f"SD={row['validation_rel_l2_sd']:.3e} "
            f"config={row['candidate_id']}"
        )
    lines += ["", f"Final held-out test results (all models share N={FINAL_N} and one POD basis):"]
    for row in sorted(final_rows, key=lambda r: r["relative_l2_global"]):
        lines.append(
            f"  {row['model_family']:22s} field rel-L2={row['relative_l2_global']:.6e}; "
            f"regression-only rel-L2={row['regression_rel_l2_vs_projection']:.6e}; "
            f"POD truncation rel-L2={row['pod_truncation_rel_l2']:.6e}; "
            f"decomposition-check={row['error_decomposition_identity_relative_error']:.2e}; "
            f"flux rel-L2={row['flux_relative_l2']:.6e}; "
            f"fit={row['regressor_fit_seconds']:.3f}s; "
            f"predict={row['prediction_ms_per_case_including_POD_reconstruction']:.3f}ms/case; "
            f"flux-post={row['flux_postprocess_seconds_batch']:.3f}s"
        )
    lines += [
        "",
        "Interpretation notes:",
        "  - The POD basis is fitted from training snapshots only.",
        "  - Regressors within a training run receive the exact same POD basis and coefficients.",
        "  - Validation data select hyperparameters; the final test data are not used for selection.",
        "  - The final test comparison uses one common training set and one common POD basis.",
        "  - Pressure is structurally invariant to logk_mean for the supplied PDE and BCs.",
        "  - The pressure-active inputs are sampled jointly by a 2D LHS; logk_mean is sampled independently for flux.",
        "  - The 0--180 degree angle interval is treated as bounded and non-periodic; endpoint fields are checked.",
        "  - Flux uses all three parameters; predicted flux is post-processed from predicted pressure.",
        "  - B-splines are tensor-product cubic B-spline regression on scattered data, not exact interpolation.",
        "  - ThinPlateSpline is an RBFInterpolator thin-plate spline; it is distinct from the tensor B-spline model.",
        "  - GP interval coverage is measured in POD-coefficient space, not pointwise field space.",
        "  - These results are conditional on the solver, mesh, parameter bounds and boundary conditions.",
        "  - This experiment does not establish mesh independence; use your separate solver verification.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# 8. MAIN
# =============================================================================


def main() -> None:
    validate_configuration()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    config = {
        "LOW": LOW.tolist(),
        "HIGH": HIGH.tolist(),
        "parameter_names": PARAMETER_NAMES,
        "pressure_input_columns": list(PRESSURE_INPUT_COLUMNS),
        "pressure_input_names": PRESSURE_INPUT_NAMES,
        "angle_domain_interpretation": "bounded_nonperiodic_interval",
        "NX": NX,
        "NY": NY,
        "P_LEFT": P_LEFT,
        "P_RIGHT": P_RIGHT,
        "POD_TOL": POD_TOL,
        "SAMPLE_SIZES": SAMPLE_SIZES,
        "N_REPEATS": N_REPEATS,
        "FINAL_N": FINAL_N,
        "N_VALIDATION": N_VALIDATION,
        "N_TEST": N_TEST,
        "GPR_ALPHA": GPR_ALPHA,
        "GPR_RESTARTS": GPR_RESTARTS,
        "ANN_MAX_ITER": ANN_MAX_ITER,
        "MASTER_SEED": MASTER_SEED,
        "VALIDATION_SEED": VALIDATION_SEED,
        "TEST_SEED": TEST_SEED,
        "FINAL_TRAIN_SEED": FINAL_TRAIN_SEED,
    }
    (OUTPUT_DIR / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("=" * 78)
    print("EXPERIMENT A — REGRESSION COMPARISON ON A SHARED POD BASIS")
    print("=" * 78)
    print(f"Parameter bounds: {dict(zip(PARAMETER_NAMES, zip(LOW, HIGH)))}")
    print(f"Pressure regressors use: {PRESSURE_INPUT_NAMES}")
    print(f"Grid: {NX} x {NY}; N values: {SAMPLE_SIZES}; repeats: {N_REPEATS}")
    print(f"Validation cases: {N_VALIDATION}; final test cases: {N_TEST}; final common N: {FINAL_N}")
    if PRESSURE_INPUT_COLUMNS == (1, 2):
        print("NOTE: logk_mean is excluded from pressure-regression inputs because it is a global k scale.")
    print("NOTE: the angle range is treated as bounded and non-periodic; 0 and 180 degrees are distinct.")

    print("\n[setup] checking parameter invariances and angle endpoints")
    parameter_checks = verify_parameter_structure()
    (OUTPUT_DIR / "solver_parameter_checks.json").write_text(
        json.dumps(parameter_checks, indent=2), encoding="utf-8"
    )
    for key, value in parameter_checks.items():
        print(f"  {key}: {value:.6e}")

    # Independent validation and final test data; neither contributes to POD fitting.
    print("\n[setup] generating independent validation and final test sets")
    U_validation = make_lhs(N_VALIDATION, VALIDATION_SEED)
    S_validation, Q_validation, field_shape = solve_many(U_validation)
    U_test = make_lhs(N_TEST, TEST_SEED)
    S_test, Q_test, _ = solve_many(U_test)

    # Hyperparameter/model comparison using validation data only.
    started = time.perf_counter()
    validation_records = run_validation_experiment(U_validation, S_validation)
    validation_summary = summarize_validation(validation_records)
    write_csv(OUTPUT_DIR / "validation_records.csv", validation_records)
    write_csv(OUTPUT_DIR / "validation_best_by_family_and_N.csv", validation_summary)
    plot_validation_curves(validation_summary, OUTPUT_DIR / "validation_error_vs_samples.png")
    selected = select_final_candidates(validation_summary)

    expected_families = {family for family, _ in build_candidates()}
    missing_families = sorted(expected_families - set(selected))
    if missing_families:
        raise RuntimeError(
            "At least one regression family has no candidate successful in every "
            f"validation repetition at FINAL_N: {missing_families}. Inspect validation_records.csv."
        )

    print("\n[selection] validation-selected candidate for the common final training size")
    for family, row in selected.items():
        print(
            f"  {family:22s} config={row['candidate_id']} "
            f"validation={row['validation_rel_l2_mean']:.5e}"
        )

    # All model families now use one fresh final training design and one POD basis.
    final_rows, predictions, final_data = run_final_test(
        selected, U_test, S_test, Q_test, field_shape
    )
    write_csv(OUTPUT_DIR / "final_heldout_test_results.csv", final_rows)
    write_csv(OUTPUT_DIR / "final_test_case_errors.csv", final_data["test_case_rows"])
    plot_final_errors(S_test, predictions, field_shape, OUTPUT_DIR / "final_spatial_error_maps.png")
    plot_test_parity(S_test, predictions, OUTPUT_DIR / "final_test_parity.png")
    save_run_summary(validation_summary, final_rows, OUTPUT_DIR / "summary.txt")

    save_arrays: dict[str, Any] = {
        "U_validation": U_validation,
        "S_validation": S_validation,
        "Q_validation": Q_validation,
        "U_test": U_test,
        "S_test": S_test,
        "Q_test": Q_test,
        "U_final": final_data["U_final"],
        "S_final": final_data["S_final"],
        "Q_final": final_data["Q_final"],
        "pod_mean_field": final_data["pod"]["mean_field"],
        "pod_phi": final_data["pod"]["phi"],
        "S_test_projected": final_data["S_test_projected"],
        "validation_records_json": np.asarray(json.dumps(validation_records)),
        "validation_summary_json": np.asarray(json.dumps(validation_summary)),
        "final_test_rows_json": np.asarray(json.dumps(final_rows)),
        "field_shape": np.asarray(field_shape),
        "solver_parameter_checks_json": np.asarray(json.dumps(parameter_checks)),
    }
    for family, pred in predictions.items():
        safe_name = family.replace("-", "_").replace(".", "p")
        save_arrays[f"prediction_{safe_name}"] = pred
    np.savez_compressed(OUTPUT_DIR / "experiment_a_data.npz", **save_arrays)

    elapsed = time.perf_counter() - started
    print("\n" + "=" * 78)
    print("FINAL HELD-OUT TEST RESULTS")
    print("=" * 78)
    for row in sorted(final_rows, key=lambda r: r["relative_l2_global"]):
        print(
            f"{row['model_family']:22s} | field rel-L2={row['relative_l2_global']:.6e} "
            f"| flux rel-L2={row['flux_relative_l2']:.6e} "
            f"| fit={row['regressor_fit_seconds']:.2f}s "
            f"| predict={row['prediction_ms_per_case_including_POD_reconstruction']:.3f}ms/case"
        )
    print(f"\nValidation + final modelling elapsed: {elapsed / 60:.1f} min")
    print(f"All results saved in: {OUTPUT_DIR.resolve()}")
    print("Read summary.txt and final_heldout_test_results.csv before interpreting the ranking.")


if __name__ == "__main__":
    main()


"""Controlled POD-rank sensitivity study for the Darcy pressure surrogate.

Design:
- Reuses the same solver, parameter bounds, mesh, and sampling conventions as
  experiment_a.py.
- Uses one fixed 256-case training design, one fixed validation design, and one
  fixed untouched test design across every POD rank.
- Fits each POD basis using training snapshots only.
- Holds the regression family and kernel fixed to the RBF-GPR selected by
  Experiment A; GPR hyperparameters are fitted from training data only.
- Evaluates pressure error, POD truncation error, regression-only error, and
  flux error separately.

Run from this directory:
    python pod_rank_sensitivity.py

This is a follow-up sensitivity experiment, not a replacement for Experiment A.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import experiment_a as exp

# Predeclared ranks. The final value requests the maximum numerical rank of the
# centred training snapshot matrix (normally 255 for 256 snapshots).
POD_RANKS = [8, 16, 24, 32, 48, 64, 96, 128, 192, 255]
OUTPUT_DIR = Path("pod_rank_sensitivity_results")
GPR_CONFIG = {"kernel_name": "RBF", "nu": None}


def fit_rank_limited_pod(snapshots: np.ndarray, rank: int) -> dict[str, Any]:
    """Fit a training-only centred POD basis with exactly `rank` modes."""
    started = time.perf_counter()
    mean_field = np.mean(snapshots, axis=0)
    centered = snapshots - mean_field
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    if singular_values.size == 0 or singular_values[0] <= np.finfo(float).eps:
        raise RuntimeError("Training snapshots have no numerically meaningful variation.")
    tolerance = singular_values[0] * max(centered.shape) * np.finfo(float).eps
    numerical_rank = int(np.count_nonzero(singular_values > tolerance))
    if rank < 1 or rank > numerical_rank:
        raise ValueError(f"Requested rank {rank}; numerical rank is {numerical_rank}.")

    energy = singular_values**2
    total_energy = float(np.sum(energy))
    phi = vt[:rank].T.copy()
    coefficients = centered @ phi
    captured = float(np.sum(energy[:rank]) / total_energy)
    return {
        "mean_field": mean_field,
        "phi": phi,
        "coefficients": coefficients,
        "rank": rank,
        "captured_energy": captured,
        "numerical_rank": numerical_rank,
        "singular_values": singular_values,
        "pod_fit_seconds": time.perf_counter() - started,
    }


def decomposition_error(
    truth: np.ndarray, projection: np.ndarray, prediction: np.ndarray
) -> tuple[float, float, float]:
    """Return truncation, regression-only, and identity-check errors."""
    trunc_sq = float(np.linalg.norm(truth - projection) ** 2)
    regression_sq = float(np.linalg.norm(projection - prediction) ** 2)
    total_sq = float(np.linalg.norm(truth - prediction) ** 2)
    identity = abs(total_sq - trunc_sq - regression_sq) / max(
        total_sq, np.finfo(float).tiny
    )
    return (
        exp.relative_l2(projection, truth),
        exp.relative_l2(prediction, projection),
        identity,
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    exp.validate_configuration()

    # These are deliberately the same deterministic designs used by the final
    # comparison in Experiment A. No data are regenerated between ranks.
    U_train = exp.make_lhs(exp.FINAL_N, exp.FINAL_TRAIN_SEED)
    U_validation = exp.make_lhs(exp.N_VALIDATION, exp.VALIDATION_SEED)
    U_test = exp.make_lhs(exp.N_TEST, exp.TEST_SEED)

    print("[data] solving fixed training, validation, and test designs")
    S_train, _, field_shape = exp.solve_many(U_train)
    S_validation, _, _ = exp.solve_many(U_validation)
    S_test, Q_test, _ = exp.solve_many(U_test)

    # Determine the actual numerical rank before validating the requested list.
    centered = S_train - np.mean(S_train, axis=0)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    numerical_tolerance = singular_values[0] * max(centered.shape) * np.finfo(float).eps
    maximum_rank = int(np.count_nonzero(singular_values > numerical_tolerance))
    ranks = sorted(set(POD_RANKS))
    if any(rank > maximum_rank for rank in ranks):
        raise ValueError(
            f"POD_RANKS requests a rank above the numerical rank {maximum_rank}: {ranks}"
        )

    X_train = U_train[:, exp.PRESSURE_INPUT_COLUMNS]
    X_validation = U_validation[:, exp.PRESSURE_INPUT_COLUMNS]
    X_test = U_test[:, exp.PRESSURE_INPUT_COLUMNS]
    rows: list[dict[str, Any]] = []

    print(f"[design] N_train={len(U_train)}, N_validation={len(U_validation)}, "
          f"N_test={len(U_test)}, maximum numerical POD rank={maximum_rank}")
    print(f"[design] fixed regressor: RBF-GPR; ranks={ranks}")

    for rank in ranks:
        print(f"\n[rank {rank}] fitting POD basis and {rank} GPR coefficient models")
        pod = fit_rank_limited_pod(S_train, rank)
        C_validation, S_validation_projection = exp.project_fields(S_validation, pod)
        C_test, S_test_projection = exp.project_fields(S_test, pod)

        fit_started = time.perf_counter()
        predictor, gpr_fit_seconds, metadata = exp.fit_candidate(
            "GPR", GPR_CONFIG, X_train, pod["coefficients"],
            seed=exp.FINAL_TRAIN_SEED + 900_000 + rank,
        )
        C_validation_prediction = predictor(X_validation)
        S_validation_prediction = exp.reconstruct_fields(C_validation_prediction, pod)
        C_test_prediction = predictor(X_test)
        S_test_prediction = exp.reconstruct_fields(C_test_prediction, pod)
        prediction_seconds = time.perf_counter() - fit_started - gpr_fit_seconds

        validation_total = exp.field_metrics(S_validation_prediction, S_validation)
        validation_trunc, validation_regression, validation_identity = decomposition_error(
            S_validation, S_validation_projection, S_validation_prediction
        )
        test_total = exp.field_metrics(S_test_prediction, S_test)
        test_trunc, test_regression, test_identity = decomposition_error(
            S_test, S_test_projection, S_test_prediction
        )

        flux_started = time.perf_counter()
        Q_prediction = exp.predict_fluxes(S_test_prediction, U_test, field_shape)
        flux_seconds = time.perf_counter() - flux_started
        flux_scores = exp.flux_metrics(Q_prediction, Q_test)

        row = {
            "pod_rank": rank,
            "pod_numerical_rank": maximum_rank,
            "pod_captured_energy": pod["captured_energy"],
            "pod_fit_seconds": pod["pod_fit_seconds"],
            "gpr_kernel": "RBF",
            "n_gpr_coefficient_models": metadata["n_gp_models"],
            "gpr_fit_seconds": gpr_fit_seconds,
            "validation_prediction_seconds": "",
            "test_prediction_seconds": prediction_seconds,
            "test_prediction_ms_per_case": 1000.0 * prediction_seconds / len(U_test),
            "flux_postprocess_seconds": flux_seconds,
            "validation_field_rel_l2": validation_total["relative_l2_global"],
            "validation_pod_truncation_rel_l2": validation_trunc,
            "validation_regression_rel_l2_vs_projection": validation_regression,
            "validation_decomposition_identity_error": validation_identity,
            "test_field_rel_l2": test_total["relative_l2_global"],
            "test_field_case_mean_rel_l2": test_total["relative_l2_case_mean"],
            "test_field_case_max_rel_l2": test_total["relative_l2_case_max"],
            "test_pod_truncation_rel_l2": test_trunc,
            "test_regression_rel_l2_vs_projection": test_regression,
            "test_decomposition_identity_error": test_identity,
            **flux_scores,
        }
        rows.append(row)
        print(
            f"  energy={pod['captured_energy']:.8f} "
            f"test field={row['test_field_rel_l2']:.5e} "
            f"POD={test_trunc:.5e} regression={test_regression:.5e} "
            f"flux={flux_scores['flux_relative_l2']:.5e} "
            f"GPR fit={gpr_fit_seconds:.1f}s"
        )

    exp.write_csv(OUTPUT_DIR / "pod_rank_sensitivity.csv", rows)
    config = {
        "pod_ranks": ranks,
        "maximum_numerical_rank": maximum_rank,
        "training_size": len(U_train),
        "validation_size": len(U_validation),
        "test_size": len(U_test),
        "training_seed": exp.FINAL_TRAIN_SEED,
        "validation_seed": exp.VALIDATION_SEED,
        "test_seed": exp.TEST_SEED,
        "parameter_bounds": {name: [float(lo), float(hi)] for name, lo, hi in
                             zip(exp.PARAMETER_NAMES, exp.LOW, exp.HIGH)},
        "mesh": [exp.NX, exp.NY],
        "pressure_inputs": exp.PRESSURE_INPUT_NAMES,
        "regressor": "GPR with fixed RBF kernel family; hyperparameters fitted on training data",
        "selection_note": "No kernel/rank selection uses the held-out test set. The RBF family was selected in Experiment A using validation data at rank 32 and held fixed here.",
    }
    (OUTPUT_DIR / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    # Plot field-error decomposition and flux error against retained rank.
    x = np.asarray([r["pod_rank"] for r in rows])
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(x, [r["test_field_rel_l2"] for r in rows], "o-", label="Total pressure error")
    ax.plot(x, [r["test_pod_truncation_rel_l2"] for r in rows], "s--", label="POD truncation")
    ax.plot(x, [r["test_regression_rel_l2_vs_projection"] for r in rows], "^--", label="Regression vs POD projection")
    ax.set_yscale("log")
    ax.set_xlabel("POD rank")
    ax.set_ylabel("Relative L2 error")
    ax.set_title("Held-out pressure error decomposition vs POD rank")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "pressure_error_vs_pod_rank.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(x, [r["flux_relative_l2"] for r in rows], "o-", label="Flux relative L2 error")
    ax.set_yscale("log")
    ax.set_xlabel("POD rank")
    ax.set_ylabel("Flux relative L2 error")
    ax.set_title("Held-out flux error vs POD rank")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "flux_error_vs_pod_rank.png", dpi=180)
    plt.close(fig)

    summary_lines = [
        "POD-RANK SENSITIVITY — FIXED RBF-GPR",
        "====================================",
        f"Mesh: {exp.NX} x {exp.NY}",
        f"Training / validation / test: {len(U_train)} / {len(U_validation)} / {len(U_test)}",
        f"Numerical rank of centred training snapshots: {maximum_rank}",
        "Same training, validation and test designs are reused at every rank.",
        "POD basis is fitted on training snapshots only.",
        "RBF-GPR family is fixed; GP hyperparameters are fitted using training data only.",
        "Validation and test sets are not used to fit the POD basis or GP models.",
        "The held-out test set is not used to select a rank or kernel.",
        "",
        "rank | captured energy | test pressure | POD truncation | regression | test flux",
    ]
    for r in rows:
        summary_lines.append(
            f"{r['pod_rank']:4d} | {r['pod_captured_energy']:.8f} | "
            f"{r['test_field_rel_l2']:.6e} | {r['test_pod_truncation_rel_l2']:.6e} | "
            f"{r['test_regression_rel_l2_vs_projection']:.6e} | {r['flux_relative_l2']:.6e}"
        )
    (OUTPUT_DIR / "summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"\n[complete] results saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()



"""Reproducible comparison of sampling strategies and surrogate models.

Study design
------------
1. Generate independent validation and final test sets with the full Darcy solver.
2. Compare random, Latin-hypercube, Sobol, and uncertainty-driven adaptive sampling.
3. Compare POD + GPR against a direct multi-output neural network.
4. Repeat the training experiment for several independent seeds.
5. Select one configuration per model family using validation error only.
6. Train fresh final models and evaluate them once on the untouched test set.
7. Run Sobol sensitivity analysis on the final POD + GPR surrogate.

Expected project layout
-----------------------
    project_folder/
        corrected_surrogate_study.py
        darcy.py

The solver must expose:
    p, ..., ..., ... = solve_darcy(params=(logk_mean, logk_amp, angle_deg))

The returned pressure field may be any fixed-size array; it is flattened here.

IMPORTANT
---------
This script improves the experimental design and implementation. It does not
validate the mathematical correctness of darcy.py, its mesh, constitutive law,
or boundary conditions. Those still require a separate solver audit.
"""

from __future__ import annotations

import csv
import json
import math
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

try:
    from SALib.sample import sobol as sobol_sample
    from SALib.analyze import sobol as sobol_analyze
except ImportError as exc:
    raise ImportError(
        "SALib is required for the Sobol sensitivity analysis. Install it with: "
        "python -m pip install SALib"
    ) from exc

from darcy import solve_darcy


# =============================================================================
# 1. USER CONFIGURATION
# =============================================================================

# These bounds and names are copied from the supplied Week 1 script.
# Confirm that they are physically appropriate for your Darcy model.
LOW = np.array([-1.0, 0.2, 0.0], dtype=float)
HIGH = np.array([1.0, 1.5, 180.0], dtype=float)
PARAMETER_NAMES = ["logk_mean", "logk_amp", "logk_angle"]
D = len(LOW)

# POD truncation: retain enough modes to capture at least 1 - POD_TOL
# of the snapshot fluctuation energy.
POD_TOL = 1e-4

# Training sizes are powers of two for a balanced Sobol design.
SAMPLE_SIZES = [16, 32, 64, 128, 256]
N_MAX = max(SAMPLE_SIZES)

# Three repetitions are a useful initial study. For stronger final evidence,
# increase this to 5-10 if the full-order solver is affordable.
N_REPEATS = 3

# Independent full-order evaluation sets. These are generated only once.
N_VALIDATION = 128
N_TEST = 256

# Adaptive design settings.
ADAPTIVE_INITIAL_N = min(SAMPLE_SIZES)
ADAPTIVE_BATCH_SIZE = 8
ADAPTIVE_CANDIDATE_POOL = 2000
ADAPTIVE_MIN_DISTANCE = 0.015  # Euclidean distance in normalized [0, 1]^D space
ADAPTIVE_FIXED_LENGTH_SCALE = 0.3

# GPR settings for the final/training comparisons.
GPR_RESTARTS = 1
GPR_ALPHA = 1e-8
GPR_LENGTH_SCALE_BOUNDS = (1e-2, 1e6)

# Direct NN baseline settings.
NN_HIDDEN_LAYERS = (256, 256)
NN_MAX_ITER = 3000
NN_ALPHA = 1e-4
NN_LEARNING_RATE = 1e-3
NN_EARLY_STOPPING = True

# Sobol sensitivity analysis settings.
SOBOL_BASE_N = 4096
SOBOL_CONVERGENCE_N = [256, 512, 1024, 2048, 4096]
SOBOL_SEED = 4107
SOBOL_BOOTSTRAP_SEED = 4108
SOBOL_NUM_RESAMPLES = 200

MASTER_SEED = 20261110
VALIDATION_SEED = 11001
TEST_SEED = 22002
FINAL_TRAIN_SEED = 33003

OUTPUT_DIR = Path("corrected_surrogate_results")


# =============================================================================
# 2. VALIDATION AND SMALL UTILITIES
# =============================================================================


def validate_configuration() -> None:
    if LOW.shape != HIGH.shape or LOW.ndim != 1:
        raise ValueError("LOW and HIGH must be one-dimensional arrays of equal length.")
    if len(LOW) != D:
        raise ValueError("Parameter dimension D does not match LOW/HIGH.")
    if np.any(HIGH <= LOW):
        raise ValueError("Every upper parameter bound must exceed its lower bound.")
    if not (0.0 < POD_TOL < 1.0):
        raise ValueError("POD_TOL must lie between 0 and 1.")
    if sorted(SAMPLE_SIZES) != SAMPLE_SIZES:
        raise ValueError("SAMPLE_SIZES must be sorted in ascending order.")
    if SAMPLE_SIZES[0] < 2:
        raise ValueError("The smallest training size must be at least 2.")
    if any(n & (n - 1) for n in SAMPLE_SIZES):
        raise ValueError("All SAMPLE_SIZES must be powers of two for this Sobol design.")
    if any(n & (n - 1) for n in SOBOL_CONVERGENCE_N):
        raise ValueError("All SOBOL_CONVERGENCE_N values must be powers of two.")
    if SOBOL_BASE_N not in SOBOL_CONVERGENCE_N:
        raise ValueError("SOBOL_BASE_N must be included in SOBOL_CONVERGENCE_N.")
    if max(SOBOL_CONVERGENCE_N) > SOBOL_BASE_N:
        raise ValueError("SOBOL_CONVERGENCE_N cannot exceed SOBOL_BASE_N.")
    if ADAPTIVE_INITIAL_N > N_MAX:
        raise ValueError("ADAPTIVE_INITIAL_N cannot exceed N_MAX.")
    if N_REPEATS < 2:
        warnings.warn(
            "N_REPEATS < 2 gives no meaningful estimate of between-run variability.",
            RuntimeWarning,
        )


def to_params(U: np.ndarray) -> np.ndarray:
    """Map normalized inputs in [0, 1]^D to physical parameter values."""
    U = np.asarray(U, dtype=float)
    return LOW + U * (HIGH - LOW)


def make_lhs(n: int, seed: int) -> np.ndarray:
    return qmc.LatinHypercube(d=D, seed=seed).random(n)


def make_uniform_random(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random((n, D))


def make_sobol_design(n: int, seed: int) -> np.ndarray:
    """Generate a scrambled Sobol design; n must be a power of two."""
    if n & (n - 1):
        raise ValueError(f"Sobol sample size must be a power of two; received {n}.")
    m = int(round(math.log2(n)))
    engine = qmc.Sobol(d=D, scramble=True, seed=seed)
    return engine.random_base2(m=m)


def solve_many(U: np.ndarray) -> np.ndarray:
    """Run the full-order model for each normalized parameter vector."""
    U = np.asarray(U, dtype=float)
    if U.ndim != 2 or U.shape[1] != D:
        raise ValueError(f"U must have shape (n, {D}); received {U.shape}.")

    snapshots: List[np.ndarray] = []
    expected_shape = None
    for i, u in enumerate(U):
        physical_params = tuple(float(x) for x in to_params(u))
        result = solve_darcy(params=physical_params)
        if not isinstance(result, (tuple, list)) or len(result) < 1:
            raise TypeError(
                "solve_darcy must return a tuple/list whose first item is the pressure field."
            )
        pressure = np.asarray(result[0], dtype=float).ravel()
        if pressure.size == 0 or not np.all(np.isfinite(pressure)):
            raise ValueError(f"Non-finite or empty pressure field at sample {i}.")
        if expected_shape is None:
            expected_shape = pressure.shape
        elif pressure.shape != expected_shape:
            raise ValueError(
                "The solver returned pressure fields with inconsistent sizes: "
                f"expected {expected_shape}, received {pressure.shape} at sample {i}."
            )
        snapshots.append(pressure)

    return np.vstack(snapshots)


def error_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """Return global and per-case relative L2 errors."""
    pred = np.asarray(pred, dtype=float)
    truth = np.asarray(truth, dtype=float)
    if pred.shape != truth.shape:
        raise ValueError(f"Prediction shape {pred.shape} != truth shape {truth.shape}.")

    tiny = np.finfo(float).tiny
    global_rel = float(np.linalg.norm(pred - truth) / max(np.linalg.norm(truth), tiny))
    case_num = np.linalg.norm(pred - truth, axis=1)
    case_den = np.maximum(np.linalg.norm(truth, axis=1), tiny)
    case_rel = case_num / case_den
    return {
        "relative_l2_global": global_rel,
        "relative_l2_case_mean": float(np.mean(case_rel)),
        "relative_l2_case_median": float(np.median(case_rel)),
        "relative_l2_case_max": float(np.max(case_rel)),
    }


def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# =============================================================================
# 3. POD + GPR SURROGATE
# =============================================================================


def fit_gpr(X: np.ndarray, y: np.ndarray, fixed_hp: bool = False):
    """Fit one scalar GPR model to one POD coefficient."""
    if fixed_hp:
        kernel = ConstantKernel(1.0, constant_value_bounds="fixed") * RBF(
            length_scale=ADAPTIVE_FIXED_LENGTH_SCALE,
            length_scale_bounds="fixed",
        )
        gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=GPR_ALPHA,
            optimizer=None,
            normalize_y=True,
        )
    else:
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
            length_scale=np.ones(X.shape[1]),
            length_scale_bounds=GPR_LENGTH_SCALE_BOUNDS,
        )
        gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=GPR_ALPHA,
            n_restarts_optimizer=GPR_RESTARTS,
            normalize_y=True,
            random_state=MASTER_SEED,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(X, y)
    return gp


def fit_pod_gpr(
    U: np.ndarray,
    S: np.ndarray,
    fixed_hp: bool = False,
) -> Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray], int]:
    """Fit POD basis + independent GPR models for the POD coefficients.

    Returns
    -------
    predict:
        Maps normalized parameters to reconstructed pressure fields.
    integrated_std:
        Approximate integrated posterior standard deviation in field space.
        Because the POD basis is orthonormal and coefficient GPs are treated
        as independent, this is sqrt(sum_k std_k**2).
    rank:
        Number of retained POD modes.
    """
    U = np.asarray(U, dtype=float)
    S = np.asarray(S, dtype=float)
    if U.ndim != 2 or U.shape[1] != D:
        raise ValueError(f"U must have shape (n, {D}).")
    if S.ndim != 2 or S.shape[0] != U.shape[0]:
        raise ValueError("S must be a 2D snapshot matrix with one row per input sample.")

    mean_field = S.mean(axis=0)
    centered = S - mean_field
    _, singular_values, Vt = np.linalg.svd(centered, full_matrices=False)
    total_energy = float(np.sum(singular_values ** 2))

    if total_energy <= np.finfo(float).eps:
        def predict_constant(Uq: np.ndarray) -> np.ndarray:
            return np.repeat(mean_field[None, :], len(Uq), axis=0)

        def zero_uncertainty(Uq: np.ndarray) -> np.ndarray:
            return np.zeros(len(Uq), dtype=float)

        return predict_constant, zero_uncertainty, 0

    cumulative_energy = np.cumsum(singular_values ** 2) / total_energy
    rank = int(np.searchsorted(cumulative_energy, 1.0 - POD_TOL) + 1)
    rank = max(1, min(rank, Vt.shape[0]))

    phi = Vt[:rank].T  # (number of field degrees of freedom, rank)
    coefficients = centered @ phi
    gps = [fit_gpr(U, coefficients[:, k], fixed_hp=fixed_hp) for k in range(rank)]

    def predict(Uq: np.ndarray) -> np.ndarray:
        Uq = np.asarray(Uq, dtype=float)
        coefficient_means = np.column_stack([gp.predict(Uq) for gp in gps])
        return mean_field + coefficient_means @ phi.T

    def integrated_std(Uq: np.ndarray) -> np.ndarray:
        Uq = np.asarray(Uq, dtype=float)
        coefficient_stds = np.column_stack(
            [gp.predict(Uq, return_std=True)[1] for gp in gps]
        )
        # Correct integrated variance for an orthonormal POD basis.
        # Do not project standard deviations and then square the projection:
        # that introduces spurious cross terms.
        return np.sqrt(np.sum(coefficient_stds ** 2, axis=1))

    return predict, integrated_std, rank


# =============================================================================
# 4. DIRECT NEURAL NETWORK BASELINE
# =============================================================================


def fit_direct_nn(U: np.ndarray, S: np.ndarray, seed: int) -> Callable[[np.ndarray], np.ndarray]:
    """Fit a direct parameter-to-full-pressure-field MLP."""
    U = np.asarray(U, dtype=float)
    S = np.asarray(S, dtype=float)

    input_scaler = StandardScaler().fit(U)
    output_mean = S.mean(axis=0)
    output_std = S.std(axis=0)
    # Avoid division by almost-zero values for constant/near-constant DOFs.
    output_std = np.where(output_std < 1e-12, 1.0, output_std)
    S_scaled = (S - output_mean) / output_std

    nn = MLPRegressor(
        hidden_layer_sizes=NN_HIDDEN_LAYERS,
        activation="tanh",
        solver="adam",
        alpha=NN_ALPHA,
        learning_rate_init=NN_LEARNING_RATE,
        max_iter=NN_MAX_ITER,
        early_stopping=NN_EARLY_STOPPING,
        validation_fraction=0.15,
        n_iter_no_change=60,
        tol=1e-5,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        nn.fit(input_scaler.transform(U), S_scaled)

    def predict(Uq: np.ndarray) -> np.ndarray:
        Uq = np.asarray(Uq, dtype=float)
        return nn.predict(input_scaler.transform(Uq)) * output_std + output_mean

    return predict


# =============================================================================
# 5. SAMPLING DESIGNS
# =============================================================================


def make_design(strategy: str, n: int, seed: int) -> np.ndarray:
    if strategy == "random":
        return make_uniform_random(n, seed)
    if strategy == "LHS":
        return make_lhs(n, seed)
    if strategy == "Sobol":
        return make_sobol_design(n, seed)
    raise ValueError(f"Unknown non-adaptive sampling strategy: {strategy}")


def fit_adaptive_design(n_total: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build an uncertainty-driven adaptive design and retain its snapshots.

    The first ADAPTIVE_INITIAL_N points are an LHS design. The next points are
    selected in batches from a random candidate pool by maximizing the
    integrated POD-GPR posterior standard deviation. The acquisition model
    uses a fixed length scale to keep repeated refitting affordable.

    The batch is selected from one posterior update; it is therefore a
    batched, approximate adaptive strategy, not a globally optimal design.
    """
    if n_total < ADAPTIVE_INITIAL_N:
        raise ValueError("n_total is smaller than ADAPTIVE_INITIAL_N.")

    rng = np.random.default_rng(seed)
    U = make_lhs(ADAPTIVE_INITIAL_N, seed + 1)
    S = solve_many(U)

    while len(U) < n_total:
        _, uncertainty_fn, _ = fit_pod_gpr(U, S, fixed_hp=True)
        candidates = rng.random((ADAPTIVE_CANDIDATE_POOL, D))
        scores = uncertainty_fn(candidates)

        # Avoid choosing candidates that duplicate or nearly duplicate existing points.
        distance_to_existing = cdist(candidates, U).min(axis=1)
        scores[distance_to_existing < ADAPTIVE_MIN_DISTANCE] = -np.inf

        batch_count = min(ADAPTIVE_BATCH_SIZE, n_total - len(U))
        order = np.argsort(scores)[::-1]
        selected: List[np.ndarray] = []

        for idx in order:
            if not np.isfinite(scores[idx]):
                break
            candidate = candidates[idx]
            if selected:
                d_selected = np.linalg.norm(np.vstack(selected) - candidate, axis=1)
                if np.min(d_selected) < ADAPTIVE_MIN_DISTANCE:
                    continue
            selected.append(candidate)
            if len(selected) == batch_count:
                break

        # Defensive fallback in the unlikely event that filtering leaves too few candidates.
        if len(selected) < batch_count:
            for candidate in rng.random((batch_count - len(selected), D)):
                selected.append(candidate)

        U_new = np.vstack(selected)
        S_new = solve_many(U_new)
        U = np.vstack([U, U_new])
        S = np.vstack([S, S_new])

    return U, S


# =============================================================================
# 6. VALIDATION EXPERIMENT
# =============================================================================


def evaluate_one_configuration(
    strategy: str,
    U_train: np.ndarray,
    S_train: np.ndarray,
    U_validation: np.ndarray,
    S_validation: np.ndarray,
    repeat: int,
    n_train: int,
    seed: int,
) -> List[Dict]:
    rows: List[Dict] = []

    pod_predict, _, pod_rank = fit_pod_gpr(U_train, S_train, fixed_hp=False)
    pod_metrics = error_metrics(pod_predict(U_validation), S_validation)
    rows.append({
        "repeat": repeat,
        "strategy": strategy,
        "n_train": n_train,
        "model": "POD+GPR",
        "pod_rank": pod_rank,
        **pod_metrics,
    })

    nn_predict = fit_direct_nn(U_train, S_train, seed=seed)
    nn_metrics = error_metrics(nn_predict(U_validation), S_validation)
    rows.append({
        "repeat": repeat,
        "strategy": strategy,
        "n_train": n_train,
        "model": "direct_NN",
        "pod_rank": "",
        **nn_metrics,
    })
    return rows


def run_validation_experiment(
    U_validation: np.ndarray,
    S_validation: np.ndarray,
) -> List[Dict]:
    """Compare designs on validation data, never on the final test set."""
    records: List[Dict] = []
    strategies = ["random", "LHS", "Sobol", "adaptive"]

    expected_training_solves = 0
    started = time.time()

    for repeat in range(N_REPEATS):
        for strategy_idx, strategy in enumerate(strategies):
            seed = MASTER_SEED + repeat * 10000 + strategy_idx * 1000
            print(f"\n[validation] repeat={repeat + 1}/{N_REPEATS}, strategy={strategy}")

            if strategy == "adaptive":
                U_all, S_all = fit_adaptive_design(N_MAX, seed)
                expected_training_solves += N_MAX
                for n in SAMPLE_SIZES:
                    rows = evaluate_one_configuration(
                        strategy, U_all[:n], S_all[:n],
                        U_validation, S_validation, repeat, n, seed + n,
                    )
                    records.extend(rows)
                    print(
                        f"  N={n:3d} | POD+GPR={rows[0]['relative_l2_global']:.4e} "
                        f"| NN={rows[1]['relative_l2_global']:.4e}"
                    )

            elif strategy in ("random", "Sobol"):
                # One maximum design; prefixes give nested designs across budgets.
                U_all = make_design(strategy, N_MAX, seed)
                S_all = solve_many(U_all)
                expected_training_solves += N_MAX
                for n in SAMPLE_SIZES:
                    rows = evaluate_one_configuration(
                        strategy, U_all[:n], S_all[:n],
                        U_validation, S_validation, repeat, n, seed + n,
                    )
                    records.extend(rows)
                    print(
                        f"  N={n:3d} | POD+GPR={rows[0]['relative_l2_global']:.4e} "
                        f"| NN={rows[1]['relative_l2_global']:.4e}"
                    )

            elif strategy == "LHS":
                # A fresh LHS is generated at each size because a prefix of a
                # larger LHS is not generally an LHS design at the smaller size.
                for n in SAMPLE_SIZES:
                    U_train = make_lhs(n, seed + n)
                    S_train = solve_many(U_train)
                    expected_training_solves += n
                    rows = evaluate_one_configuration(
                        strategy, U_train, S_train,
                        U_validation, S_validation, repeat, n, seed + n + 1,
                    )
                    records.extend(rows)
                    print(
                        f"  N={n:3d} | POD+GPR={rows[0]['relative_l2_global']:.4e} "
                        f"| NN={rows[1]['relative_l2_global']:.4e}"
                    )

    elapsed = time.time() - started
    print(
        f"\nValidation experiment finished in {elapsed / 60:.1f} min. "
        f"Training full-order solves (counted from design generation): {expected_training_solves}."
    )
    return records


def summarize_validation(records: List[Dict]) -> List[Dict]:
    """Aggregate repetitions and return mean/std for each configuration."""
    keys = sorted({(r["model"], r["strategy"], int(r["n_train"])) for r in records})
    summary: List[Dict] = []
    for model, strategy, n_train in keys:
        selected = [
            r for r in records
            if r["model"] == model
            and r["strategy"] == strategy
            and int(r["n_train"]) == n_train
        ]
        values = np.array([r["relative_l2_global"] for r in selected], dtype=float)
        case_values = np.array([r["relative_l2_case_mean"] for r in selected], dtype=float)
        summary.append({
            "model": model,
            "strategy": strategy,
            "n_train": n_train,
            "n_repeats": len(selected),
            "validation_rel_l2_mean": float(np.mean(values)),
            "validation_rel_l2_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "validation_case_rel_l2_mean": float(np.mean(case_values)),
            "validation_case_rel_l2_std": (
                float(np.std(case_values, ddof=1)) if len(case_values) > 1 else 0.0
            ),
        })
    return summary


def select_best_configurations(summary: List[Dict]) -> Dict[str, Dict]:
    """Select one configuration per model family using validation means only."""
    best: Dict[str, Dict] = {}
    for model in sorted({row["model"] for row in summary}):
        candidates = [row for row in summary if row["model"] == model]
        # Tie-break toward fewer expensive full-order training solves.
        winner = min(
            candidates,
            key=lambda row: (row["validation_rel_l2_mean"], row["n_train"]),
        )
        best[model] = winner
    return best


# =============================================================================
# 7. FINAL TRAINING AND ONE-TIME TEST EVALUATION
# =============================================================================


def generate_final_training_data(strategy: str, n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if strategy == "adaptive":
        return fit_adaptive_design(n, seed)
    U = make_design(strategy, n, seed)
    return U, solve_many(U)


def train_and_test_selected_models(
    best_configs: Dict[str, Dict],
    U_test: np.ndarray,
    S_test: np.ndarray,
) -> Tuple[List[Dict], Dict[str, np.ndarray], Dict[str, Dict]]:
    """Freshly train selected configurations; evaluate only on held-out test data."""
    final_test_rows: List[Dict] = []
    predictions: Dict[str, np.ndarray] = {}
    final_models: Dict[str, Dict] = {}

    for model_idx, model_name in enumerate(["POD+GPR", "direct_NN"]):
        config = best_configs[model_name]
        strategy = str(config["strategy"])
        n_train = int(config["n_train"])
        seed = FINAL_TRAIN_SEED + model_idx * 10000

        print(
            f"\n[final] training {model_name}: strategy={strategy}, N={n_train} "
            "(selected using validation data)"
        )
        U_train, S_train = generate_final_training_data(strategy, n_train, seed)

        if model_name == "POD+GPR":
            predictor, _, pod_rank = fit_pod_gpr(U_train, S_train, fixed_hp=False)
            pred_test = predictor(U_test)
            final_models[model_name] = {
                "U_train": U_train,
                "S_train": S_train,
                "predict": predictor,
                "pod_rank": pod_rank,
                "strategy": strategy,
                "n_train": n_train,
            }
        else:
            predictor = fit_direct_nn(U_train, S_train, seed=seed)
            pred_test = predictor(U_test)
            final_models[model_name] = {
                "U_train": U_train,
                "S_train": S_train,
                "predict": predictor,
                "strategy": strategy,
                "n_train": n_train,
            }

        metrics = error_metrics(pred_test, S_test)
        predictions[model_name] = pred_test
        final_test_rows.append({
            "model": model_name,
            "strategy_selected_on_validation": strategy,
            "n_train_selected_on_validation": n_train,
            "validation_rel_l2_mean": float(config["validation_rel_l2_mean"]),
            "test_set_size": len(U_test),
            "pod_rank": final_models[model_name].get("pod_rank", ""),
            **metrics,
        })
        print(f"  untouched test relative L2 error: {metrics['relative_l2_global']:.6e}")

    return final_test_rows, predictions, final_models


# =============================================================================
# 8. SOBOL GLOBAL SENSITIVITY ANALYSIS
# =============================================================================


def run_sobol_analysis(predictor: Callable[[np.ndarray], np.ndarray]) -> Tuple[Dict, Dict[str, List[float]]]:
    """Sobol analysis of domain-averaged pressure using the final POD+GPR model.

    The three inputs are assumed independent and uniformly distributed over
    LOW/HIGH. The scalar quantity of interest (QoI) is the spatial mean pressure.
    """
    problem = {
        "num_vars": D,
        "names": PARAMETER_NAMES,
        "bounds": [[float(LOW[i]), float(HIGH[i])] for i in range(D)],
    }

    convergence: Dict[str, List[float]] = {
        "N": [],
        "S1": [],
        "ST": [],
        "S1_conf": [],
        "ST_conf": [],
    }
    final_si = None

    for n_base in SOBOL_CONVERGENCE_N:
        if n_base > SOBOL_BASE_N:
            raise ValueError("SOBOL_CONVERGENCE_N cannot exceed SOBOL_BASE_N.")

        # Reusing the same seed makes the scrambled low-discrepancy sequences
        # reproducible and gives nested base-sequence prefixes across powers of two.
        X_sa = sobol_sample.sample(
            problem,
            n_base,
            calc_second_order=False,
            scramble=True,
            seed=SOBOL_SEED,
        )
        U_sa = (X_sa - LOW) / (HIGH - LOW)
        predicted_fields = predictor(U_sa)
        qoi = predicted_fields.mean(axis=1)  # domain-averaged pressure

        if not np.all(np.isfinite(qoi)):
            raise ValueError("Non-finite QoI values encountered during Sobol analysis.")
        if np.var(qoi) <= np.finfo(float).eps:
            raise ValueError(
                "The domain-averaged pressure has nearly zero variance; Sobol indices "
                "are not identifiable for this QoI over the selected parameter ranges."
            )

        si = sobol_analyze.analyze(
            problem,
            qoi,
            calc_second_order=False,
            num_resamples=SOBOL_NUM_RESAMPLES,
            conf_level=0.95,
            print_to_console=False,
            seed=SOBOL_BOOTSTRAP_SEED,
        )

        convergence["N"].append(int(n_base))
        convergence["S1"].append(np.asarray(si["S1"], dtype=float).tolist())
        convergence["ST"].append(np.asarray(si["ST"], dtype=float).tolist())
        convergence["S1_conf"].append(np.asarray(si["S1_conf"], dtype=float).tolist())
        convergence["ST_conf"].append(np.asarray(si["ST_conf"], dtype=float).tolist())
        final_si = si
        print(
            f"[Sobol] base N={n_base:4d}, model evaluations={len(qoi):6d}, "
            f"S1={np.array2string(np.asarray(si['S1']), precision=4)}"
        )

    if final_si is None or SOBOL_BASE_N not in convergence["N"]:
        raise ValueError("The final Sobol base sample size must be included in the convergence list.")

    return {k: np.asarray(v) if k != "N" else np.asarray(v, dtype=int)
            for k, v in final_si.items() if isinstance(v, (list, np.ndarray))}, convergence


# =============================================================================
# 9. PLOTS AND OUTPUTS
# =============================================================================


def plot_validation_curves(summary: List[Dict], out_path: Path) -> None:
    strategies = ["random", "LHS", "Sobol", "adaptive"]
    styles = {
        "random": ("o-", "C0"),
        "LHS": ("s-", "C1"),
        "Sobol": ("^-", "C2"),
        "adaptive": ("D-", "C3"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, model in zip(axes, ["POD+GPR", "direct_NN"]):
        for strategy in strategies:
            rows = sorted(
                [r for r in summary if r["model"] == model and r["strategy"] == strategy],
                key=lambda r: r["n_train"],
            )
            if not rows:
                continue
            x = np.array([r["n_train"] for r in rows])
            y = np.array([r["validation_rel_l2_mean"] for r in rows])
            yerr = np.array([r["validation_rel_l2_std"] for r in rows])
            # Keep the lower error bar positive on the logarithmic y-axis.
            yerr_lower = np.minimum(yerr, 0.99 * y)
            yerr_plot = np.vstack([yerr_lower, yerr])
            ax.errorbar(
                x, y, yerr=yerr_plot, fmt=styles[strategy][0], color=styles[strategy][1],
                capsize=3, linewidth=1.5, markersize=5, label=strategy,
            )
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(SAMPLE_SIZES, labels=[str(n) for n in SAMPLE_SIZES])
        ax.set_xlabel("number of full-order training solves")
        ax.set_title(model)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("validation relative L2 error (mean ± SD)")
    fig.suptitle(f"Sampling strategy × surrogate model ({N_REPEATS} independent runs)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_final_parity(
    S_test: np.ndarray,
    predictions: Dict[str, np.ndarray],
    final_test_rows: List[Dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, model_name in zip(axes, ["POD+GPR", "direct_NN"]):
        pred = predictions[model_name]
        # Deterministic subsampling avoids plotting every field value for large meshes.
        x = S_test.ravel()[::8]
        y = pred.ravel()[::8]
        ax.scatter(x, y, s=4, alpha=0.3, edgecolors="none")
        lo = float(min(np.min(x), np.min(y)))
        hi = float(max(np.max(x), np.max(y)))
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        row = next(r for r in final_test_rows if r["model"] == model_name)
        ax.set_xlabel("full-order pressure")
        ax.set_title(
            f"{model_name}\nN={row['n_train_selected_on_validation']}, "
            f"test rel. L2={row['relative_l2_global']:.2e}"
        )
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("surrogate pressure")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_sobol_indices(si: Dict, out_path: Path) -> None:
    s1 = np.asarray(si["S1"], dtype=float)
    st = np.asarray(si["ST"], dtype=float)
    s1_conf = np.asarray(si["S1_conf"], dtype=float)
    st_conf = np.asarray(si["ST_conf"], dtype=float)
    x = np.arange(D)
    width = 0.36

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - width / 2, s1, width, yerr=s1_conf, capsize=3, label="first-order")
    ax.bar(x + width / 2, st, width, yerr=st_conf, capsize=3, label="total-order")
    ax.set_xticks(x, PARAMETER_NAMES)
    ax.set_ylabel("Sobol index (domain-averaged pressure)")
    ax.set_title(f"Sobol sensitivity ({SOBOL_BASE_N} base samples)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_sobol_convergence(convergence: Dict[str, List[float]], out_path: Path) -> None:
    n_values = np.asarray(convergence["N"], dtype=int)
    s1 = np.asarray(convergence["S1"], dtype=float)  # (n_sizes, D)
    s1_conf = np.asarray(convergence["S1_conf"], dtype=float)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for j, name in enumerate(PARAMETER_NAMES):
        ax.errorbar(
            n_values, s1[:, j], yerr=s1_conf[:, j], marker="o", capsize=3,
            linewidth=1.4, label=name,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(n_values, labels=[str(n) for n in n_values])
    ax.set_xlabel("Sobol base sample size")
    ax.set_ylabel("first-order Sobol index (± 95% bootstrap interval)")
    ax.set_title("Sobol estimate convergence on the final surrogate")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_worst_case_error(
    S_test: np.ndarray,
    pod_prediction: np.ndarray,
    out_path: Path,
    error_csv: Path,
) -> None:
    errors = pod_prediction - S_test
    per_case_max = np.max(np.abs(errors), axis=1)
    worst_idx = int(np.argmax(per_case_max))
    error_field = errors[worst_idx]

    # Plot a spatial map only when the returned field is a square grid.
    n_dof = error_field.size
    side = int(round(math.sqrt(n_dof)))
    if side * side == n_dof:
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(error_field.reshape(side, side), origin="lower", cmap="RdBu_r")
        ax.set_xlabel("grid x-index")
        ax.set_ylabel("grid y-index")
        ax.set_title(f"POD+GPR pressure error: worst test case {worst_idx}")
        fig.colorbar(im, ax=ax, label="surrogate − full-order pressure")
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
    else:
        print(
            f"[plot] Skipping spatial error map: {n_dof} DOFs is not a square grid. "
            "The solver's grid dimensions are not available in this script."
        )

    np.savetxt(error_csv, errors, delimiter=",")


def save_summary(
    best_configs: Dict[str, Dict],
    final_test_rows: List[Dict],
    si: Dict,
    output_path: Path,
) -> None:
    lines = [
        "CORRECTED SURROGATE STUDY SUMMARY",
        "=================================",
        "",
        "Validation-selected configurations (selection did not use the final test set):",
    ]
    for model, row in best_configs.items():
        lines.append(
            f"  {model}: strategy={row['strategy']}, N={row['n_train']}, "
            f"validation mean={row['validation_rel_l2_mean']:.6e}, "
            f"validation SD={row['validation_rel_l2_std']:.6e}"
        )

    lines += ["", "Final held-out test results:"]
    for row in final_test_rows:
        lines.append(
            f"  {row['model']}: strategy={row['strategy_selected_on_validation']}, "
            f"N={row['n_train_selected_on_validation']}, "
            f"test global rel. L2={row['relative_l2_global']:.6e}, "
            f"mean case rel. L2={row['relative_l2_case_mean']:.6e}, "
            f"max case rel. L2={row['relative_l2_case_max']:.6e}"
        )

    lines += ["", "Sobol indices for domain-averaged pressure:"]
    for name, s1, st, s1c, stc in zip(
        PARAMETER_NAMES, si["S1"], si["ST"], si["S1_conf"], si["ST_conf"]
    ):
        lines.append(
            f"  {name}: S1={s1:.6f} ± {s1c:.6f}; "
            f"ST={st:.6f} ± {stc:.6f}"
        )

    lines += [
        "",
        "Interpretation limits:",
        "  - Results are conditional on the Darcy solver, parameter bounds, and chosen QoI.",
        "  - Sobol analysis assumes independent uniform inputs over the stated bounds.",
        "  - The Sobol QoI is the mean of the predicted pressure field, not flow rate.",
        "  - Sobol bootstrap intervals do not include surrogate-training or model-form uncertainty.",
        "  - The adaptive design uses a fixed-hyperparameter GP acquisition model and batches.",
        "  - This script does not independently verify the mathematical correctness of darcy.py.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# 10. MAIN
# =============================================================================


def main() -> None:
    validate_configuration()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    config = {
        "LOW": LOW.tolist(),
        "HIGH": HIGH.tolist(),
        "parameter_names": PARAMETER_NAMES,
        "POD_TOL": POD_TOL,
        "SAMPLE_SIZES": SAMPLE_SIZES,
        "N_REPEATS": N_REPEATS,
        "N_VALIDATION": N_VALIDATION,
        "N_TEST": N_TEST,
        "adaptive_initial_n": ADAPTIVE_INITIAL_N,
        "adaptive_batch_size": ADAPTIVE_BATCH_SIZE,
        "adaptive_candidate_pool": ADAPTIVE_CANDIDATE_POOL,
        "adaptive_min_distance": ADAPTIVE_MIN_DISTANCE,
        "GPR_RESTARTS": GPR_RESTARTS,
        "NN_HIDDEN_LAYERS": list(NN_HIDDEN_LAYERS),
        "SOBOL_BASE_N": SOBOL_BASE_N,
        "SOBOL_CONVERGENCE_N": SOBOL_CONVERGENCE_N,
        "MASTER_SEED": MASTER_SEED,
        "VALIDATION_SEED": VALIDATION_SEED,
        "TEST_SEED": TEST_SEED,
        "FINAL_TRAIN_SEED": FINAL_TRAIN_SEED,
    }
    (OUTPUT_DIR / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    print("=" * 72)
    print("CORRECTED SURROGATE MODELLING EXPERIMENT")
    print("=" * 72)
    print(f"Parameter bounds: {dict(zip(PARAMETER_NAMES, zip(LOW, HIGH)))}")
    print(f"Training sizes: {SAMPLE_SIZES}; repetitions: {N_REPEATS}")
    print(f"Validation cases: {N_VALIDATION}; final test cases: {N_TEST}")

    # These two sets are independent of all training designs.
    print("\n[setup] generating independent validation and final test data")
    U_validation = make_lhs(N_VALIDATION, VALIDATION_SEED)
    S_validation = solve_many(U_validation)
    U_test = make_lhs(N_TEST, TEST_SEED)
    S_test = solve_many(U_test)

    # Stage 1: validation-only comparison and configuration selection.
    validation_records = run_validation_experiment(U_validation, S_validation)
    validation_summary = summarize_validation(validation_records)
    best_configs = select_best_configurations(validation_summary)

    write_csv(OUTPUT_DIR / "validation_results_by_run.csv", validation_records)
    write_csv(OUTPUT_DIR / "validation_summary.csv", validation_summary)
    plot_validation_curves(validation_summary, OUTPUT_DIR / "validation_error_vs_samples.png")

    print("\n[selection] best configurations selected using validation data only")
    for model, row in best_configs.items():
        print(
            f"  {model}: {row['strategy']} / N={row['n_train']} / "
            f"validation mean={row['validation_rel_l2_mean']:.5e} "
            f"± {row['validation_rel_l2_std']:.2e}"
        )

    # Stage 2: fresh final training data; test data has not influenced selection.
    final_test_rows, predictions, final_models = train_and_test_selected_models(
        best_configs, U_test, S_test
    )
    write_csv(OUTPUT_DIR / "final_heldout_test_results.csv", final_test_rows)
    plot_final_parity(
        S_test, predictions, final_test_rows,
        OUTPUT_DIR / "final_test_parity.png",
    )

    # Stage 3: sensitivity analysis using the final POD+GPR model.
    print("\n[sensitivity] Sobol analysis on final POD+GPR surrogate")
    sobol_result, convergence = run_sobol_analysis(final_models["POD+GPR"]["predict"])
    write_csv(
        OUTPUT_DIR / "sobol_indices.csv",
        [
            {
                "parameter": name,
                "S1": float(sobol_result["S1"][i]),
                "S1_conf": float(sobol_result["S1_conf"][i]),
                "ST": float(sobol_result["ST"][i]),
                "ST_conf": float(sobol_result["ST_conf"][i]),
            }
            for i, name in enumerate(PARAMETER_NAMES)
        ],
    )
    plot_sobol_indices(sobol_result, OUTPUT_DIR / "sobol_indices.png")
    plot_sobol_convergence(convergence, OUTPUT_DIR / "sobol_convergence.png")

    plot_worst_case_error(
        S_test,
        predictions["POD+GPR"],
        OUTPUT_DIR / "worst_case_pressure_error.png",
        OUTPUT_DIR / "test_pressure_errors.csv",
    )

    save_summary(
        best_configs,
        final_test_rows,
        sobol_result,
        OUTPUT_DIR / "summary.txt",
    )

    # Save the data needed to reproduce figures and inspect predictions later.
    np.savez_compressed(
        OUTPUT_DIR / "corrected_study_data.npz",
        U_validation=U_validation,
        S_validation=S_validation,
        U_test=U_test,
        S_test=S_test,
        pod_test_prediction=predictions["POD+GPR"],
        nn_test_prediction=predictions["direct_NN"],
        final_pod_U_train=final_models["POD+GPR"]["U_train"],
        final_pod_S_train=final_models["POD+GPR"]["S_train"],
        final_nn_U_train=final_models["direct_NN"]["U_train"],
        final_nn_S_train=final_models["direct_NN"]["S_train"],
        validation_records_json=np.asarray(json.dumps(validation_records)),
        validation_summary_json=np.asarray(json.dumps(validation_summary)),
        final_test_rows_json=np.asarray(json.dumps(final_test_rows)),
        sobol_names=np.asarray(PARAMETER_NAMES),
        sobol_S1=np.asarray(sobol_result["S1"]),
        sobol_S1_conf=np.asarray(sobol_result["S1_conf"]),
        sobol_ST=np.asarray(sobol_result["ST"]),
        sobol_ST_conf=np.asarray(sobol_result["ST_conf"]),
        sobol_convergence_N=convergence["N"],
        sobol_convergence_S1=convergence["S1"],
        sobol_convergence_S1_conf=convergence["S1_conf"],
    )

    print("\n" + "=" * 72)
    print("FINAL HELD-OUT TEST RESULTS")
    print("=" * 72)
    for row in final_test_rows:
        print(
            f"{row['model']:10s} | strategy={row['strategy_selected_on_validation']:8s} "
            f"| N={row['n_train_selected_on_validation']:3d} "
            f"| rel. L2={row['relative_l2_global']:.6e} "
            f"| mean case={row['relative_l2_case_mean']:.6e}"
        )

    print("\nSobol indices (domain-averaged pressure):")
    for i, name in enumerate(PARAMETER_NAMES):
        print(
            f"{name:12s} S1={sobol_result['S1'][i]:+.5f} "
            f"± {sobol_result['S1_conf'][i]:.5f}; "
            f"ST={sobol_result['ST'][i]:+.5f} ± {sobol_result['ST_conf'][i]:.5f}"
        )

    print(f"\nAll outputs saved to: {OUTPUT_DIR.resolve()}")
    print("Review summary.txt and final_heldout_test_results.csv before reporting results.")


if __name__ == "__main__":
    main()


"""Run a reduced end-to-end software smoke test for Experiment A.

This executes every regressor family with small meshes and data sizes. The
results are only a software check and must NOT be used as research findings.

Run from the project directory:
    python smoke_test.py
"""
from pathlib import Path

import experiment_a as study

# Keep this separate from the default research configuration.
study.NX = 20
study.NY = 16
study.SAMPLE_SIZES = [16, 32]
study.N_REPEATS = 2
study.FINAL_N = 32
study.N_VALIDATION = 24
study.N_TEST = 24
study.GPR_RESTARTS = 0
study.ANN_MAX_ITER = 250
study.OUTPUT_DIR = Path("experiment_a_smoke_results")

if __name__ == "__main__":
    study.main()
