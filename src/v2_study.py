"""Version 2 study: surrogates for Darcy flow with fracture channels.

    python src/v2_study.py gpr --rep 0      # POD-GPR rank curve, flux, conformal trust flag (about 3 min)
    python src/v2_study.py nn  --rep 0      # POD-NN and direct NN baselines
    python src/v2_study.py sharp            # sharper features: fracture width 1, 2, 3 cells
    python src/v2_study.py aggregate
Per replicate: own LHS designs in the 5 inputs (256 train, 128 calibration/validation, 256 test).
GPR: independent RBF-ARD GP per POD coefficient, one optimizer start (GPR_RESTARTS = 0) to keep the cost down.
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np
from scipy.stats import qmc, spearmanr
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C

import experiment_a as ea
import fractures as fr
from darcy import interior_flux_mean

ea.GPR_RESTARTS = 0
OUT = Path("results/v2_fractures"); CACHE = Path(".cache_v2"); OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(exist_ok=True)
rel = ea.relative_l2
RANKS = [8, 16, 32, 48, 64]
MAXR = max(RANKS)
NTR = int(sys.argv[sys.argv.index("--ntr") + 1]) if "--ntr" in sys.argv else 256


def data(rep, width=1.5, ntr=256, nva=128, nte=256, tag=""):
    f = CACHE / f"data{tag}{rep}_{ntr}.npz"
    if f.exists(): return dict(np.load(f))
    D = {}
    for name, n, off in (("tr", ntr, 0), ("va", nva, 1), ("te", nte, 2)):
        U = qmc.LatinHypercube(d=5, seed=50000 + 10 * rep + off).random(n)
        S, K, Q = fr.solve_many(U, width_cells=width); D[f"U{name}"], D[f"S{name}"], D[f"K{name}"], D[f"Q{name}"] = U, S, K, Q
    np.savez(f, **D); return D


def pod(S, r):
    mean = S.mean(0); _, sv, Vt = np.linalg.svd(S - mean, full_matrices=False)
    return mean, Vt[:r].T, sv


def left_flux(P, K):
    h = 1.0 / fr.NX; p = P.reshape(-1, fr.NX, fr.NX)
    return (K[:, :, 0] * (1.0 - p[:, :, 0]) / (0.5 * h)).sum(1) * h


def conformal_q(scores, alpha):
    n = len(scores); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.sort(scores)[min(k, n) - 1]


def stage_gpr(rep, ntr=256):
    D = data(rep, ntr=ntr); t0 = time.time()
    for nm in ("tr", "va", "te"): D["X" + nm] = fr.features(D["U" + nm])
    mean, phi, sv = pod(D["Str"], MAXR); Ctr = (D["Str"] - mean) @ phi
    pred, fit_s, _ = ea.fit_candidate("GPR", {"kernel_name": "RBF", "nu": None}, D["Xtr"], Ctr, seed=60000 + rep)
    t1 = time.time(); Cte_hat, Cte_sd = pred(D["Xte"], return_std=True); pred_s = time.time() - t1
    Cva_hat, Cva_sd = pred(D["Xva"], return_std=True)
    Cte = (D["Ste"] - mean) @ phi
    res = {"rep": rep, "gpr_fit_s": fit_s, "predict_ms_per_case": 1000 * pred_s / len(D["Ute"]), "ranks": {}}
    e = np.cumsum(np.linalg.svd(D["Str"] - mean, compute_uv=False) ** 2); e /= e[-1]
    res["rank_for_energy"] = {str(1 - t): int(np.searchsorted(e, 1 - t) + 1) for t in (1e-2, 1e-3, 1e-4, 1e-5)}
    for r in RANKS:
        P = mean + Cte_hat[:, :r] @ phi[:, :r].T; Pp = mean + Cte[:, :r] @ phi[:, :r].T
        Pv = mean + Cva_hat[:, :r] @ phi[:, :r].T
        res["ranks"][r] = {"test": rel(P, D["Ste"]), "val": rel(Pv, D["Sva"]), "truncation": rel(Pp, D["Ste"]), "regression": rel(P, Pp),
                           "flux_left": rel(left_flux(P, D["Kte"]), D["Qte"]),
                           "flux_interior_mean": rel(interior_flux_mean(P.reshape(-1, fr.NX, fr.NX), D["Kte"]), D["Qte"])}
    # direct flux GP on log q
    y = np.log(D["Qtr"]); m, s = y.mean(), y.std()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = GPR(C(1, (1e-2, 1e2)) * RBF(np.full(6, .3), (1e-2, 1e2)), alpha=1e-8, n_restarts_optimizer=1, random_state=1).fit(D["Xtr"], (y - m) / s)
    qh, qs = g.predict(D["Xte"], return_std=True); qvh, qvs = g.predict(D["Xva"], return_std=True)
    res["flux_direct_gpr"] = rel(np.exp(qh * s + m), D["Qte"])
    # stratified error at chosen rank (min validation error)
    R = min(RANKS, key=lambda r: res["ranks"][r]["val"]); res["chosen_rank"] = R
    P = mean + Cte_hat[:, :R] @ phi[:, :R].T
    err = np.linalg.norm(P - D["Ste"], axis=1) / np.linalg.norm(D["Ste"], axis=1)
    Pp = mean + Cte[:, :R] @ phi[:, :R].T
    errp = np.linalg.norm(Pp - D["Ste"], axis=1) / np.linalg.norm(D["Ste"], axis=1)
    phys = fr.to_physical(D["Ute"])
    q = np.quantile(phys[:, 4], [1 / 3, 2 / 3]); b = np.digitize(phys[:, 4], q)
    res["by_contrast_tercile"] = {"median_error": [float(np.median(err[b == k])) for k in range(3)], "truncation_median": [float(np.median(errp[b == k])) for k in range(3)],
                                  "max_error": [float(err[b == k].max()) for k in range(3)]}
    res["by_n_fractures"] = {str(n): float(np.median(err[phys[:, 1] == n])) for n in (1, 2, 3)}
    res["case_error_quantiles"] = {k: float(np.quantile(err, k)) for k in (0.5, 0.9, 0.99, 1.0)}
    # conformal trust flag on the field, using the validation set as calibration set
    sd_te = np.sqrt((Cte_sd[:, :R] ** 2).sum(1)); sd_va = np.sqrt((Cva_sd[:, :R] ** 2).sum(1))
    Pv = mean + Cva_hat[:, :R] @ phi[:, :R].T
    abs_va = np.linalg.norm(Pv - D["Sva"], axis=1); abs_te = np.linalg.norm(P - D["Ste"], axis=1)
    nrm_te = np.linalg.norm(P, axis=1)
    trust = {"spearman_sd_vs_error": float(spearmanr(sd_te, abs_te)[0])}
    for alpha in (0.1, 0.05):
        qq = conformal_q(abs_va / sd_va, alpha); bound = qq * sd_te
        trust[f"alpha{alpha}"] = {"scale_q": float(qq), "coverage_test": float(np.mean(abs_te <= bound)), "median_bound_over_error": float(np.median(bound / abs_te))}
    qq = conformal_q(abs_va / sd_va, 0.1); rb = qq * sd_te / nrm_te         # relative error bound per test case
    rng = np.random.default_rng(0); tr = {}
    for tau in (5e-3, 1e-2, 2e-2, 5e-2):
        ok = rb <= tau; viol = err > tau
        rnd = rng.permutation(len(ok))[: ok.sum()]
        tr[str(tau)] = {"trusted_share": float(ok.mean()), "violations_among_trusted": float(viol[ok].mean()) if ok.any() else None,
                        "max_error_trusted": float(err[ok].max()) if ok.any() else None,
                        "violations_if_random_same_share": float(viol[rnd].mean()) if ok.any() else None,
                        "violations_among_flagged": float(viol[~ok].mean()) if (~ok).any() else None}
    trust["tau_rule"] = tr
    # flux conformal (log scale)
    fs = np.abs(np.log(D["Qva"]) - (qvh * s + m)) / (qvs * s); qf = conformal_q(fs, 0.1)
    trust["flux_conformal_coverage_test_alpha0.1"] = float(np.mean(np.abs(np.log(D["Qte"]) - (qh * s + m)) <= qf * qs * s))
    res["trust"] = trust; res["wall_s"] = time.time() - t0
    (OUT / f"gpr_rep{rep}_n{ntr}.json").write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ("gpr_fit_s", "predict_ms_per_case", "rank_for_energy", "chosen_rank", "flux_direct_gpr")}), res["ranks"][R], res["trust"]["alpha0.1"], flush=True)


def stage_nn(rep, direct):
    D = data(rep, ntr=NTR)
    for nm in ("tr", "va", "te"): D["U" + nm] = fr.features(D["U" + nm])
    res = {"rep": rep}; seed = 61000 + rep
    for r in (32, 64):
        t = time.time(); mean, phi, _ = pod(D["Str"], r); Ctr = (D["Str"] - mean) @ phi; Cva = (D["Sva"] - mean) @ phi
        xs = StandardScaler().fit(D["Utr"]); g = Ctr.std(); best = None
        for hid in ((64, 64), (128, 128)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                m = MLPRegressor(hidden_layer_sizes=hid, activation="tanh", solver="lbfgs", alpha=1e-8, max_iter=5000, tol=1e-12, random_state=seed).fit(xs.transform(D["Utr"]), Ctr / g)
            v = np.linalg.norm(m.predict(xs.transform(D["Uva"])) * g - Cva)
            if best is None or v < best[0]: best = (v, hid, m)
        P = mean + best[2].predict(xs.transform(D["Ute"])) * g @ phi.T; Pp = mean + ((D["Ste"] - mean) @ phi) @ phi.T
        res[f"pod_nn_{r}"] = {"test": rel(P, D["Ste"]), "truncation": rel(Pp, D["Ste"]), "regression": rel(P, Pp), "hidden": list(best[1]), "seconds": time.time() - t}
    if direct:
        t = time.time(); xs = StandardScaler().fit(D["Utr"]); om = D["Str"].mean(0); osd = np.where(D["Str"].std(0) < 1e-12, 1, D["Str"].std(0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            nn = MLPRegressor(hidden_layer_sizes=(256, 256), activation="tanh", solver="adam", alpha=1e-4, max_iter=3000, early_stopping=True, validation_fraction=.15, n_iter_no_change=60, tol=1e-5, random_state=seed).fit(xs.transform(D["Utr"]), (D["Str"] - om) / osd)
        res["direct_nn"] = {"test": rel(nn.predict(xs.transform(D["Ute"])) * osd + om, D["Ste"]), "seconds": time.time() - t}
    (OUT / f"nn_rep{rep}_n{NTR}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def stage_sharp():
    rows = []
    for w in (1.0, 2.0, 3.0):
        D = data(0, width=w, ntr=200, nva=64, nte=128, tag=f"w{w}_")
        D["Xtr"], D["Xte"] = fr.features(D["Utr"]), fr.features(D["Ute"])
        mean, phi, sv = pod(D["Str"], 32); Ctr = (D["Str"] - mean) @ phi
        e = np.cumsum(sv ** 2) / np.sum(sv ** 2)
        pred, fit_s, _ = ea.fit_candidate("GPR", {"kernel_name": "RBF", "nu": None}, D["Xtr"], Ctr, seed=62000)
        P = mean + pred(D["Xte"]) @ phi.T; Pp = mean + ((D["Ste"] - mean) @ phi) @ phi.T
        rows.append({"width_cells": w, "rank_99.99pct": int(np.searchsorted(e, 1 - 1e-4) + 1), "rank_99.9pct": int(np.searchsorted(e, 1 - 1e-3) + 1),
                     "test_32modes": rel(P, D["Ste"]), "truncation_32": rel(Pp, D["Ste"]), "regression_32": rel(P, Pp)})
        print(rows[-1], flush=True)
    (OUT / "sharpness.json").write_text(json.dumps(rows, indent=1))


def aggregate():
    G = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"gpr_rep*_n{NTR}.json"))]; N = [json.loads(p.read_text()) for p in sorted(OUT.glob(f"nn_rep*_n{NTR}.json"))]
    f = lambda v: f"{np.mean(v):.2e} +- {np.std(v, ddof=1) if len(v) > 1 else 0:.1e}"
    print("designs:", len(G))
    for r in RANKS:
        print(r, *[f"{k}={f([g['ranks'][str(r)][k] for g in G])}" for k in ("test", "truncation", "regression", "flux_left", "flux_interior_mean")])
    print("flux direct", f([g["flux_direct_gpr"] for g in G]), "fit s", f([g["gpr_fit_s"] for g in G]), "predict ms/case", f([g["predict_ms_per_case"] for g in G]))
    print("rank for energy", [g["rank_for_energy"] for g in G])
    for k in ("median_error", "truncation_median", "max_error"):
        print("contrast tercile", k, [f([g["by_contrast_tercile"][k][i] for g in G]) for i in range(3)])
    print("by n fractures", [f([g["by_n_fractures"][str(n)] for g in G]) for n in (1, 2, 3)])
    print("case error quantiles", {k: f([g["case_error_quantiles"][k] for g in G]) for k in G[0]["case_error_quantiles"]})
    t = [g["trust"] for g in G]
    print("spearman", f([x["spearman_sd_vs_error"] for x in t]), "coverage a=.1", f([x["alpha0.1"]["coverage_test"] for x in t]), "a=.05", f([x["alpha0.05"]["coverage_test"] for x in t]), "flux cov", f([x["flux_conformal_coverage_test_alpha0.1"] for x in t]))
    for tau in t[0]["tau_rule"]:
        print("tau", tau, {k: (f([x["tau_rule"][tau][k] for x in t if x["tau_rule"][tau][k] is not None]) if any(x["tau_rule"][tau][k] is not None for x in t) else None) for k in t[0]["tau_rule"][tau]})
    for key in ("pod_nn_32", "pod_nn_64", "direct_nn"):
        v = [n[key]["test"] for n in N if key in n]
        if v: print(key, f(v), "n =", len(v))


if __name__ == "__main__":
    c = sys.argv[1]
    if c in ("gpr", "nn"):
        rep = int(sys.argv[sys.argv.index("--rep") + 1])
        stage_gpr(rep, NTR) if c == "gpr" else stage_nn(rep, direct=rep < 2)
    elif c == "sharp": stage_sharp()
    else: aggregate()
