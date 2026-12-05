"""Audit of the v1 study: repeated designs, clean POD-GPR vs NN comparison,
POD-rank curve with spread, flux post-processing variants, interval coverage.

Usage (from the repository root, PYTHONPATH=src):
    python src/audit_v1.py gpr  --rep 0     # solve data, fit 128 POD-GPR models (about 2 min)
    python src/audit_v1.py nn   --rep 0     # direct NN and POD-NN baselines (about 2 min)
    python src/audit_v1.py aggregate        # tables in results/audit_v1/

Design: every replicate has its own LHS training (256), validation (128) and
test (256) design in the two pressure-active inputs (logk_amp, angle); logk_mean
is sampled separately and only enters the flux. All models of one replicate
share the same data. GPs are fitted independently per POD coefficient, so the
rank-r model is exactly the first r GPs of the 128-mode fit.
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

import experiment_a as ea
from darcy import make_logk_field, interior_flux_mean

OUT = Path("results/audit_v1"); CACHE = Path(".cache_audit"); OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(exist_ok=True)
RANKS = [8, 16, 32, 48, 64, 96, 128]
NX = NY = 64
COLS = list(ea.PRESSURE_INPUT_COLUMNS)
rel = ea.relative_l2


def seeds(r):
    return 40000 + r, 41000 + r, 42000 + r


def kfields(U):
    x = (np.arange(NX) + 0.5) / NX
    X, Y = np.meshgrid(x, x)
    return np.array([np.exp(make_logk_field(X, Y, tuple(ea.to_physical(u)))) for u in U])


def left_flux(P, K):
    h = 1.0 / NX
    p = P.reshape(-1, NY, NX)
    return (K[:, :, 0] * (1.0 - p[:, :, 0]) / (0.5 * h)).sum(axis=1) * h


def data(rep):
    f = CACHE / f"data{rep}.npz"
    if f.exists():
        return dict(np.load(f))
    st, sv, ss = seeds(rep)
    D = {}
    for name, n, sd in (("tr", 256, st), ("va", 128, sv), ("te", 256, ss)):
        U = ea.make_lhs(n, sd)
        S, Q, _ = ea.solve_many(U)
        D[f"U{name}"], D[f"S{name}"], D[f"Q{name}"] = U, S, Q
    np.savez(f, **D)
    return D


def pod(Str, r):
    mean = Str.mean(0)
    _, sv, Vt = np.linalg.svd(Str - mean, full_matrices=False)
    return mean, Vt[:r].T, sv


def stage_gpr(rep):
    D = data(rep)
    Utr, Uva, Ute = D["Utr"], D["Uva"], D["Ute"]
    mean, phi, _ = pod(D["Str"], 128)
    Ctr = (D["Str"] - mean) @ phi
    t = time.time()
    pred, fit_s, _ = ea.fit_candidate("GPR", {"kernel_name": "RBF", "nu": None}, Utr[:, COLS], Ctr, seed=seeds(rep)[0] + 777)
    Cte_hat, Cte_sd = pred(Ute[:, COLS], return_std=True)
    Cva_hat, Cva_sd = pred(Uva[:, COLS], return_std=True)
    Cte = (D["Ste"] - mean) @ phi
    Cva = (D["Sva"] - mean) @ phi
    K = kfields(Ute)
    res = {"rep": rep, "gpr_fit_s": fit_s, "ranks": {}}
    for r in RANKS:
        P = mean + Cte_hat[:, :r] @ phi[:, :r].T
        Pproj = mean + Cte[:, :r] @ phi[:, :r].T
        Pva = mean + Cva_hat[:, :r] @ phi[:, :r].T
        q_true = D["Qte"]
        q_l = left_flux(P, K)
        q_i = interior_flux_mean(P.reshape(-1, NY, NX), K)
        res["ranks"][r] = {
            "test_pressure": rel(P, D["Ste"]), "val_pressure": rel(Pva, D["Sva"]),
            "truncation": rel(Pproj, D["Ste"]), "regression": rel(P, Pproj),
            "flux_left": rel(q_l, q_true), "flux_interior_mean": rel(q_i, q_true),
        }
    # direct flux surrogate: q = exp(mu) * q0(amp, angle), GP on log q0
    from sklearn.gaussian_process import GaussianProcessRegressor as GPR
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
    mu_tr, mu_te = ea.to_physical(Utr)[:, 0], ea.to_physical(Ute)[:, 0]
    y = np.log(D["Qtr"] / np.exp(mu_tr)); m, s = y.mean(), y.std()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GPR(C(1, (1e-2, 1e2)) * RBF(np.full(2, .3), (1e-2, 1e2)), alpha=1e-8, n_restarts_optimizer=1, random_state=1).fit(Utr[:, COLS], (y - m) / s)
    res["flux_direct_gpr"] = rel(np.exp(gp.predict(Ute[:, COLS]) * s + m) * np.exp(mu_te), D["Qte"])
    # coefficient-space interval coverage (test), raw and rescaled on validation
    cov = {}
    for r in (32, 128):
        zte = np.abs((Cte[:, :r] - Cte_hat[:, :r]) / Cte_sd[:, :r]).ravel()
        zva = np.abs((Cva[:, :r] - Cva_hat[:, :r]) / Cva_sd[:, :r]).ravel()
        row = {}
        for nom, zc in ((0.90, 1.6449), (0.95, 1.96)):
            scale = np.quantile(zva, nom) / zc          # sigma inflation chosen on validation only
            row[f"raw_{int(nom*100)}"] = float(np.mean(zte < zc))
            row[f"recal_{int(nom*100)}"] = float(np.mean(zte < zc * scale))
            row[f"scale_{int(nom*100)}"] = float(scale)
        cov[r] = row
    res["coverage"] = cov
    # field-level trust signal: integrated sd vs true regression error norm
    for r in (32, 128):
        sd_int = np.sqrt((Cte_sd[:, :r] ** 2).sum(1))
        err_reg = np.linalg.norm(Cte[:, :r] - Cte_hat[:, :r], axis=1)
        res.setdefault("sd_vs_error", {})[r] = {"spearman": float(spearmanr(sd_int, err_reg)[0]),
                                                  "mean_ratio_err_over_sd": float(np.mean(err_reg / sd_int))}
    res["wall_s"] = time.time() - t
    (OUT / f"gpr_rep{rep}.json").write_text(json.dumps(res, indent=1))
    np.savez(CACHE / f"gprpred{rep}.npz", Cte_hat=Cte_hat, mean=mean, phi=phi)
    print(json.dumps({r: res["ranks"][r] for r in (32, 96)}, indent=1), res["flux_direct_gpr"], res["coverage"][32])


def fit_nn_field(X, S, seed):
    """v1 direct NN (same architecture/settings as sampling_surrogate_study.py), 2 inputs."""
    xs = StandardScaler().fit(X); om = S.mean(0); osd = np.where(S.std(0) < 1e-12, 1.0, S.std(0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        nn = MLPRegressor(hidden_layer_sizes=(256, 256), activation="tanh", solver="adam", alpha=1e-4, learning_rate_init=1e-3,
                          max_iter=3000, early_stopping=True, validation_fraction=0.15, n_iter_no_change=60, tol=1e-5, random_state=seed)
        nn.fit(xs.transform(X), (S - om) / osd)
    return lambda Xq: nn.predict(xs.transform(Xq)) * osd + om


def fit_pod_nn(X, C, Xv, Cv, seed):
    """MLP on POD coefficients with ONE global target scale (loss = field MSE), L-BFGS;
    width chosen on validation among (64,64) and (128,128)."""
    xs = StandardScaler().fit(X); g = C.std(); best = None
    for hid in ((64, 64), (128, 128)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = MLPRegressor(hidden_layer_sizes=hid, activation="tanh", solver="lbfgs", alpha=1e-8, max_iter=5000, tol=1e-12, random_state=seed).fit(xs.transform(X), C / g)
        v = np.linalg.norm(m.predict(xs.transform(Xv)) * g - Cv)
        if best is None or v < best[0]:
            best = (v, hid, m)
    _, hid, m = best
    return (lambda Xq: m.predict(xs.transform(Xq)) * g), hid


def stage_nn(rep):
    D = data(rep); seed = seeds(rep)[0]
    Utr, Uva, Ute = D["Utr"], D["Uva"], D["Ute"]; K = kfields(Ute)
    res = {"rep": rep}
    t = time.time(); f = fit_nn_field(Utr[:, COLS], D["Str"], seed); P = f(Ute[:, COLS])
    res["direct_nn"] = {"test_pressure": rel(P, D["Ste"]), "val_pressure": rel(f(Uva[:, COLS]), D["Sva"]),
                        "flux_left": rel(left_flux(P, K), D["Qte"]), "seconds": time.time() - t}
    for r in (32, 96):
        t = time.time()
        mean, phi, _ = pod(D["Str"], r)
        Ctr = (D["Str"] - mean) @ phi; Cva = (D["Sva"] - mean) @ phi
        f, hid = fit_pod_nn(Utr[:, COLS], Ctr, Uva[:, COLS], Cva, seed)
        P = mean + f(Ute[:, COLS]) @ phi.T
        Pproj = mean + ((D["Ste"] - mean) @ phi) @ phi.T
        res[f"pod_nn_{r}"] = {"test_pressure": rel(P, D["Ste"]), "truncation": rel(Pproj, D["Ste"]), "regression": rel(P, Pproj),
                              "flux_left": rel(left_flux(P, K), D["Qte"]), "hidden": list(hid), "seconds": time.time() - t}
    (OUT / f"nn_rep{rep}.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


def aggregate():
    import pandas as pd
    G = [json.loads(p.read_text()) for p in sorted(OUT.glob("gpr_rep*.json"))]
    N = [json.loads(p.read_text()) for p in sorted(OUT.glob("nn_rep*.json"))]
    rows = []
    for r in RANKS:
        for key in ("test_pressure", "val_pressure", "truncation", "regression", "flux_left", "flux_interior_mean"):
            v = np.array([g["ranks"][str(r)][key] for g in G]); rows.append(dict(rank=r, metric=key, mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else np.nan, n=len(v)))
    df = pd.DataFrame(rows); df.to_csv(OUT / "rank_curve_repeated_designs.csv", index=False)
    piv = df.pivot(index="rank", columns="metric", values="mean"); pivs = df.pivot(index="rank", columns="metric", values="sd")
    print("REPEATED-DESIGN RANK CURVE (mean over", len(G), "designs; sd in second table)\n", piv.to_string(float_format=lambda x: f"{x:.3e}"), "\n", pivs.to_string(float_format=lambda x: f"{x:.1e}"))
    fd = np.array([g["flux_direct_gpr"] for g in G]); print("direct flux GPR", fd.mean(), fd.std(ddof=1) if len(fd) > 1 else "")
    for r in ("32", "128"):
        for k in ("raw_90", "recal_90", "raw_95", "recal_95", "scale_90"):
            v = np.array([g["coverage"][r][k] for g in G]); print("coverage rank", r, k, f"{v.mean():.3f} +- {v.std(ddof=1) if len(v)>1 else 0:.3f}")
        for k in ("spearman", "mean_ratio_err_over_sd"):
            v = np.array([g["sd_vs_error"][r][k] for g in G]); print("sd-vs-error rank", r, k, f"{v.mean():.3f} +- {v.std(ddof=1) if len(v)>1 else 0:.3f}")
    for key in ("direct_nn", "pod_nn_32", "pod_nn_96"):
        for m in ("test_pressure", "regression", "flux_left"):
            v = np.array([n[key][m] for n in N if m in n[key]])
            if len(v): print(key, m, f"{v.mean():.3e} +- {v.std(ddof=1) if len(v)>1 else 0:.1e} (n={len(v)})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("gpr", "nn"):
        rep = int(sys.argv[sys.argv.index("--rep") + 1])
        (stage_gpr if cmd == "gpr" else stage_nn)(rep)
    else:
        aggregate()
