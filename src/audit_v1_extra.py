"""Further audit checks for v1 (see audit_v1.py for the main repeated-design study).

    python src/audit_v1_extra.py ann                 # ANN convergence / loss scaling
    python src/audit_v1_extra.py dim                 # 3-input vs 2-input designs (the logk_mean problem)
    python src/audit_v1_extra.py sampling --rep 0    # sampling sweep, 2D designs, one repeat (all strategies)
    python src/audit_v1_extra.py residuals           # Gaussianity / stationarity of sensor residuals
    python src/audit_v1_extra.py agg_sampling
"""
from __future__ import annotations
import json, sys, time, warnings
from pathlib import Path
import numpy as np
from scipy.stats import qmc, shapiro, skew, kurtosis
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

import experiment_a as ea

OUT = Path("results/audit_v1"); CACHE = Path(".cache_audit"); OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(exist_ok=True)
rel = ea.relative_l2
COLS = [1, 2]


def orig_data():
    f = CACHE / "orig.npz"
    if f.exists():
        return dict(np.load(f))
    D = {}
    for name, n, sd in (("tr", 256, ea.FINAL_TRAIN_SEED), ("va", 128, ea.VALIDATION_SEED), ("te", 256, ea.TEST_SEED)):
        U = ea.make_lhs(n, sd); S, Q, _ = ea.solve_many(U); D[f"U{name}"], D[f"S{name}"], D[f"Q{name}"] = U, S, Q
    np.savez(f, **D); return D


def stage_ann():
    D = orig_data(); X, Xv, Xt = D["Utr"][:, COLS], D["Uva"][:, COLS], D["Ute"][:, COLS]
    mean = D["Str"].mean(0); _, _, Vt = np.linalg.svd(D["Str"] - mean, full_matrices=False)
    phi = Vt[:32].T; C = (D["Str"] - mean) @ phi; xs = StandardScaler().fit(X)
    rows = []
    def run(name, hid, alpha, max_iter, solver, scale):
        t = time.time()
        if scale == "per-mode":
            ts = StandardScaler().fit(C); T = ts.transform(C); inv = ts.inverse_transform
        else:
            g = C.std(); T = C / g; inv = lambda z: z * g
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            m = MLPRegressor(hidden_layer_sizes=hid, activation="tanh", solver=solver, alpha=alpha, learning_rate_init=1e-3, max_iter=max_iter,
                             tol=1e-9 if solver == "adam" else 1e-12, n_iter_no_change=max_iter, random_state=0).fit(xs.transform(X), T)
        P = lambda Xq: mean + inv(m.predict(xs.transform(Xq))) @ phi.T
        rows.append(dict(variant=name, val=rel(P(Xv), D["Sva"]), test=rel(P(Xt), D["Ste"]), iters=int(m.n_iter_),
                         converged=not any(issubclass(x.category, ConvergenceWarning) for x in w), seconds=round(time.time() - t)))
        print(rows[-1], flush=True)
    run("v1 setting: per-mode scaling, Adam, 2500 it, (64,64)", (64, 64), 1e-4, 2500, "adam", "per-mode")
    run("per-mode scaling, Adam, 20000 it", (64, 64), 1e-4, 20000, "adam", "per-mode")
    run("one global scale, Adam, 20000 it", (64, 64), 1e-6, 20000, "adam", "global")
    run("one global scale, L-BFGS, (64,64)", (64, 64), 1e-8, 5000, "lbfgs", "global")
    run("one global scale, L-BFGS, (128,128)", (128, 128), 1e-8, 5000, "lbfgs", "global")
    (OUT / "ann_convergence.json").write_text(json.dumps(rows, indent=1))


def make_design(kind, n, seed, dim):
    """dim=2: designs in (amp, angle); logk_mean drawn independently. dim=3: one joint 3D design (as in v1 sampling study)."""
    rng = np.random.default_rng(seed + 5)
    if dim == 3:
        if kind == "LHS": return qmc.LatinHypercube(d=3, seed=seed).random(n)
        if kind == "Sobol": return qmc.Sobol(d=3, scramble=True, seed=seed).random_base2(int(np.log2(n)))
        return rng.random((n, 3))
    U = np.empty((n, 3))
    if kind == "LHS": a = qmc.LatinHypercube(d=2, seed=seed).random(n)
    elif kind == "Sobol": a = qmc.Sobol(d=2, scramble=True, seed=seed).random_base2(int(np.log2(n)))
    else: a = rng.random((n, 2))
    U[:, 1:] = a; U[:, 0] = rng.random(n)
    return U


def fit_eval(U, S, Uv, Sv, rank, cols):
    mean = S.mean(0); _, _, Vt = np.linalg.svd(S - mean, full_matrices=False)
    phi = Vt[:rank].T; C = (S - mean) @ phi
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred, _, _ = ea.fit_candidate("GPR", {"kernel_name": "RBF", "nu": None}, U[:, cols], C, seed=12345)
    return rel(mean + pred(Uv[:, cols]) @ phi.T, Sv)


def stage_dim():
    D = orig_data(); Uv, Sv = D["Uva"], D["Sva"]
    # (a) discrepancy of the 2D projection (amp, angle) of 256-point designs
    disc = {}
    for kind in ("random", "LHS", "Sobol"):
        for dim in (2, 3):
            v = [qmc.discrepancy(make_design(kind, 256, s, dim)[:, 1:], method="CD") for s in range(30)]
            disc[f"{kind}_{dim}D"] = (float(np.mean(v)), float(np.std(v)))
    print("centered discrepancy of the (amp, angle) projection, N=256, 30 seeds:", disc)
    # (b) effect on POD-GPR validation error at N=128, rank 32
    res = {}
    for kind in ("LHS", "Sobol"):
        for dim, cols in ((3, [0, 1, 2]), (2, [1, 2])):
            errs = []
            for s in range(4):
                U = make_design(kind, 128, 900 + s, dim); S, _, _ = ea.solve_many(U)
                errs.append(fit_eval(U, S, Uv, Sv, 32, cols))
            res[f"{kind}_{dim}D_inputs{len(cols)}"] = errs; print(kind, dim, errs, flush=True)
    (OUT / "dim_check.json").write_text(json.dumps({"discrepancy": disc, "val_error_N128": res}, indent=1))


def stage_sampling(rep):
    Uv = ea.make_lhs(128, ea.VALIDATION_SEED); f = CACHE / "val.npz"
    if f.exists(): Sv = np.load(f)["S"]
    else: Sv, _, _ = ea.solve_many(Uv); np.savez(f, S=Sv)
    rows = []
    for kind in ("random", "LHS", "Sobol"):
        for n in (16, 32, 64, 128, 256):
            seed = 7000 + 100 * rep + n % 97
            U = make_design(kind, n, seed, 2); S, _, _ = ea.solve_many(U)
            rows.append(dict(rep=rep, strategy=kind, n=n, val_error=fit_eval(U, S, Uv, Sv, min(32, n - 1), COLS)))
            print(rows[-1], flush=True)
    (OUT / f"sampling_rep{rep}.json").write_text(json.dumps(rows))


def agg_sampling():
    import pandas as pd
    rows = [r for p in sorted(OUT.glob("sampling_rep*.json")) for r in json.loads(p.read_text())]
    df = pd.DataFrame(rows); g = df.groupby(["strategy", "n"]).val_error.agg(["mean", "std", "min", "max", "count"]).reset_index()
    g.to_csv(OUT / "sampling_sweep_2d_designs.csv", index=False); print(g.to_string(float_format=lambda x: f"{x:.2e}"))


def stage_residuals():
    from darcy import solve_darcy
    D = orig_data(); mean = D["Str"].mean(0); _, _, Vt = np.linalg.svd(D["Str"] - mean, full_matrices=False)
    phi = Vt[:32].T; C = (D["Str"] - mean) @ phi
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred, _, _ = ea.fit_candidate("GPR", {"kernel_name": "RBF", "nu": None}, D["Utr"][:, COLS], C, seed=ea.MASTER_SEED)
    pos = np.round(np.linspace(0.12, 0.88, 6) * 63).astype(int); jj, ii = np.meshgrid(pos, pos, indexing="ij"); idx = (jj * 64 + ii).ravel()
    out = {}
    for name in ("va", "te"):
        P = mean + pred(D[f"U{name}"][:, COLS]) @ phi.T
        out[name] = D[f"S{name}"][:, idx] - P[:, idx]
    R = np.vstack([out["va"], out["te"]]); U = np.vstack([D["Uva"], D["Ute"]])[:, COLS]
    sd = R.std(0); Z = (R - R.mean(0)) / sd
    sh = [shapiro(Z[:, j]).pvalue for j in range(Z.shape[1])]
    res = {"n_cases": int(len(R)), "rms_all": float(np.sqrt(np.mean(R ** 2))),
           "pooled_skew": float(skew(Z.ravel())), "pooled_excess_kurtosis": float(kurtosis(Z.ravel())),
           "share_sensors_shapiro_p_lt_0.05": float(np.mean(np.array(sh) < 0.05))}
    # stationarity: RMS residual per parameter tercile
    for j, nm in ((0, "amp"), (1, "angle")):
        q = np.quantile(U[:, j], [1 / 3, 2 / 3]); b = np.digitize(U[:, j], q)
        res[f"rms_by_{nm}_tercile"] = [float(np.sqrt(np.mean(R[b == k] ** 2))) for k in range(3)]
    # 3x3 cells
    qa = np.quantile(U[:, 0], [1 / 3, 2 / 3]); qb = np.quantile(U[:, 1], [1 / 3, 2 / 3]); ba, bb = np.digitize(U[:, 0], qa), np.digitize(U[:, 1], qb)
    cells = [[float(np.sqrt(np.mean(R[(ba == a) & (bb == b)] ** 2))) for b in range(3)] for a in range(3)]
    res["rms_3x3_amp_by_angle"] = cells; flat = np.array(cells).ravel(); res["rms_max_over_min_cell"] = float(flat.max() / flat.min())
    (OUT / "sensor_residual_diagnostics.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "sampling": stage_sampling(int(sys.argv[sys.argv.index("--rep") + 1]))
    else: {"ann": stage_ann, "dim": stage_dim, "residuals": stage_residuals, "agg_sampling": agg_sampling}[c]()
