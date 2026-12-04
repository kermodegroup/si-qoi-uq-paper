"""The paper's uncertainty intervals for a reweighted defect_irls fit, by the paper's own method and code
(bench/si_qoi_uq: run.py stage_samples, diagnostics.test_scores / scales, propagate.delta_rows, assemble.model_tables),
so they compare directly with its headline (method CR3-headline, scale lam_F).

factor    CR3, the delete-one-configuration jackknife of the fit's own weighted system. One cluster = one training
          configuration with all its rows: E, F and V, plus the variable rows it owns (a defect cell's difference row
          and its virials; the bulk references of a difference row keep their own clusters, as in analysis/si_cr3.py).
          d_c = A^-1 X_c^T (I - H_cc)^-1 e_c is the exact theta - theta_(-c), and (C-1)/C sum_c (d_c - dbar)(d_c -
          dbar)^T = L L^T. Then: lam_E/F/V/pool on the held-out test split (diagnostics.test_scores and scales, rows
          that vanish by site symmetry dropped); the delta-method sigma |L^T g| of every smooth QoI
          (propagate.delta_rows, from the mean model's own relaxed harness frames); and K = 200 members theta + L xi
          drawn at lam = 1 (run.py: seed 20261031) for the harness.
          --clusters runs: every defect MD run (the leave-one-run-out folds of data.load, scheme "runs") is one cluster
          with all its configurations, every other configuration its own cluster (the frames of one run are not
          independent). The paper and the default use one cluster per configuration.
assemble  per QoI the paper's headline (section 4c, assemble.model_tables): sigma = the delta sigma, or the lam = 1
          committee SD (>= 50 finished members, ddof 1) where the two differ by more than 10 % or there is no delta
          row; times lam_F; interval Q_hat +- 1.96 sigma around the mean model's harness value; covered when
          |Q_hat - DFT| <= 1.96 sigma.

    python -m bench.si_qoi_uq.defect_irls.cr3 factor RUN_DIR SET_DIR SPEC OUT_DIR --rows-cache ROWS --test TEST_XYZ \\
        --mean-samples SET_DIR/samples_<tag>.npz [--clusters configs|runs]
    python -m bench.si_qoi_uq.defect_irls.cr3 assemble OUT_DIR/<tag>.json
SPEC: SET:IT (history index IT of set SET in SET_DIR/defect_irls.json) or benchmark. --mean-samples: the samples file
of the harness run of that fit (defect_irls.qoi writes it), whose relaxed frames the delta rows use.
"""
import argparse
import hashlib
import json
import pathlib
import time

import numpy as np
import scipy.linalg as sla

K, SEED = 200, 20261031             # run.py: K and the seed of the CR3 committee


def var_mult(groups, gid, mult):
    """Per-group multiplier of the variable rows for difference-row sets, as Engine.state (rows "diff", no holdout,
    no whole-cell multipliers): V rows 1 unless reweighted, D and P rows off unless reweighted."""
    m = np.array([1.0 if kd == "V" else 0.0 for _, kd, _ in groups])
    for nm, v in mult.items():
        m[gid[nm]] = v
    return m


def cr3_factor(R, theta, clusters, C, chunk=20000):
    """(L (p, C), b_rel) for the weighted ridge fit theta with normal matrix A = R^T R (R upper triangular, p x p).
    clusters: an iterable of C weighted row blocks (Xw, yw), every data row in exactly one (prior rows in none).
    Sigma_CR3 = L L^T. b_rel: |sum_c Xw^T yw - A theta| / |A theta|, zero when the blocks are exactly the data."""
    p = len(theta)
    U = np.zeros((p, C))
    b = np.zeros(p)
    buf = []

    def flush():
        Z = sla.solve_triangular(R, np.vstack([x for _, x, _ in buf]).T, trans="T", check_finite=False)
        o = 0
        for c, Xw, yw in buf:
            Zc = Z[:, o:o + len(yw)]
            e = yw - Xw @ theta
            U[:, c] = Xw.T @ np.linalg.solve(np.eye(len(yw)) - Zc.T @ Zc, e)       # PRESS residuals
            o += len(yw)
        buf.clear()

    n = 0
    for c, (Xw, yw) in enumerate(clusters):
        b += Xw.T @ yw
        if len(yw):
            buf.append((c, Xw, yw))
            n += len(yw)
        if n >= chunk:
            flush()
            n = 0
    if buf:
        flush()
    At = R.T @ (R @ theta)
    D = sla.solve_triangular(R, sla.solve_triangular(R, U, trans="T", check_finite=False), check_finite=False)
    D -= D.mean(1, keepdims=True)
    return D * np.sqrt((C - 1) / C), float(np.linalg.norm(b - At) / np.linalg.norm(At))


def problem_jackknife(P, mult, chunk=20000, by="configs"):
    """(theta, R, L, b_rel) of the difference-row fit of Problem P at group multipliers `mult` (Engine.state's rule);
    A = R^T R is its normal matrix. by="configs": one cluster per training configuration (the paper's CR3); by="runs":
    every defect MD run of P.clusters (kind "defect") is one cluster with all its configurations, every other
    configuration its own cluster (the frames of one run are not independent)."""
    from .linalg import solve_r
    m = var_mult(P.groups, P.gid, mult)[P.groupV]
    live = m > 0
    mw = P.wV * m
    theta, R = solve_r(P.fixed_R_without([]), P.PV[live] * mw[live, None], P.yV[live] * mw[live], P.p)
    C = len(P.nat)
    own = [[] for _ in range(C)]
    for r in np.flatnonzero(live):
        own[int(P.cfgV[r])].append(r)

    if by == "configs":
        groups = [[c] for c in range(C)]
    elif by == "runs":
        runs = [sorted(int(x) for x in cl["cfgs"]) for cl in P.clusters if cl["kind"] == "defect"]
        inrun = {c for r in runs for c in r}
        groups = runs + [[c] for c in range(C) if c not in inrun]
    else:
        raise ValueError(by)

    def blocks():
        for cs in groups:
            X, y, w, _ = P.fixed_rows(cs)
            r = np.asarray([x for c in cs for x in own[c]], int)
            yield (np.vstack([X * w[:, None], P.PV[r] * mw[r, None]]), np.concatenate([y * w, P.yV[r] * mw[r]]))

    L, b_rel = cr3_factor(R, theta, blocks(), len(groups), chunk)
    return theta, R, L, b_rel


def cmd_factor(a):
    import jax
    jax.config.update("jax_enable_x64", True)
    from ..diagnostics import scales, test_scores
    from ..harness import save_samples
    from ..linear import LinearACE
    from ..propagate import delta_rows
    from .data import load

    t0 = time.time()

    def log(*s):
        print(f"[{time.time() - t0:7.0f} s]", *s, flush=True)

    res = json.load(open(a.set_dir / "defect_irls.json"))
    if a.spec == "benchmark":
        label, mult, th_ref = "benchmark", {}, np.load(a.set_dir / "theta_benchmark.npy")
    else:
        nm, it = a.spec.split(":")
        h = res["sets"][nm]["history"][int(it)]
        plan_set = next(s for s in json.load(open(a.set_dir / "plan.json"))["sets"] if s["name"] == nm)
        if h["index"] != int(it) or plan_set.get("rows", "diff") != "diff" or plan_set.get("holdout") or h.get("mW"):
            raise SystemExit(f"{a.spec}: only difference-row iterates without holdout or whole-cell multipliers")
        label, mult, th_ref = f"{nm}_{it}", h["mult"], np.load(a.set_dir / f"thetas_{nm}.npy")[int(it)]
    a.out.mkdir(parents=True, exist_ok=True)
    log(f"{a.run.name} {a.set_dir} {a.spec}: multipliers {mult}; data {res['data']}")
    if a.clusters == "runs" and res["data"].get("scheme", "runs") != "runs":
        raise SystemExit("--clusters runs needs the run's validation folds to be the MD runs (scheme 'runs')")
    P, _ = load(a.run, a.out, log, rows_cache=a.rows_cache, **res["data"])

    th_r, R, L, b_rel = problem_jackknife(P, mult, by=a.clusters)
    log(f"jackknife clusters: {a.clusters} ({L.shape[1]} columns)")
    # The engine solved the same rows by another QR route; at cond(A) ~ 1e10 the coefficients differ at ~1e-6 along
    # ill-determined directions while the fit does not: compare in the fit's own metric |R d| / |R theta|.
    rel = float(np.linalg.norm(th_r - th_ref) / np.linalg.norm(th_ref))
    relA = float(np.linalg.norm(R @ (th_r - th_ref)) / np.linalg.norm(R @ th_ref))
    log(f"rebuilt vs the stored fit: coefficients {rel:.2e}, fit metric {relA:.2e}; rows check {b_rel:.2e}; L {L.shape}")
    if relA > 1e-8 or rel > 1e-3 or b_rel > 1e-8:
        raise SystemExit("the rebuilt system is not the stored fit")
    theta = th_ref                                       # the fit the harness evaluated: centre, delta rows, test z
    del R

    lin = LinearACE(a.run / "model.npz")
    th_b = np.load(a.set_dir / "theta_benchmark.npy")
    if len(th_b) == lin.len_readout + lin.NZ:            # as defect_irls.qoi: E0 columns, E0_pre from the benchmark
        lin.e0_cols, lin.p = True, len(th_b)
        lin.E0_pre = np.asarray(lin.model.E0, np.float64) - th_b[lin.len_readout:]
    if len(theta) != lin.p:
        raise SystemExit(f"theta width {len(theta)} vs the model's {lin.p}")
    lin.theta_hat = theta
    ms = np.load(a.mean_samples)
    mean_name = f"SIQ_{ms['tag']}"
    mrel = float(np.linalg.norm(ms["theta_mean"] - theta) / np.linalg.norm(theta))
    log(f"mean harness run {mean_name}: theta relative {mrel:.2e}")
    if mrel > 1e-12 or not np.allclose(ms["E0_pre"], lin.E0_pre, rtol=0, atol=1e-10):
        raise SystemExit("the mean harness run is not this fit")

    ts = test_scores(lin, {"cr3": L}, xyz=str(a.test), log=log)
    _, lam = scales(ts, "cr3")
    log(f"lam {lam} ({ts['n_dropped']} symmetry-zero test rows dropped)")
    G, checks, extra = delta_rows(lin, mean_name, log=log)
    sd = {k: float(np.linalg.norm(L.T @ g)) for k, g in G.items()}
    for k in sorted(sd):
        q = checks.get(k)
        log(f"  {k:40s} sigma(lam 1) {sd[k]:.4g}" + (f"   Q rows {q[0]:.6g} harness {q[1]:.6g}" if q and q[1] is not None else ""))

    xi = np.random.default_rng(SEED).standard_normal((K, L.shape[1]))
    ths = theta[None] + xi @ L.T
    runs = "_runs" if a.clusters == "runs" else ""
    tag = f"dirls_cr3_{a.run.name}_{label}{runs}_{hashlib.sha256(ths.tobytes()).hexdigest()[:12]}"
    sf = a.out / f"samples_{tag}.npz"
    save_samples(sf, tag, a.run / "model.npz", ths, lin, theta_mean=theta, seed=SEED)
    np.savez(a.out / f"{tag}_factor.npz", L=L, theta=theta, keys=np.array(sorted(G)), G=np.stack([G[k] for k in sorted(G)]))
    out = {"model": a.run.name, "set_dir": str(a.set_dir), "spec": a.spec, "multipliers": mult, "tag": tag,
           "samples": str(sf), "K": K, "seed": SEED, "mean_name": mean_name, "theta_rel_vs_stored": rel, "fit_metric_rel_vs_stored": relA,
           "rows_check": b_rel, "C": int(L.shape[1]), "p": int(L.shape[0]), "lam": lam, "n_dropped": int(ts["n_dropped"]),
           "sigma_delta_lam1": sd, "a0": float(extra["a0"]), "clusters": a.clusters,
           "checks": {k: [None if v[0] is None else float(v[0]), None if v[1] is None else float(v[1]), v[2]]
                      for k, v in checks.items()}, "seconds": time.time() - t0}
    json.dump(out, open(a.out / f"{tag}.json", "w"), indent=1)
    print(a.out / f"{tag}.json")


def cmd_assemble(a):
    from ..assemble import Z95, csd
    from ..propagate import DELTA_TOL, KEYS, PHONON, committee, dft, harness_values, tol_abs
    r = json.load(open(a.json))
    Cm = committee(r["tag"], r["K"])
    Qhat, ref = harness_values(r["mean_name"]), dft()
    lamF = r["lam"]["F"]
    rows = []
    for i, k in enumerate(KEYS):
        s_comm = csd(Cm[:, i])
        s_del = r["sigma_delta_lam1"].get(k)
        flagged = None if (s_del is None or not s_comm) else bool(abs(s_del / s_comm - 1) > DELTA_TOL)
        hs = s_comm if (flagged or s_del is None) else s_del
        row = {"qoi": k, "Q_hat": float(Qhat[i]), "dft": float(ref[i]), "err": float(Qhat[i] - ref[i]),
               "sigma_delta_lam1": s_del, "sigma_committee_lam1": s_comm, "flagged": flagged,
               "K_ok": int((~np.isnan(Cm[:, i])).sum()), "source": None if hs is None else ("committee" if hs == s_comm else "delta")}
        if hs is not None:
            sig = lamF * hs
            row.update(sigma=sig, half95=Z95 * sig, lo95=Qhat[i] - Z95 * sig, hi95=Qhat[i] + Z95 * sig)
            if k != PHONON and np.isfinite(ref[i]) and sig > 0:
                row.update(tol=tol_abs(k, ref[i]), z=float((Qhat[i] - ref[i]) / sig),
                           cov68=int(abs(Qhat[i] - ref[i]) <= sig), cov95=int(abs(Qhat[i] - ref[i]) <= Z95 * sig))
        rows.append(row)
    cov = [x for x in rows if "cov95" in x]
    summ = {"n": len(cov), "k68": sum(x["cov68"] for x in cov), "k95": sum(x["cov95"] for x in cov), "lam_F": lamF}
    json.dump({"fit": r, "coverage": summ, "rows": rows}, open(a.json.with_name(a.json.stem + "_intervals.json"), "w"),
              indent=1, default=float)
    for x in rows:
        if "half95" in x:
            print(f"{x['qoi']:36s} {x['Q_hat']:11.5g} dft {x['dft']:11.5g} err {x['err']:+10.4g} +- {x['half95']:9.4g} "
                  f"({x['source']}, K {x['K_ok']}) {'covered' if x.get('cov95') else ('MISSED' if 'cov95' in x else '')}")
    print(f"coverage: {summ['k95']}/{summ['n']} at 95 %, {summ['k68']}/{summ['n']} at 68 %, lam_F {lamF:.4g}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("factor")
    f.add_argument("run", type=pathlib.Path)
    f.add_argument("set_dir", type=pathlib.Path)
    f.add_argument("spec")
    f.add_argument("out", type=pathlib.Path)
    f.add_argument("--rows-cache", type=pathlib.Path, required=True)
    f.add_argument("--test", type=pathlib.Path, required=True)
    f.add_argument("--mean-samples", type=pathlib.Path, required=True)
    f.add_argument("--clusters", choices=("configs", "runs"), default="configs",
                   help="jackknife clusters: training configurations (the paper) or whole defect MD runs")
    s = sub.add_parser("assemble")
    s.add_argument("json", type=pathlib.Path)
    a = ap.parse_args()
    cmd_factor(a) if a.cmd == "factor" else cmd_assemble(a)


if __name__ == "__main__":
    main()
