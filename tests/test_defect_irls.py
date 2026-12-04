"""bench/si_qoi_uq/defect_irls on small synthetic problems: every leave-out route against explicit refits, the intercept
row, the chunked QR, and the stopping/selection rule. numpy/scipy only (no ace-jax)."""
import numpy as np
import pytest

from bench.si_qoi_uq.defect_irls.engine import Engine, Problem, SetSpec
from bench.si_qoi_uq.defect_irls.linalg import complement_r, intercept_weights, qr_r, solve_r, woodbury


def _ridge(blocks, lam):
    A = np.diag(lam).astype(float)
    b = np.zeros(len(lam))
    for X, y, w in blocks:
        Xw = X * w[:, None]
        A += Xw.T @ Xw
        b += Xw.T @ (y * w)
    return np.linalg.solve(A, b)


def test_qr_chunks_and_solve():
    rng = np.random.default_rng(0)
    p = 9
    lam = rng.uniform(0.1, 1, p)
    X, y, w = rng.normal(size=(500, p)), rng.normal(size=500), rng.uniform(0.5, 2, 500)
    R0 = qr_r([(np.diag(np.sqrt(lam)), np.zeros(p), np.ones(p)), (X, y, w)], p, chunk=37)
    th, R = solve_r(R0)
    assert np.allclose(th, _ridge([(X, y, w)], lam), atol=1e-10)
    idx = np.arange(0, 500, 3)                              # index-array blocks
    th2, _ = solve_r(qr_r([(np.diag(np.sqrt(lam)), np.zeros(p), np.ones(p)), (X, y, w, idx)], p, chunk=11))
    assert np.allclose(th2, _ridge([(X[idx], y[idx], w[idx])], lam), atol=1e-10)


def test_complement_r():
    rng = np.random.default_rng(4)
    p = 7
    lam = rng.uniform(0.1, 1, p)
    base = qr_r([(np.diag(np.sqrt(lam)), np.zeros(p), np.ones(p))], p)
    parts = [(rng.normal(size=(n, p)), rng.normal(size=n), np.ones(n)) for n in (5, 20, 3, 9)]
    comp, full = complement_r(base, [qr_r([b], p) for b in parts])
    assert np.allclose(solve_r(full)[0], _ridge(parts, lam), atol=1e-10)
    for i, R in enumerate(comp):
        assert np.allclose(solve_r(R)[0], _ridge(parts[:i] + parts[i + 1:], lam), atol=1e-10)


def test_woodbury():
    rng = np.random.default_rng(1)
    p, k = 12, 4
    lam = rng.uniform(0.1, 1, p)
    X, y = rng.normal(size=(200, p)), rng.normal(size=200)
    th, R = solve_r(qr_r([(np.diag(np.sqrt(lam)), np.zeros(p), np.ones(p)), (X, y, np.ones(200))], p))
    Xn, yn = rng.normal(size=(2, p)), rng.normal(size=2)      # remove k rows, add 2 new ones
    ref = _ridge([(X[k:], y[k:], np.ones(200 - k)), (Xn, yn, np.ones(2))], lam)
    got = woodbury(th, R, np.vstack([X[:k], Xn]), np.concatenate([y[:k], yn]), np.concatenate([-np.ones(k), np.ones(2)]))
    assert np.allclose(got, ref, atol=1e-9)


def test_intercept_weights():
    rng = np.random.default_rng(2)
    x, r = rng.uniform(0, 1, 40), rng.normal(size=40)
    assert np.isclose(intercept_weights(x) @ r, np.polyfit(x, r, 1)[1])


def _problem(seed=3, p=10):
    """Configs 0..N-1 each with an E row and some F rows (fixed); two defect types in runs of frames with D rows
    (paired with bulk configs) and, for type 'a', V rows; guard configs; a shared bias in the D targets."""
    rng = np.random.default_rng(seed)
    lam = rng.uniform(0.05, 0.5, p)
    nf = 3
    runs = {"a": [[0, 1, 2], [3, 4], [5, 6, 7]], "b": [[8, 9], [10, 11, 12], [13]]}
    guard = [20, 21, 22, 23]
    N = 24
    nat = rng.integers(4, 9, N)
    Efix = rng.normal(size=(N, p))
    yE = Efix @ rng.normal(size=p) + 0.05 * rng.normal(size=N)
    Ffix = rng.normal(size=(N, nf, p))
    yF = rng.normal(size=(N, nf))
    wE, wF = rng.uniform(0.5, 1.5, N), rng.uniform(0.5, 1.5, (N, nf))
    cfgs = [c for t in runs for r in runs[t] for c in r]
    typ = {c: t for t in runs for r in runs[t] for c in r}
    PD = rng.normal(size=(len(cfgs), p))
    x = rng.uniform(0, 1, len(cfgs))
    yD = PD @ rng.normal(size=p) + 0.4 + 0.3 * x
    va = [c for c in cfgs if typ[c] == "a"]
    PVv = rng.normal(size=(2 * len(va), p))
    yVv = rng.normal(size=2 * len(va))
    groups = [("E_a", "E", "a"), ("E_b", "E", "b"), ("V_a", "V", "a")]
    PV = np.vstack([PD, PVv])
    yV = np.concatenate([yD, yVv])
    wV = np.concatenate([np.full(len(cfgs), 0.3), np.full(len(PVv), 0.2)])
    kindV = np.array(["D"] * len(cfgs) + ["V"] * len(PVv))
    groupV = np.array([0 if typ[c] == "a" else 1 for c in cfgs] + [2] * len(PVv))
    cfgV = np.array(cfgs + [c for c in va for _ in range(2)])
    xV = np.concatenate([x, np.full(len(PVv), np.nan)])
    scaleV = np.concatenate([np.ones(len(cfgs)), np.full(len(PVv), 7.0)])

    def fixed_rows(cs):
        cs = np.asarray(cs)
        X = np.concatenate([Efix[cs], Ffix[cs].reshape(-1, p)])
        y = np.concatenate([yE[cs], yF[cs].ravel()])
        w = np.concatenate([wE[cs], wF[cs].ravel()])
        return X, y, w, np.array(["E"] * len(cs) + ["F"] * (nf * len(cs)))
    allX, ally, allw, _ = fixed_rows(np.arange(N))

    def fixed_R_without(cs):
        keep = ~np.isin(np.concatenate([np.arange(N), np.repeat(np.arange(N), nf)]), cs)
        return qr_r([(np.diag(np.sqrt(lam)), np.zeros(p), np.ones(p)), (allX[keep], ally[keep], allw[keep])], p)
    clusters = [{"cfgs": r, "kind": "defect", "dtype": t} for t in runs for r in runs[t]] + \
        [{"cfgs": [g], "kind": "guard", "dtype": None} for g in guard]
    P = Problem(p=p, fixed_R_without=fixed_R_without, PV=PV, yV=yV, wV=wV, kindV=kindV, groupV=groupV, cfgV=cfgV, xV=xV, scaleV=scaleV, groups=groups,
                clusters=clusters, fixed_rows=fixed_rows, nat=nat)
    return P, lam, (allX, ally, allw), fixed_rows


def _explicit_heldout(eng, P, lam, fixed, fixed_rows, st):
    """Held-out residuals by explicit refits: every row of the cluster dropped, Z rows rebuilt without it."""
    allX, ally, allw = fixed
    cfg_fixed = np.concatenate([np.repeat(np.arange(len(P.nat)), 1), np.repeat(np.arange(len(P.nat)), 3)])
    r = np.full(len(P.yV), np.nan)
    for ci, c in enumerate(P.clusters):
        keep_f = ~np.isin(cfg_fixed, c["cfgs"])
        m = st["mD"][P.groupV]
        keep_v = (~np.isin(P.cfgV, c["cfgs"])) & (m > 0)
        blocks = [(allX[keep_f], ally[keep_f], allw[keep_f]), (P.PV[keep_v], P.yV[keep_v], P.wV[keep_v] * m[keep_v])]
        drop = np.flatnonzero(P.run_of_row == ci)
        for gi in np.flatnonzero(st["mZ"] > 0):
            u, y, wz = eng.zrow(gi, drop)
            blocks.append((u[None], np.array([y]), np.array([wz * st["mZ"][gi]])))
        th = _ridge(blocks, lam)
        rows = np.flatnonzero(P.run_of_row == ci)
        r[rows] = P.yV[rows] - P.PV[rows] @ th
    return r


@pytest.mark.parametrize("rows", ["diff", "zeroT"])
def test_heldout_matches_explicit_refits(rows):
    P, lam, fixed, fixed_rows = _problem()
    eng = Engine(P, log=lambda *a: None, qr_all_below=0)
    assert eng._big and eng._small                        # both routes exercised
    st = eng.state({"E_a": 2.0, "E_b": 3.0, "V_a": 1.5}, rows, None)
    if rows == "zeroT":
        st["mD"][:2] = 0.7                                 # D rows and Z rows together
    th, R = eng.solve(st)
    rV, guard, routes = eng.heldout(st, th, R)
    assert set(routes) == {"qr", "woodbury"}
    ref = _explicit_heldout(eng, P, lam, fixed, fixed_rows, st)
    assert np.allclose(rV, ref, atol=1e-8)


def test_zrow_is_the_intercept_of_the_residuals():
    P, *_ = _problem()
    eng = Engine(P, log=lambda *a: None, qr_all_below=0)
    th = np.random.default_rng(5).normal(size=P.p)
    for gi in (0, 1):
        rows, c = eng.c_int[gi]
        u, y, _ = eng.zrow(gi)
        r = P.yV[rows] - P.PV[rows] @ th
        assert np.isclose(y - u @ th, np.polyfit(P.xV[rows], r, 1)[1])


def test_run_set_rule():
    P, *_ = _problem()
    eng = Engine(P, log=lambda *a: None, qr_all_below=0)
    spec = SetSpec(name="t", groups=["E_a", "E_b"], tol={"E_a": 0.01, "E_b": 0.01}, rows="zeroT", max_iter=8)
    res, th = eng.run_set(spec)
    h = res["history"]
    assert len(th) == len(h)
    assert all(min(hh["mult"].values()) >= 1 - 1e-12 for hh in h)       # one-sided
    for L, i in res["selected"].items():
        adm = [x for x in h if x["G"] <= 1 + float(L)]
        assert i == min(adm, key=lambda x: x["S"])["index"]
    g = SetSpec(name="g", groups=["E_a", "E_b"], tol={"E_a": 0.01, "E_b": 0.01}, rows="diff", grid=[1, 4])
    rg, thg = eng.run_set(g)
    assert [x["iter"] for x in rg["history"]] == [1, 4] and len(thg) == 2
    d = SetSpec(name="d", groups=["E_a", "E_b"], tol={"E_a": 0.01, "E_b": 0.01}, rows="diff", grid=[{"E_a": 4, "E_b": 4}, {"E_a": 2}])
    rd, thd = eng.run_set(d)                                         # per-group grid points
    assert [x["iter"] for x in rd["history"]] == [0, 1] and np.allclose(thd[0], thg[1])
    assert rd["history"][1]["mult"] == {"E_a": 2.0, "E_b": 1.0}
    hb = SetSpec(name="h", groups=["E_b"], tol={"E_b": 0.01}, rows="zeroT", holdout="a", max_iter=2)
    st = eng.state({"E_b": 2.0}, "zeroT", "a")
    assert st["mD"][0] == 0 and st["mZ"][0] == 0 and st["mZ"][1] == 2.0
    eng.run_set(hb)


def test_ref_matrix():
    from bench.si_qoi_uq.defect_irls.reference import ref_matrix
    rng = np.random.default_rng(7)
    n = 60
    types = np.array(["dia"] * 50 + ["interstitial"] * 4 + ["vacancy"] * 4 + ["liq"] * 2, dtype=object)
    nat = np.concatenate([rng.choice([2, 16, 54, 128], 50), [217] * 4, [215, 215, 63, 63], [64, 64]])
    vol = nat * rng.uniform(19.5, 21, n)
    x = rng.uniform(0.05, 1.0, n)
    q = np.flatnonzero(np.isin(types, ["interstitial", "vacancy"]))
    for ref in ("pair", "knn"):
        C = ref_matrix((types[q], nat[q], vol[q], x[q]), (types, nat, vol, x), ref=ref, k=5)
        assert np.allclose(C @ nat, nat[q])                          # per-atom scaling: sum_k c_ik N_k = N_i
        assert set(np.unique(C.indices)) <= set(np.flatnonzero(types == "dia"))
    C = ref_matrix((types[q], nat[q], vol[q], x[q]), (types, nat, vol, x), ref="knn", k=5)
    assert (np.diff(C.indptr) == 5).all() and np.all(nat[C.indices] >= 54)
    bulk = np.flatnonzero(types == "dia")                         # pair = analysis/diff_rows.pair's metric
    Cp = ref_matrix((types[q], nat[q], vol[q], x[q]), (types, nat, vol, x), ref="pair")
    for r, i in enumerate(q):
        d = np.abs(vol[bulk] / nat[bulk] - vol[i] / nat[i]) / 0.3 + np.abs(x[bulk] - x[i]) / 0.1
        assert Cp.indices[Cp.indptr[r]] == bulk[np.argmin(d)]
    Cn = ref_matrix((types[q], nat[q], vol[q], x[q]), (types, nat, vol, x), ref="none")
    assert Cn.shape == (len(q), n) and Cn.nnz == 0                   # no reference: the rows are the defect energies


def test_ratio_floor_and_first_feasible():
    mt = {"g": {"bias": 0.02, "bias_se": 0.08}}
    assert Engine.ratio(mt, "g", "E", "bias", True, 0.05) == 1.0      # within an unresolvable se: met, no chasing
    mt = {"g": {"bias": 0.20, "bias_se": 0.08}}
    assert np.isclose(Engine.ratio(mt, "g", "E", "bias", True, 0.05), 0.20 / 0.08)
    mt = {"g": {"bias": 0.03, "bias_se": 0.01}}
    assert np.isclose(Engine.ratio(mt, "g", "E", "bias", True, 0.05), 0.03 / 0.05)
    P, *_ = _problem()
    eng = Engine(P, log=lambda *a: None, qr_all_below=0)
    spec = SetSpec(name="f", groups=["E_a", "E_b"], tol={"E_a": 0.2, "E_b": 0.2}, target="bias", rows="diff",
                   max_iter=6, select="first_feasible")
    res, th = eng.run_set(spec)
    h = res["history"]
    for L, i in res["selected_first"].items():
        adm = [x for x in h if x["G"] <= 1 + float(L)]
        feas = [x for x in adm if max(x["rho_heldout"].values()) <= 1]
        assert i == (feas[0]["index"] if feas else min(adm, key=lambda x: x["S"])["index"])
    assert res["selected"] == res["selected_first"] and res["primary"] == res["selected_first"]["0.10"]


def test_split_virial_rows_is_a_rotation():
    """Rotating each config's 6 virial rows (equal weights) by VSPLIT keeps every weighted residual norm, so the fit is
    unchanged at equal multipliers; the vol row is (xx+yy+zz)/sqrt3."""
    from bench.si_qoi_uq.defect_irls.data import VSPLIT, split_virial_rows
    rng = np.random.default_rng(7)
    n, p = 4, 5
    V, y, c = rng.normal(size=(6 * n, p)), rng.normal(size=6 * n), np.repeat(np.arange(n) + 10, 6)
    Vr, yr, part = split_virial_rows(V, y, c)
    assert np.allclose(VSPLIT @ VSPLIT.T, np.eye(6))
    th = rng.normal(size=p)
    for i in range(n):
        s = slice(6 * i, 6 * i + 6)
        assert np.isclose(np.sum((y[s] - V[s] @ th) ** 2), np.sum((yr[s] - Vr[s] @ th) ** 2))
        assert np.isclose(yr[6 * i], y[6 * i:6 * i + 3].sum() / np.sqrt(3))
    assert list(part[:6]) == ["vol"] + ["dev"] * 5
    with pytest.raises(ValueError):
        split_virial_rows(V[:-1], y[:-1], c[:-1])


def test_pressure_weights_reproduce_polynomials():
    from bench.si_qoi_uq.defect_irls.data import pressure_weights
    rng = np.random.default_rng(8)
    v = rng.uniform(19.3, 21.5, 30)
    vh = np.array([20.0, 20.85, 21.4])
    a = pressure_weights(vh, v, deg=2)
    assert np.allclose(a.sum(1), 1)
    f = lambda x: 3.0 - 4.7 * (x - 20.4) + 0.8 * (x - 20.4) ** 2
    assert np.allclose(a @ f(v), f(vh))


def test_whole_cell_multiplier_matches_explicit_refits():
    """State mW scales every fixed row (E, F) and every V row of the defect cells of a type; the held-out residuals
    (complement factors rebuilt) must equal explicit refits with those rows scaled."""
    P, lam, fixed, fixed_rows = _problem()
    eng = Engine(P, log=lambda *a: None, qr_all_below=0, defect_leaves=True)
    assert all(ci in eng._big for ci, c in enumerate(P.clusters) if c["kind"] == "defect")
    typ = {c: cl["dtype"] for cl in P.clusters if cl["kind"] == "defect" for c in cl["cfgs"]}
    mW = {"a": 3.0, "b": 0.5}
    st = eng.state({"E_a": 2.0, "V_a": 1.5}, "diff", None, mW)
    th, R = eng.solve(st)
    rV, guard, routes = eng.heldout(st, th, R)
    allX, ally, allw = fixed
    nat = len(P.nat)
    cfg_fixed = np.concatenate([np.arange(nat), np.repeat(np.arange(nat), 3)])
    sc = np.array([mW.get(typ.get(int(c)), 1.0) for c in cfg_fixed])
    m = st["mD"][P.groupV]
    assert np.isclose(m[P.kindV == "V"][0], 1.5 * 3.0)      # V rows of type a: group x whole-cell multiplier
    ref = np.full(len(P.yV), np.nan)
    for ci, c in enumerate(P.clusters):
        keep_f = ~np.isin(cfg_fixed, c["cfgs"])
        keep_v = (~np.isin(P.cfgV, c["cfgs"])) & (m > 0)
        thc = _ridge([(allX[keep_f], ally[keep_f], allw[keep_f] * sc[keep_f]), (P.PV[keep_v], P.yV[keep_v], P.wV[keep_v] * m[keep_v])], lam)
        rows = np.flatnonzero(P.run_of_row == ci)
        ref[rows] = P.yV[rows] - P.PV[rows] @ thc
    assert np.allclose(rV, ref, atol=1e-8)
    full = _ridge([(allX, ally, allw * sc), (P.PV[m > 0], P.yV[m > 0], P.wV[m > 0] * m[m > 0])], lam)
    assert np.allclose(th, full, atol=1e-8)
    st1 = eng.state({"E_a": 2.0, "V_a": 1.5}, "diff", None, {})   # back to unit cells: factors rebuilt again
    th1, _ = eng.solve(st1)
    m1 = st1["mD"][P.groupV]
    assert np.allclose(th1, _ridge([(allX, ally, allw), (P.PV[m1 > 0], P.yV[m1 > 0], P.wV[m1 > 0] * m1[m1 > 0])], lam), atol=1e-8)
    with pytest.raises(RuntimeError):
        Engine(P, log=lambda *a: None, qr_all_below=0).solve(st)


def test_grid_whole_cell_keys():
    P, *_ = _problem()
    eng = Engine(P, log=lambda *a: None, qr_all_below=0, defect_leaves=True)
    spec = SetSpec(name="w", groups=["V_a"], tol={"V_a": 1.0}, target="bias", grid=[{"W": 2.0}, {"W_a": 3.0, "V_a": 2.0}])
    res, th = eng.run_set(spec)
    assert [h["mW"] for h in res["history"]] == [{"a": 2.0, "b": 2.0}, {"a": 3.0}]
    assert np.isclose(res["history"][1]["mult"]["V_a"], 2.0)
    bad = SetSpec(name="x", groups=["V_a"], tol={"V_a": 1.0}, target="bias", grid=[{"E_b": 2.0}])
    with pytest.raises(ValueError):
        eng.run_set(bad)


def test_harness_name_is_content_addressed(tmp_path):
    """Two different fits never share a harness name (the harness skips names that already have results)."""
    from bench.si_qoi_uq.defect_irls.qoi import harness_name
    out, th, e0 = tmp_path / "knn_grid", np.arange(5.0), np.array([-158.5])
    a, b = tmp_path / "o4d20" / "model.npz", tmp_path / "o3d12" / "model.npz"
    n = harness_name(out, "knn_grid_0", th, e0, a)
    assert n.startswith("dirls_knn_grid_knn_grid_0_")
    assert n == harness_name(out, "knn_grid_0", th.copy(), e0.copy(), a)
    assert n != harness_name(out, "knn_grid_0", th, e0, b)                       # same set and theta, other model
    assert n != harness_name(out, "knn_grid_0", th + 1e-12, e0, a)
    assert n != harness_name(out, "knn_grid_0", th, e0 + 1e-12, a)


def test_cr3_factor_is_the_delete_one_cluster_jackknife():
    """L L^T = (C-1)/C sum_c (d_c - dbar)(d_c - dbar)^T with d_c = theta - theta_(-c) from explicit refits."""
    import scipy.linalg as sla

    from bench.si_qoi_uq.defect_irls.cr3 import cr3_factor
    rng = np.random.default_rng(5)
    p, sizes = 7, [3, 1, 5, 2, 4, 6, 2, 3]
    lam = rng.uniform(0.1, 1.0, p)
    blocks = [(rng.normal(size=(n, p)), rng.normal(size=n), rng.uniform(0.5, 2, n)) for n in sizes]
    th = _ridge(blocks, lam)
    R = sla.cholesky(np.diag(lam) + sum((X * w[:, None]).T @ (X * w[:, None]) for X, y, w in blocks), lower=False)
    L, b_rel = cr3_factor(R, th, [(X * w[:, None], y * w) for X, y, w in blocks], len(blocks), chunk=6)
    d = np.array([th - _ridge(blocks[:c] + blocks[c + 1:], lam) for c in range(len(blocks))])
    d -= d.mean(0)
    C = len(blocks)
    np.testing.assert_allclose(L @ L.T, (C - 1) / C * d.T @ d, rtol=1e-8, atol=1e-12)
    assert b_rel < 1e-10


def test_problem_jackknife_matches_engine_and_explicit_refits():
    """On the toy problem: theta is the engine's fit at the same multipliers, and every cluster (a config's fixed rows
    plus the variable rows it owns) gives the explicit leave-one-config-out refit."""
    from bench.si_qoi_uq.defect_irls.cr3 import problem_jackknife, var_mult
    P, lam, (allX, ally, allw), fixed_rows = _problem()
    mult = {"E_a": 3.0, "E_b": 1.5, "V_a": 2.0}
    eng = Engine(P, log=lambda *s: None)
    th_e, _ = eng.solve(eng.state(mult, "diff", None))
    th, _, L, b_rel = problem_jackknife(P, mult, chunk=7)
    np.testing.assert_allclose(th, th_e, rtol=1e-9, atol=1e-12)
    assert b_rel < 1e-10
    m = var_mult(P.groups, P.gid, mult)[P.groupV]
    live = np.flatnonzero(m > 0)
    C = len(P.nat)
    d = []
    for c in range(C):
        keep = [x for x in range(C) if x != c]
        X, y, w, _ = fixed_rows(keep)
        r = live[P.cfgV[live] != c]
        d.append(th - _ridge([(X, y, w), (P.PV[r], P.yV[r], P.wV[r] * m[r])], lam))
    d = np.array(d)
    d -= d.mean(0)
    np.testing.assert_allclose(L @ L.T, (C - 1) / C * d.T @ d, rtol=1e-7, atol=1e-12)
    np.testing.assert_array_equal(var_mult(P.groups, P.gid, {}), [0.0, 0.0, 1.0])     # the benchmark: D off, V at 1


def test_stopse_replay_extend_and_jackknife():
    """stopse: the replay reproduces a run's path (S, G, theta, multipliers), extending it equals running it longer,
    the delete-one-run scores equal a hand computation, and the stopping rule picks as specified."""
    from bench.si_qoi_uq.defect_irls.engine import score_of
    from bench.si_qoi_uq.defect_irls.stopse import delete_one_run, jack_se, replay, rule, runs_of, standard_errors
    P, *_ = _problem()
    eng = Engine(P, log=lambda *a: None, qr_all_below=0)
    tol = {"E_a": 0.01, "E_b": 0.01, "V_a": 0.05}
    spec = SetSpec(name="t", groups=["E_a", "E_b", "V_a"], tol=tol, target="mean_abs", rows="diff", gamma=0.25, max_iter=6,
                   patience=99, delta=0.0, guard_stop=99.0, tol_w=0.0)
    res, th = eng.run_set(spec)
    h = res["history"]
    assert len(h) == 7
    recs = replay(eng, spec, h[:4], extend=3, thetas=th, log=lambda *a: None)
    assert [r["source"] for r in recs] == ["replayed"] * 4 + ["extended"] * 3
    for r, hh in zip(recs, h):
        assert np.isclose(r["S"], hh["S"], rtol=1e-10) and np.isclose(r["G"], hh["G"], rtol=1e-10)
        assert np.allclose(r["mult"], [hh["mult"][g] for g in spec.groups], rtol=1e-10)
        assert np.allclose(r["theta"], th[hh["index"]], rtol=1e-8, atol=1e-10)
    runs = runs_of(P, spec.groups)
    assert runs == sorted(i for i, c in enumerate(P.clusters) if c["kind"] == "defect")
    tv = np.array([tol[g] for g in spec.groups])
    S_m, rho_m = delete_one_run(eng, recs[2]["rV"], spec.groups, ["E", "E", "V"], tv, "mean_abs", True, runs)
    for i, c in enumerate(runs):
        rho = []
        for g, t in tol.items():
            rows = (P.groupV == P.gid[g]) & (P.run_of_row != c)
            rho.append(np.mean(np.abs(recs[2]["rV"][rows] * P.scaleV[rows])) / t)
        assert np.allclose(rho_m[i], rho, rtol=1e-12) and np.isclose(S_m[i], np.sqrt(np.mean(np.square(rho))), rtol=1e-12)
    full = score_of(eng.metrics(recs[2]["rV"]), spec.groups, ["E", "E", "V"], tv, "mean_abs", True)[0]
    assert np.isclose(full, recs[2]["S"], rtol=1e-12)
    v = np.array([1.0, 2.0, 4.0])
    assert np.isclose(jack_se(v), np.sqrt(2 / 3 * np.sum((v - v.mean()) ** 2)))
    S, G = [10, 9, 8.5, 8.4, 8.45, 8.3], [1.0, 1.02, 1.05, 1.08, 1.11, 1.2]
    assert rule(S, G, 0.10) == (4, 3, "guard") and rule(S, G, 0.15) == (4, 3, "overfitting") and rule(S, G, 0.05) == (3, 2, "guard")
    assert rule([3, 2, 1], [1, 1, 1], 0.1) == (None, 2, None)
    se = standard_errors(eng, spec, recs)
    assert len(se["per_iter"]) == len(recs) and se["runs"] == len(runs) and set(se["limits"]) == {"0.05", "0.10", "0.15"}
    assert all(p["se_S"] > 0 for p in se["per_iter"])


def test_problem_jackknife_by_runs():
    """by='runs': each defect run is one cluster, every other config its own; L L^T is the delete-one-cluster jackknife
    of explicit refits."""
    from bench.si_qoi_uq.defect_irls.cr3 import problem_jackknife, var_mult
    P, lam, _, fixed_rows = _problem()
    mult = {"E_a": 3.0, "E_b": 1.5, "V_a": 2.0}
    th, _, L, b_rel = problem_jackknife(P, mult, chunk=7, by="runs")
    assert b_rel < 1e-10
    m = var_mult(P.groups, P.gid, mult)[P.groupV]
    live = np.flatnonzero(m > 0)
    C = len(P.nat)
    runs = [list(cl["cfgs"]) for cl in P.clusters if cl["kind"] == "defect"]
    inrun = {c for r in runs for c in r}
    groups = runs + [[c] for c in range(C) if c not in inrun]
    d = []
    for g in groups:
        keep = [x for x in range(C) if x not in g]
        X, y, w, _ = fixed_rows(keep)
        r = live[~np.isin(P.cfgV[live], g)]
        d.append(th - _ridge([(X, y, w), (P.PV[r], P.yV[r], P.wV[r] * m[r])], lam))
    d = np.array(d)
    d -= d.mean(0)
    G = len(groups)
    assert L.shape[1] == G < C
    np.testing.assert_allclose(L @ L.T, (G - 1) / G * d.T @ d, rtol=1e-7, atol=1e-12)
