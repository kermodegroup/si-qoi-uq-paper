"""Build the engine's Problem from a benchmark ace-jax BLR run (the o4d20 or o3d12 fit of bench/si_qoi_uq/fits.sh).

Rows are analysis/diff_rows.py's (rows_of). The bulk reference of the difference rows is reference.py's: "pair" (the
old pairing, mostly a 2-atom cell scaled ~108) or "knn" (the mean of the k nearest 54/128-atom bulk cells).
Leave-out clusters: the defect cells grouped into MD runs (runs_of); guard clusters: N_GUARD random non-defect training
configurations that are in no difference row's reference (seeded, so every set and every model sees the same guard).
"""
import hashlib
import json
import os
import pathlib
import shlex
import time

import numpy as np

from ..analysis.diff_rows import DEFECT
from .engine import Problem
from .linalg import qr_r
from .reference import ref_matrix

MPA = 160217.66               # eV/A^3 -> MPa
BLOCK, N_GUARD, SEED = 10, 200, 20261123
# Orthonormal basis of symmetric 3x3 tensors in ace-jax's Voigt order (xx yy zz yz xz xy): one volumetric row
# (xx+yy+zz)/sqrt3 and five deviatoric rows. Within a config the six virial rows share one weight, so rotating them by
# VSPLIT changes no fit; it only lets the volumetric and deviatoric parts be weighted (and reported) separately.
VSPLIT = np.array([[1, 1, 1, 0, 0, 0], [1, -1, 0, 0, 0, 0], [-1, -1, 2, 0, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0],
                   [0, 0, 0, 0, 0, 1]], float)
VSPLIT /= np.linalg.norm(VSPLIT, axis=1, keepdims=True)


def split_virial_rows(V, y, c):
    """Virial rows (6 consecutive per config, ace-jax Voigt order) rotated into VSPLIT's basis: (rows, targets, part)
    with part "vol" for the first row of each config and "dev" for the other five."""
    n = len(y) // 6
    if len(y) != 6 * n or np.any(np.asarray(c).reshape(n, 6) != np.asarray(c).reshape(n, 6)[:, :1]):
        raise ValueError("virial rows are not 6 consecutive rows per config")
    Vr = np.einsum("ij,cjp->cip", VSPLIT, np.asarray(V).reshape(n, 6, -1)).reshape(6 * n, -1)
    yr = (np.asarray(y).reshape(n, 6) @ VSPLIT.T).ravel()
    return Vr, yr, np.tile(np.array(["vol"] + ["dev"] * 5, dtype=object), n)


def pressure_weights(v_host, v_pool, deg=2):
    """a with a @ p_pool = the degree-deg least-squares polynomial p(v) of the pool cells evaluated at v_host (one row
    per v_host): the cold bulk pressure at each defect cell's own host volume, as a linear combination of bulk rows.
    sum(a) = 1 and a reproduces any polynomial of degree <= deg exactly."""
    v0 = float(np.mean(v_pool))
    A = np.vander(np.asarray(v_pool, float) - v0, deg + 1, increasing=True)
    H = np.vander(np.atleast_1d(np.asarray(v_host, float)) - v0, deg + 1, increasing=True)
    return H @ np.linalg.solve(A.T @ A, A.T)


def runs_of(cfgs, idx):
    """Cluster labels for configs idx (file order): consecutive configs of one type and size with an identical cell
    form one MD run; configs whose cell differs from both neighbours (variable-cell trajectories) are cut into blocks
    of BLOCK consecutive frames of one type and size."""
    key = [(cfgs[i].config_type, len(cfgs[i].numbers), tuple(np.round(np.asarray(cfgs[i].cell, float).ravel(), 6))) for i in idx]
    seg, k = [], 0
    while k < len(idx):
        j = k
        while j + 1 < len(idx) and key[j + 1] == key[k]:
            j += 1
        seg.append((k, j))
        k = j + 1
    out, n, buf = {}, 0, []

    def flush():
        nonlocal n, buf
        if buf:
            for q in buf:
                out[idx[q]] = n
            n += 1
            buf = []
    for k, j in seg:
        if j > k:
            flush()
            for q in range(k, j + 1):
                out[idx[q]] = n
            n += 1
        else:
            if buf and (key[buf[-1]][:2] != key[k][:2] or len(buf) >= BLOCK):
                flush()
            buf.append(k)
    flush()
    return out


def _rows(prob, data, run, rows_cache, log):
    """rows_of for train and test, cached as .npy files in rows_cache (memory-mapped when read back)."""
    keys = ("E", "yE", "wE", "F", "yF", "wF", "cF", "V", "yV", "wV", "cV")
    if rows_cache is not None:
        rows_cache = pathlib.Path(rows_cache)
        meta = rows_cache / "meta.json"
        fp = {"run": str(pathlib.Path(run).resolve()), "n_train": len(data.train), "n_test": len(data.test)}
        if meta.exists() and json.load(open(meta)) == fp:
            log(f"rows loaded (memory-mapped) from {rows_cache}")
            return [{k: np.load(rows_cache / f"{sp}_{k}.npy", mmap_mode="r") for k in keys} for sp in ("train", "test")]
    from ..analysis.diff_rows import rows_of
    t1 = time.time()
    tr = rows_of(prob, data.ds_train, data.train, None)
    te = rows_of(prob, data.ds_test, data.test, None)
    log(f"rows built in {time.time() - t1:.0f} s")
    if rows_cache is not None:
        rows_cache.mkdir(parents=True, exist_ok=True)
        for sp, d in (("train", tr), ("test", te)):
            for k in keys:
                np.save(rows_cache / f"{sp}_{k}.npy", d[k])
        json.dump(fp, open(meta, "w"))
        log(f"rows cached in {rows_cache}")
    return tr, te


def load(run: pathlib.Path, out: pathlib.Path, log=print, scheme="runs", n_guard=N_GUARD, rows_cache=None, ref="pair",
         k=20, pool_min=54, v_scale=0.3, host=True, site_groups=False, guard_ref=None, vsplit=False, dipole=False,
         dipole_window=(19.0, 21.5), dipole_deg=2):
    """(Problem, extras) for the benchmark run directory `run`; fixed-row R factors are cached in out/Rfixed_*.npy.
    scheme: the held-out folds (see make_clusters); extras["make_clusters"](scheme, n_guard) gives other schemes.
    ref, k, pool_min, v_scale, host: the bulk reference (reference.ref_matrix). site_groups: one E group per
    interstitial site (sites.site_of: dumb/hex/tet) instead of one interstitial group. guard_ref: the reference whose
    bulk cells are left out of the guard pool (default: ref itself), so that a ref 'none' set keeps the knn sets' guard.
    vsplit: the defect virial rows rotated (split_virial_rows) into groups Vvol_<type> (1 row per config) and Vdev_<type>
    (5 rows) instead of V_<type>; the same fit at equal multipliers.
    dipole: add Pvol_<type> rows, one per defect config with a virial (off in the benchmark, like D rows):
      tr(W_i)/3 - V_i * p_bulk(v_host,i),   p_bulk = sum_k a_k tr(W_k)/(3 V_k)   (pressure_weights, degree dipole_deg)
    over the 'dia' cells with >= pool_min atoms and host volume per site in dipole_window, never a guard config: the
    defect cell's volumetric virial minus the cold bulk pressure at its own host lattice (no thermal matching is
    possible: no bulk cell that large is as hot as the defect snapshots). Weight sqrt(3) x the virial weight, so a
    multiplier means the same as on a Vvol row; residual in eV = tr(P)/3 of the elastic dipole P."""
    ref_opt = {"ref": ref, "k": k, "pool_min": pool_min, "v_scale": v_scale, "host": host}   # (k is reused below)
    import jax
    jax.config.update("jax_enable_x64", True)
    from ace_jax import cli
    from ace_jax.fit.hypers import Hypers
    from ace_jax.fit.objective import linear_prior_diag
    from ace_jax.fit.pipeline import load_fit_data
    from ace_jax.fit.pipeline.problem import build_problem

    argv = shlex.split(open(run / "cmd.txt").read().strip())[1:]
    argv[argv.index("--out") + 1] = "/tmp/unused"
    args = cli._parse(argv)
    cfg = cli._fit_config(args)
    data = load_fit_data(cfg, train=args.train, test=args.test)
    prob = build_problem(cfg, data).prob
    th_h = Hypers(**json.load(open(run / "theta_map.json")))
    sig = float(np.exp(th_h.log_sigma_F))
    lam = np.asarray(linear_prior_diag(th_h, prob))
    tr, te = _rows(prob, data, run, rows_cache, log)
    p, C = len(lam), len(data.train)
    log(f"rows: train E {tr['E'].shape} F {tr['F'].shape} V {tr['V'].shape}; p {p}; sigma {sig:.4g}")

    types = np.array([c.config_type for c in data.train], dtype=object)
    nat = np.array([len(c.numbers) for c in data.train])
    vol = np.array([abs(np.linalg.det(np.asarray(c.cell, float))) for c in data.train])
    xF = np.array([float(np.mean(c.forces ** 2)) if c.forces is not None else np.nan for c in data.train])
    from .sites import site_of
    di = np.flatnonzero(np.isin(types, DEFECT))
    site = {int(i): site_of(data.train[i].positions, data.train[i].cell) for i in di if types[i] == "interstitial"}
    Cref = ref_matrix((types[di], nat[di], vol[di], xF[di]), (types, nat, vol, xF), **ref_opt)
    refcfgs = np.unique(Cref.indices)
    gcfgs = refcfgs                                       # bulk cells left out of the guard pool
    if guard_ref not in (None, ref):
        gcfgs = np.unique(ref_matrix((types[di], nat[di], vol[di], xF[di]), (types, nat, vol, xF),
                                     **{**ref_opt, "ref": guard_ref}).indices)
    E_all = np.asarray(tr["E"])
    Dd = E_all[di] - Cref @ E_all
    yd = tr["yE"][di] - Cref @ np.asarray(tr["yE"])
    scale = np.asarray(Cref.sum(axis=1)).ravel()
    log(f"bulk reference '{ref}'" + (f" (k {ref_opt['k']}, pool >= {pool_min} atoms, v_scale {v_scale}, host volume {host})" if ref == "knn" else "") +
        f": {len(refcfgs)} distinct bulk cells, sizes {dict(zip(*np.unique(nat[refcfgs], return_counts=True)))}; scale factor "
        f"sum_k c_ik median {np.median(scale):.1f} (range {scale.min():.1f}-{scale.max():.1f})")
    vdef = np.isin(types[tr["cV"]], DEFECT)
    pool = np.setdiff1d(np.flatnonzero(~np.isin(types, DEFECT + ("isolated_atom",))), gcfgs)
    guard0 = np.sort(np.random.default_rng(SEED).choice(pool, n_guard, replace=False)) if n_guard else np.zeros(0, int)

    def egroup(i):
        return f"E_int_{site[int(i)]}" if site_groups and types[i] == "interstitial" else f"E_{types[i]}"
    egroups = []
    for t in DEFECT:
        if site_groups and t == "interstitial":
            egroups += [(f"E_int_{s_}", "E", t) for s_ in sorted(set(site.values()))]
        else:
            egroups.append((f"E_{t}", "E", t))
    cVd = np.asarray(tr["cV"])[vdef]
    Vd, yVd, wVd = np.asarray(tr["V"])[vdef], np.asarray(tr["yV"])[vdef], np.asarray(tr["wV"])[vdef]
    vtypes = [t for t in DEFECT if np.any(types[cVd] == t)]
    if vsplit:
        Vd, yVd, part = split_virial_rows(Vd, yVd, cVd)
        vgroups = [(f"V{q}_{t}", "V", t) for t in vtypes for q in ("vol", "dev")]
        vname = [f"V{q}_{t}" for q, t in zip(part, types[cVd])]
        vscale = MPA / vol[cVd] / np.where(part == "vol", np.sqrt(3), 1.0)     # vol row residual -> pressure error
    else:
        vgroups = [(f"V_{t}", "V", t) for t in vtypes]
        vname = [f"V_{t}" for t in types[cVd]]
        vscale = MPA / vol[cVd]
    Pd, yPd, wPd, cPd, pgroups = np.zeros((0, p)), np.zeros(0), np.zeros(0), np.zeros(0, int), []
    if dipole:
        cPd = cVd[::6]                                    # one row per defect config with a virial
        hasV = np.unique(np.asarray(tr["cV"]))
        vs = vol / nat
        win = np.flatnonzero((types == "dia") & (nat >= pool_min) & np.isin(np.arange(C), hasV) & ~np.isin(np.arange(C), guard0) &
                             (vs >= dipole_window[0]) & (vs <= dipole_window[1]))
        vrow = {}                                         # config -> (sum of xx yy zz rows, sum of targets)
        cVall = np.asarray(tr["cV"])
        for c_ in np.concatenate([win, cPd]):
            r6 = np.flatnonzero(cVall == c_)[:3]          # xx yy zz (ace-jax Voigt order)
            vrow[int(c_)] = (np.asarray(tr["V"])[r6].sum(0), float(np.asarray(tr["yV"])[r6].sum()))
        vhost = np.array([vol[c_] / (nat[c_] + {"interstitial": -1, "vacancy": 1, "divacancy": 2}[types[c_]]) for c_ in cPd])
        A = pressure_weights(vhost, vs[win], dipole_deg)              # (n defect cfgs, n window cells)
        Xk = np.stack([vrow[int(c_)][0] / (3 * vol[c_]) for c_ in win])
        yk = np.array([vrow[int(c_)][1] / (3 * vol[c_]) for c_ in win])
        Pd = np.stack([vrow[int(c_)][0] / 3 for c_ in cPd]) - vol[cPd][:, None] * (A @ Xk)
        yPd = np.array([vrow[int(c_)][1] / 3 for c_ in cPd]) - vol[cPd] * (A @ yk)
        wPd = np.sqrt(3) * np.asarray(tr["wV"])[vdef][::6]
        pgroups = [(f"Pvol_{t}", "P", t) for t in vtypes]
        pb = A @ yk * MPA / 1e3
        log(f"dipole rows: {len(cPd)} defect configs; cold bulk pressure from {len(win)} 'dia' cells (host volume "
            f"{vs[win].min():.2f}-{vs[win].max():.2f} A^3, degree {dipole_deg}, no guard config); bulk p at the defect host volumes "
            f"{pb.min():+.2f} to {pb.max():+.2f} GPa; max |a_k| {np.abs(A).max():.2f}; DFT tr(P)/3 (eV) " +
            ", ".join(f"{t} {yPd[types[cPd] == t].mean():+.1f} +- {yPd[types[cPd] == t].std():.1f}" for t in vtypes))
    groups = egroups + vgroups + pgroups
    gid = {g[0]: i for i, g in enumerate(groups)}
    PV = np.concatenate([Dd, Vd, Pd])
    yV = np.concatenate([yd, yVd, yPd])
    wV = np.concatenate([tr["wE"][di], wVd, wPd]) / sig
    kindV = np.array(["D"] * len(di) + ["V"] * len(yVd) + ["P"] * len(yPd))
    groupV = np.array([gid[egroup(i)] for i in di] + [gid[g] for g in vname] + [gid[f"Pvol_{t}"] for t in types[cPd]], dtype=int)
    cfgV = np.concatenate([di, cVd, cPd]).astype(int)
    xV = np.concatenate([xF[di], np.full(len(yVd), np.nan), xF[cPd]])
    scaleV = np.concatenate([np.ones(len(di)), vscale, np.ones(len(yPd))])

    # ---- fixed rows: prior, all energies, all forces, non-defect virials. R of all of them except some configs (the
    # defect runs: the engine merges their own R factors back), cached on disk by the excluded set.
    nv = ~vdef
    wE_, wF_, wV_ = tr["wE"] / sig, tr["wF"] / sig, tr["wV"] / sig
    fp = {"run": str(run.resolve()), "p": p, "nE": len(tr["yE"]), "nF": len(tr["yF"]), "nV": int(nv.sum()), "sigma": sig}

    def fixed_R_without(cfgs):
        cfgs = np.asarray(sorted(cfgs), int)
        key = hashlib.sha256(json.dumps([fp, cfgs.tolist()]).encode()).hexdigest()[:16]
        cache = out / f"Rfixed_{key}.npy"
        if cache.exists():
            log(f"fixed-row R (without {len(cfgs)} configs) loaded from {cache}")
            return np.load(cache)
        t1 = time.time()
        R = qr_r([(np.diag(np.sqrt(lam)), np.zeros(p), np.ones(p)),
                  (tr["E"], tr["yE"], wE_, np.setdiff1d(np.arange(C), cfgs)),
                  (tr["F"], tr["yF"], wF_, np.flatnonzero(~np.isin(tr["cF"], cfgs))),
                  (tr["V"], tr["yV"], wV_, np.flatnonzero(nv & ~np.isin(tr["cV"], cfgs)))], p)
        tmp = cache.with_suffix(f".tmp{os.getpid()}.npy")
        np.save(tmp, R)
        os.replace(tmp, cache)                            # atomic: a concurrent job never reads a partial file
        log(f"QR of the fixed rows without {len(cfgs)} configs: {time.time() - t1:.0f} s, cached in {cache}")
        return R

    Frows = [[] for _ in range(C)]
    for k, c in enumerate(tr["cF"]):
        Frows[c].append(k)
    Vrows = [[] for _ in range(C)]
    for k, c in enumerate(tr["cV"]):
        if not vdef[k]:
            Vrows[c].append(k)

    def fixed_rows(cfgs):
        f = np.concatenate([np.asarray(Frows[c], int) for c in cfgs])
        v = np.concatenate([np.asarray(Vrows[c], int) for c in cfgs])
        cfgs = np.asarray(cfgs)
        X = np.concatenate([tr["E"][cfgs], tr["F"][f], tr["V"][v]])
        y = np.concatenate([tr["yE"][cfgs], tr["yF"][f], tr["yV"][v]])
        w = np.concatenate([wE_[cfgs], wF_[f], wV_[v]])
        kind = np.array(["E"] * len(cfgs) + ["F"] * len(f) + ["V"] * len(v))
        return X, y, w, kind

    # ---- clusters (validation folds)
    dfx = di
    run_of = runs_of(data.train, dfx)
    nrun = 1 + max(run_of.values())
    runs = [[int(i) for i in dfx if run_of[i] == r] for r in range(nrun)]

    def make_clusters(scheme, n_guard=N_GUARD):
        """runs: one MD run per fold (leave-one-run-out). kfoldK: each type's runs dealt (seeded) into K folds, fold k
        = the k-th share of every type (leave 1/K of the runs out). coldQ: per defect type, its coldest fraction Q of
        frames by DFT F_rms as one fold (validation on the frames nearest the relaxed defect). Plus n_guard guard
        configurations, one per fold."""
        if scheme == "runs":
            cl = [{"cfgs": r, "kind": "defect", "dtype": types[r[0]]} for r in runs]
        elif scheme.startswith("kfold"):
            K = int(scheme[5:])
            rng = np.random.default_rng(SEED)
            folds = [[] for _ in range(K)]
            for t in DEFECT:
                rt = [r for r in runs if types[r[0]] == t]
                for k, j in enumerate(rng.permutation(len(rt))):
                    folds[k % K] += rt[j]
            cl = [{"cfgs": sorted(f), "kind": "defect", "dtype": "mixed"} for f in folds if f]
        elif scheme.startswith("cold"):
            q = float(scheme[4:])
            cl = []
            for t in DEFECT:
                it = dfx[types[dfx] == t]
                cold = it[np.argsort(xF[it])[:max(2, int(round(q * len(it))))]]
                cl.append({"cfgs": sorted(int(i) for i in cold), "kind": "defect", "dtype": t})
        else:
            raise ValueError(scheme)
        guard = np.sort(np.random.default_rng(SEED).choice(pool, n_guard, replace=False)) if n_guard else np.zeros(0, int)
        return cl + [{"cfgs": [int(g)], "kind": "guard", "dtype": None} for g in guard], guard

    clusters, guard = make_clusters(scheme, n_guard)
    if not np.array_equal(guard, guard0):
        raise RuntimeError("guard drawn twice differently")  # the dipole reference excluded guard0
    log(f"scheme {scheme}: {sum(c['kind'] == 'defect' for c in clusters)} defect folds (" + ", ".join(
        f"{t}: {sum(len(r) for r in runs if types[r[0]] == t)} frames in {sum(types[r[0]] == t for r in runs)} runs" for t in DEFECT) +
        f"); {len(guard)} guard configs ({len(gcfgs)} bulk cells of the '{guard_ref or ref}' reference excluded)")
    siteV = np.array([site.get(int(c), "") if k in ("D", "P") else "" for c, k in zip(cfgV, kindV)], dtype=object)

    # ---- reporting only: the test split (defect - the same kind of reference, built from training bulk cells)
    tt = np.array([c.config_type for c in data.test], dtype=object)
    nte = np.array([len(c.numbers) for c in data.test])
    vte = np.array([abs(np.linalg.det(np.asarray(c.cell, float))) for c in data.test])
    xte = np.array([float(np.mean(c.forces ** 2)) if c.forces is not None else np.nan for c in data.test])
    tdi = np.flatnonzero(np.isin(tt, DEFECT))
    Ct = ref_matrix((tt[tdi], nte[tdi], vte[tdi], xte[tdi]), (types, nat, vol, xF), **ref_opt)
    tD = np.asarray(te["E"])[tdi] - Ct @ E_all
    tyd = te["yE"][tdi] - Ct @ np.asarray(tr["yE"])
    tsite = np.array([site_of(data.test[i].positions, data.test[i].cell) if tt[i] == "interstitial" else "" for i in tdi], dtype=object)

    def report(th):
        e = tyd - tD @ th
        out = {f"test_D_rms_{t[:3]}": float(np.sqrt(np.mean(e[tt[tdi] == t] ** 2))) for t in DEFECT if np.any(tt[tdi] == t)}
        out.update({f"test_D_bias_{t[:3]}": float(np.mean(e[tt[tdi] == t])) for t in DEFECT if np.any(tt[tdi] == t)})
        out.update({f"test_D_bias_int_{s_}": float(np.mean(e[tsite == s_])) for s_ in sorted(set(tsite) - {""})})
        out["test_E_meV_atom"] = 1e3 * float(np.sqrt(np.mean(((te["yE"] - te["E"] @ th) / nte) ** 2)))
        out["test_F_eV_A"] = float(np.sqrt(np.mean((te["yF"] - te["F"] @ th) ** 2)))
        return out

    P = Problem(p=p, fixed_R_without=fixed_R_without, PV=PV, yV=yV, wV=wV, kindV=kindV, groupV=groupV, cfgV=cfgV, xV=xV, scaleV=scaleV, groups=groups,
                clusters=clusters, fixed_rows=fixed_rows, nat=nat, report=report, siteV=siteV)
    return P, {"sigma": sig, "n_train": C, "n_pairs": len(di), "guard": guard.tolist(), "make_clusters": make_clusters,
               "xF": xF, "types": types, "ref": {**ref_opt, "n_cells": int(len(refcfgs)), "site_groups": site_groups, "guard_ref": guard_ref,
                                                 "vsplit": vsplit, "dipole": dipole, "dipole_window": list(dipole_window),
                                                 "dipole_deg": dipole_deg}}
