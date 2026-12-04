"""Group IRLS on point-defect rows with exact leave-one-run-out early stopping (numpy only; data.py builds the Problem
from an ace-jax run, tests/test_defect_irls.py builds small synthetic ones).

Rows
  fixed     everything the benchmark fit has (prior, all energies, forces and non-defect virials), one QR (R0)
  variable  D rows: defect - bulk energy difference rows (reference.py), one group per defect type (residual r = DFT - model,
            eV per defect cell; thermal regressor x = the defect cell's DFT F_rms^2)
            V rows: defect-cell virial components, one group per type (metric: mean |r| as stress, MPa)
            Z rows (rows="zeroT"): one per defect type, the OLS intercept of its D rows on x as a single linear row,
            sum_i c_i (D_i theta) = sum_i c_i y_i: the fit's zero-temperature (relaxed-defect) energy error made a row

Targets of an E group (what tolerance is compared with)
  intercept  OLS intercept of r on x: the predicted error of the relaxed defect, extrapolated from the hot MD snapshots
             (RECON, "Why the interstitial formation energies are confidently wrong": o4d20 +0.41 eV vs QoIs +0.37-0.60)
  bias       mean r (signed)
  mean_abs   mean |r|: the previous rule; dominated by snapshot-to-snapshot thermal scatter (~0.2-0.35 eV per cell)
Each signed target has a cluster-robust standard error (clusters = MD runs). With floor_se a group's ratio is
  rho = max(|target|, se) / max(tol, se),
so a group whose error is within its standard error counts as converged (rho <= 1) even when se > tol: the weights
never chase what the data cannot resolve (before 2026-12-02 the ratio was max(|target|, se) / tol, which raised the
weight of a group with se > tol without end).

Iteration (weights w = m^2 on squared residuals, one per reweighted group):
  w <- clip(w * rho_train^gamma, [w_start (one-sided) or w_start/cap, w_start * cap])
Early stopping (the rule is fixed before any result; all of it is in the output's "rule"):
  S_k  = sqrt(mean over reweighted groups of rho_heldout^2), from leave-one-run-out residuals
  G_k  = max(held-out rest E, held-out rest F) / benchmark's (guard configs: a fixed random sample, never defect cells or
         their bulk partners)
  stop when G_k > 1 + guard_stop, or S has not improved by delta (relative) for `patience` iterations, or the weights
  are stationary (max |dlog w| < tol_w), or at max_iter
  selected at guard limit L, among iterations with G_k <= 1 + L (primary L: rule["guard"]):
    select = "min_S"           argmin_k S_k
    select = "first_feasible"  the first k with every rho_heldout <= 1 (the least reweighting that meets every
                               tolerance); argmin_k S_k if there is none
  Both are recorded (selected_min_S, selected_first); "selected" and "primary" follow `select`.
Grid (ablation): one constant multiplier k for every reweighted group, scored and selected by the same rule. A dict grid
point sets groups one by one, and its keys "W" (every defect type) or "W_<type>" scale every row of the defect cells of
that type (energies, forces and virials: the usual per-config-type weight, as GAP's sigmas), which needs
Engine(defect_leaves=True) so that every defect run's fixed rows are a leaf of the complement factors.
"""
import dataclasses
import time
from typing import Callable

import numpy as np

from .linalg import complement_r, intercept_se, intercept_weights, qr_r, solve_r, woodbury

TARGETS = ("intercept", "bias", "mean_abs")


@dataclasses.dataclass
class Problem:
    p: int
    fixed_R_without: Callable      # cfgs -> R (p+1, p+1) of the prior and every fixed row not of those configs
    PV: np.ndarray                 # (nv, p) variable rows, unweighted
    yV: np.ndarray
    wV: np.ndarray                 # base weights (already / sigma)
    kindV: np.ndarray              # "D", "V" or "P" (dipole rows: off in the benchmark, like D rows)
    groupV: np.ndarray             # index into groups
    cfgV: np.ndarray               # owning config (the defect cell for D rows)
    xV: np.ndarray                 # thermal regressor of D rows (nan for V)
    scaleV: np.ndarray             # metric unit factor (1 for D, MPa / volume for V)
    groups: list                   # [(name, "E"|"V"|"P", defect type)]
    clusters: list                 # [{"cfgs": [...], "kind": "defect"|"guard", "dtype": str|None}]
    fixed_rows: Callable           # cfgs -> (X, y, w, kind) of their fixed rows; kind "E"/"F"/"V"/"P"
    nat: np.ndarray                # atoms per config
    report: Callable | None = None  # theta -> dict (test split etc.; reporting only)
    siteV: np.ndarray | None = None  # interstitial site of each D row ("tet"/"hex"/"dumb"), "" otherwise: reported sub-groups

    def __post_init__(self):
        self.run_of_row = np.full(len(self.yV), -1)
        for ci, c in enumerate(self.clusters):
            self.run_of_row[np.isin(self.cfgV, c["cfgs"])] = ci
        self.gid = {g[0]: i for i, g in enumerate(self.groups)}


@dataclasses.dataclass
class SetSpec:
    name: str
    groups: list                   # names of the reweighted groups, e.g. ["E_interstitial", "E_vacancy", "V_vacancy"]
    tol: dict                      # group name -> tolerance (eV per cell for E, MPa for V)
    target: str = "intercept"
    rows: str = "diff"             # "diff": reweight the D rows; "zeroT": reweight one intercept row per type
    holdout: str | None = None     # a defect type kept blind: its D rows stay out of the fit, its metrics are reported only
    grid: list | None = None       # constant multipliers instead of IRLS: a number (every group) or a dict group -> m
    gamma: float = 0.5
    one_sided: bool = True
    cap: float = 1e4
    floor_se: bool = True
    max_iter: int = 30
    patience: int = 3
    delta: float = 0.01
    tol_w: float = 0.01
    guard: float = 0.10
    guard_stop: float = 0.15
    limits: tuple = (0.05, 0.10, 0.15)
    select: str = "min_S"          # or "first_feasible"


class Engine:
    def __init__(self, prob: Problem, log=print, check=2, qr_all_below=2000, defect_leaves=False):
        """Leave-out routes: clusters with more update rows than p ("big": the defect runs) get R_(-c), the QR of every
        other fixed row (prefix/suffix merges); the rest use Woodbury on the full fit (every cluster goes by QR when
        p < qr_all_below, where it costs nothing). `check` small clusters also get R_(-c), and their Woodbury update is
        compared with it at start-up: at cond(R) ~ 4e10 (o2d6) it agrees to 1e-4 to 1e-3 relative on single guard
        configs, enough for a guard RMS; the threshold is 1e-2. defect_leaves: every defect cluster by complement QR (its
        fixed rows a leaf), so that whole defect cells can be reweighted (state mW, set_cell_mult)."""
        self.P, self.log = prob, log
        self.t0 = time.time()
        P = prob
        self._small, self._fixed_res, big = {}, {}, []
        for ci, c in enumerate(P.clusters):
            X, y, w, kind = P.fixed_rows(c["cfgs"])
            nvar = int(np.sum(P.run_of_row == ci))
            if len(y) + nvar + 2 > P.p or P.p < qr_all_below or (defect_leaves and c["kind"] == "defect"):
                big.append(ci)
            else:
                self._small[ci] = (X * w[:, None], y * w)
            if c["kind"] == "guard":
                self._fixed_res[ci] = (X, y, kind, np.asarray(c["cfgs"]))
        self._big = set(big)
        self._checks = list(self._small)[:check]
        leaf_ids = big + self._checks
        leaf_cfgs = sorted({int(x) for ci in leaf_ids for x in P.clusters[ci]["cfgs"]})
        t1 = time.time()
        rest = P.fixed_R_without(leaf_cfgs)
        leaves = [qr_r([P.fixed_rows(P.clusters[ci]["cfgs"])[:3]], P.p) for ci in leaf_ids]
        comp, self.R0 = complement_r(rest, leaves)
        self._comp = dict(zip(leaf_ids, comp))
        self._mW = {}
        if defect_leaves:                                  # kept to rebuild the factors with scaled defect cells
            self._rest, self._leaves, self._leaf_ids = rest, leaves, leaf_ids
        self.log(f"clusters: {len(P.clusters)} ({sum(c['kind'] == 'defect' for c in P.clusters)} defect runs, "
                 f"{sum(c['kind'] == 'guard' for c in P.clusters)} guard); {len(big)} by complement QR, {len(self._small)} by "
                 f"Woodbury; complement factors built in {time.time() - t1:.0f} s")
        self.c_int = {}                # group -> intercept weights over its D rows
        for gi, (_, kd, _) in enumerate(P.groups):
            if kd == "E":
                rows = np.flatnonzero((P.groupV == gi) & (P.kindV == "D"))
                self.c_int[gi] = (rows, intercept_weights(P.xV[rows]))
        if check:
            self.check_routes()
        self.bench = self.state({}, "diff", None)
        self.bench_eval = self.evaluate(self.bench)
        self.ref_guard = self.bench_eval["heldout"]["rest_E_meV_atom"], self.bench_eval["heldout"]["rest_F_eV_A"]

    # ---- whole defect cells reweighted (every fixed row of the cells of a type, and their V rows)
    def set_cell_mult(self, mW):
        """Rebuild R0 and the complement factors with every fixed row of the defect cells of type t scaled by mW[t]."""
        mW = {t: float(m) for t, m in (mW or {}).items() if float(m) != 1.0}
        if mW == self._mW:
            return
        if not hasattr(self, "_leaves"):
            raise RuntimeError("whole-cell multipliers need Engine(defect_leaves=True)")
        t1 = time.time()
        sc = [mW.get(self.P.clusters[ci]["dtype"], 1.0) * L for ci, L in zip(self._leaf_ids, self._leaves)]
        comp, self.R0 = complement_r(self._rest, sc)
        self._comp = dict(zip(self._leaf_ids, comp))
        self._mW = mW
        self.log(f"complement factors rebuilt for whole-cell multipliers {mW}: {time.time() - t1:.0f} s")

    # ---- the system for a state: per-group multipliers of D/V rows and of zero-T rows
    def state(self, mult, rows, holdout, mW=None):
        """mult: group name -> multiplier of its reweighted rows. Benchmark: D and P rows off, V rows at 1, no Z rows.
        mW: defect type -> multiplier of every row of its cells (fixed rows and V rows; not their D/P rows)."""
        P = self.P
        mD = np.array([1.0 if kd == "V" else 0.0 for _, kd, _ in P.groups])
        mZ = np.zeros(len(P.groups))
        for nm, m in mult.items():
            gi = P.gid[nm]
            if P.groups[gi][1] == "E" and rows == "zeroT":
                mZ[gi] = m
            else:
                mD[gi] = m
        if holdout is not None:
            for gi, (_, kd, t) in enumerate(P.groups):
                if t == holdout and kd == "E":
                    mD[gi] = mZ[gi] = 0.0
        mW = {t: float(m) for t, m in (mW or {}).items() if float(m) != 1.0}
        for gi, (_, kd, t) in enumerate(P.groups):
            if kd == "V" and t in mW:
                mD[gi] *= mW[t]
        return {"mD": mD, "mZ": mZ, "mW": mW}

    def zrow(self, gi, drop=None):
        """Weighted intercept row of E group gi (optionally without the D rows `drop`)."""
        P = self.P
        rows, c = self.c_int[gi]
        if drop is not None:
            keep = ~np.isin(rows, drop)
            rows = rows[keep]
            c = intercept_weights(P.xV[rows])
        wz = np.sqrt(np.sum(P.wV[self.c_int[gi][0]] ** 2))     # the whole group's weight mass, fixed
        return c @ P.PV[rows], float(c @ P.yV[rows]), wz

    def var_rows(self, st, exclude=None):
        """Weighted variable rows of state st; exclude: a cluster whose D/V rows are dropped and Z rows rebuilt."""
        P = self.P
        m = st["mD"][P.groupV]
        live = m > 0
        drop = None
        if exclude is not None:
            live &= P.run_of_row != exclude
            drop = np.flatnonzero(P.run_of_row == exclude)
        U = P.PV[live] * (P.wV[live] * m[live])[:, None]
        t = P.yV[live] * P.wV[live] * m[live]
        Zs = [(gi, *self.zrow(gi, drop)) for gi in np.flatnonzero(st["mZ"] > 0)]
        if Zs:
            U = np.vstack([U] + [u[None] * (wz * st["mZ"][gi]) for gi, u, y, wz in Zs])
            t = np.concatenate([t, [y * wz * st["mZ"][gi] for gi, u, y, wz in Zs]])
        return U, t

    def solve(self, st):
        self.set_cell_mult(st.get("mW"))
        U, t = self.var_rows(st)
        return solve_r(self.R0, U, t, self.P.p)

    # ---- exact leave-one-cluster-out
    def cluster_update(self, ci, st):
        """(U, t, s) removing small cluster ci from the fit of state st (and swapping the Z rows it entered)."""
        P = self.P
        if st.get("mW") and P.clusters[ci]["kind"] == "defect":
            raise RuntimeError("a defect cluster on the Woodbury route under whole-cell multipliers")
        rows = np.flatnonzero(P.run_of_row == ci)
        m = st["mD"][P.groupV[rows]]
        rows, m = rows[m > 0], m[m > 0]
        Xw, yw = self._small[ci]
        Us = [P.PV[rows] * (P.wV[rows] * m)[:, None], Xw]
        ts = [P.yV[rows] * P.wV[rows] * m, yw]
        ss = [-np.ones(len(rows)), -np.ones(len(yw))]
        drop = np.flatnonzero(P.run_of_row == ci)
        for gi in np.flatnonzero(st["mZ"] > 0):
            if not np.isin(self.c_int[gi][0], drop).any():
                continue
            u0, y0, wz = self.zrow(gi)
            u1, y1, _ = self.zrow(gi, drop)
            a = wz * st["mZ"][gi]
            Us += [a * u0[None], a * u1[None]]
            ts += [[a * y0], [a * y1]]
            ss += [[-1.0], [1.0]]
        return np.vstack(Us), np.concatenate(ts), np.concatenate(ss)

    def refit_without(self, ci, st, th, R, route=None):
        route = route or ("qr" if ci in self._big else "woodbury")
        if route == "qr":
            U, t = self.var_rows(st, exclude=ci)
            return solve_r(self._comp[ci], U, t, self.P.p)[0], route
        return woodbury(th, R, *self.cluster_update(ci, st)), route

    def heldout(self, st, th, R):
        """Held-out residual of every variable row (each from its own cluster's refit) and the guard E/F residuals."""
        P = self.P
        rV = np.full(len(P.yV), np.nan)
        gE, gF, routes = [], [], {}
        for ci in range(len(P.clusters)):
            thc, route = self.refit_without(ci, st, th, R)
            routes[route] = routes.get(route, 0) + 1
            rows = np.flatnonzero(P.run_of_row == ci)
            rV[rows] = P.yV[rows] - P.PV[rows] @ thc
            if ci in self._fixed_res:
                X, y, kind, cfgs = self._fixed_res[ci]
                r = y - X @ thc
                gE += list(r[kind == "E"] / P.nat[cfgs])
                gF += list(r[kind == "F"])
        return rV, {"rest_E_meV_atom": 1e3 * float(np.sqrt(np.mean(np.square(gE)))) if gE else float("nan"),
                    "rest_F_eV_A": float(np.sqrt(np.mean(np.square(gF)))) if gF else float("nan")}, routes

    # ---- metrics
    def metrics(self, r):
        """Per group: value (signed for intercept/bias), its cluster-robust SE, mean |r| and RMS, over the rows with a
        finite residual (a validation scheme may hold out only some rows). E groups with site labels also get
        "<group>@<site>" entries."""
        P = self.P
        out = {}
        for gi, (nm, kd, _) in enumerate(P.groups):
            rows = np.flatnonzero(P.groupV == gi)
            rows = rows[np.isfinite(r[rows])]
            if len(rows) == 0:
                continue
            if kd == "V":
                rs = r[rows] * P.scaleV[rows]
                out[nm] = {"mean_abs": float(np.mean(np.abs(rs))), "n": int(len(rows))}
                if nm.startswith("Vvol_"):                 # the pressure error has a sign (MPa, DFT - model)
                    out[nm].update(bias_MPa=float(np.mean(rs)), rms_MPa=float(np.sqrt(np.mean(rs ** 2))))
                continue
            subs = [(nm, rows)]
            if P.siteV is not None:
                subs += [(f"{nm}@{s}", rows[P.siteV[rows] == s]) for s in sorted(set(P.siteV[rows]) - {""})]
            for key, rw in subs:
                if len(rw) == 0:
                    continue
                rr, x, cl = r[rw], P.xV[rw], P.run_of_row[rw]
                u = np.unique(cl)
                mu = float(np.mean(rr))
                se_mu = float(np.sqrt(sum((np.sum(rr[cl == k] - mu)) ** 2 for k in u)) / len(rr) * np.sqrt(len(u) / max(len(u) - 1, 1)))
                d = {"bias": mu, "bias_se": se_mu, "mean_abs": float(np.mean(np.abs(rr))), "rms": float(np.sqrt(np.mean(rr ** 2))),
                     "n": int(len(rw))}
                if len(np.unique(np.round(x, 6))) >= 3:
                    c = intercept_weights(x)
                    d.update(intercept=float(c @ rr), intercept_se=intercept_se(x, rr, cl))
                else:
                    d.update(intercept=float("nan"), intercept_se=float("nan"))
                out[key] = d
        return out

    @staticmethod
    def ratio(mt, nm, kd, target, floor_se, tol):
        """rho of group nm (module docstring): error / tolerance, both floored at the standard error with floor_se."""
        d = mt[nm]
        if kd == "V" or target == "mean_abs":
            return d["mean_abs"] / tol
        v, se = abs(d[target]), d.get(f"{target}_se", float("nan"))
        if floor_se and np.isfinite(se):
            return max(v, se) / max(tol, se)
        return v / tol

    @staticmethod
    def err(mt, nm, kd, target, floor_se):
        """The error compared with the tolerance for group nm."""
        d = mt[nm]
        if kd == "V" or target == "mean_abs":
            return d["mean_abs"]
        v = abs(d[target])
        return max(v, d[f"{target}_se"]) if floor_se and np.isfinite(d[f"{target}_se"]) else v

    def evaluate(self, st):
        th, R = self.solve(st)
        r_tr = self.P.yV - self.P.PV @ th
        rV, guard, routes = self.heldout(st, th, R)
        return {"theta": th, "train": self.metrics(r_tr), "heldout": {**self.metrics(rV), **guard},
                "report": self.P.report(th) if self.P.report else {}, "routes": routes}

    def check_routes(self):
        """Woodbury against the complement QR (an explicit refit) on small clusters, with D, V and Z rows all live."""
        P = self.P
        st = self.state({g[0]: 1.0 for g in P.groups if g[1] == "E"}, "zeroT", None)
        st["mD"][:] = 1.0
        th, R = self.solve(st)
        for ci in self._checks:
            a, _ = self.refit_without(ci, st, th, R, "woodbury")
            b, _ = self.refit_without(ci, st, th, R, "qr")
            rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(b - th), 1e-300))
            self.log(f"route check, cluster {ci} ({P.clusters[ci]['kind']}): Woodbury vs explicit refit, relative difference "
                     f"of the held-out update {rel:.1e}")
            if rel > 1e-2:
                raise RuntimeError(f"Woodbury leave-out inaccurate here ({rel:.1e}): raise `check` or route every cluster by QR")

    # ---- one set
    def run_set(self, spec: SetSpec):
        P = self.P
        assert spec.target in TARGETS and spec.rows in ("diff", "zeroT") and spec.select in ("min_S", "first_feasible")
        gis = [P.gid[g] for g in spec.groups]
        tol = np.array([spec.tol[g] for g in spec.groups], float)
        kinds = [P.groups[gi][1] for gi in gis]
        report_groups = [g[0] for g in P.groups]

        def score(mt):
            return score_of(mt, spec.groups, kinds, tol, spec.target, spec.floor_se)

        def G_of(ho):
            return max(ho["rest_E_meV_atom"] / self.ref_guard[0], ho["rest_F_eV_A"] / self.ref_guard[1])

        hist, thetas = [], []

        def record(k, w, ev, mW=None):
            S, eh, rh = score(ev["heldout"])
            Str, et, rt = score(ev["train"])
            G = G_of(ev["heldout"])
            hist.append({"index": len(hist), "iter": k, "mult": dict(zip(spec.groups, np.sqrt(w).tolist())),
                         "mW": {t: v for t, v in (mW or {}).items() if v != 1.0}, "S": S, "S_train": Str, "G": G,
                         "e_heldout": dict(zip(spec.groups, eh.tolist())), "e_train": dict(zip(spec.groups, et.tolist())),
                         "rho_heldout": dict(zip(spec.groups, rh.tolist())), "rho_train": dict(zip(spec.groups, rt.tolist())),
                         "train": ev["train"], "heldout": ev["heldout"], "report": ev["report"], "routes": ev["routes"]})
            thetas.append(ev["theta"])
            gl = {nm: ev["heldout"][nm] for nm in report_groups}
            self.log(f"{spec.name} {'k' if spec.grid else 'it'} {k}: S {S:.3f} (train {Str:.3f}) G {G:.4f} | held-out " +
                     "  ".join(f"{nm} {_short(gl[nm], spec.target)}" for nm in report_groups) +
                     f" | rest E {ev['heldout']['rest_E_meV_atom']:.3f} F {ev['heldout']['rest_F_eV_A']:.4f} | mult " +
                     " ".join(f"{x:.3g}" for x in np.sqrt(w)) + (f" | whole cells {hist[-1]['mW']}" if hist[-1]["mW"] else "") +
                     _rep(ev["report"]))
            return S, G, rt

        stop = "max_iter"
        if spec.grid:
            for k in spec.grid:                   # a dict point (groups not named stay x1) is recorded by its index
                m = np.array([float(k.get(g, 1.0)) for g in spec.groups]) if isinstance(k, dict) else np.full(len(gis), float(k))
                mW = {}
                if isinstance(k, dict):
                    dtypes = sorted({c["dtype"] for c in P.clusters if c["kind"] == "defect"})
                    bad = set(k) - set(spec.groups) - {"W"} - {f"W_{t}" for t in dtypes}
                    if bad:
                        raise ValueError(f"grid point keys {sorted(bad)} are neither groups of {spec.name} nor W/W_<type>")
                    mW = {t: float(k.get(f"W_{t}", k.get("W", 1.0))) for t in dtypes}
                w = m ** 2
                record(len(hist) if isinstance(k, dict) else k, w,
                       self.evaluate(self.state(dict(zip(spec.groups, np.sqrt(w))), spec.rows, spec.holdout, mW)), mW)
            stop = "grid"
        else:
            w0 = np.ones(len(gis))
            lo, hi = (w0 if spec.one_sided else w0 / spec.cap), w0 * spec.cap
            w, best, since = w0.copy(), np.inf, 0
            for k in range(spec.max_iter + 1):
                S, G, rt = record(k, w, self.evaluate(self.state(dict(zip(spec.groups, np.sqrt(w))), spec.rows, spec.holdout)))
                if G > 1 + spec.guard_stop:
                    stop = "guard"
                    break
                if G <= 1 + spec.guard and S < best * (1 - spec.delta):
                    best, since = S, 0
                else:
                    since += 1
                if since >= spec.patience:
                    stop = "patience"
                    break
                if k == spec.max_iter:
                    break
                w_new = np.clip(w * rt ** spec.gamma, lo, hi)
                if np.max(np.abs(np.log(w_new / w))) < spec.tol_w:
                    stop = "stationary"
                    break
                w = w_new
        sel_min, sel_first = {}, {}
        for L in spec.limits:
            adm = [h for h in hist if h["G"] <= 1 + L]
            key = f"{L:.2f}"
            sel_min[key] = min(adm, key=lambda h: h["S"])["index"] if adm else None   # index into thetas_<set>.npy
            feas = [h for h in adm if max(h["rho_heldout"].values()) <= 1]
            sel_first[key] = feas[0]["index"] if feas else sel_min[key]
        sel = sel_first if spec.select == "first_feasible" else sel_min
        primary = sel.get(f"{spec.guard:.2f}")
        self.log(f"{spec.name}: stopped by {stop}; selected ({spec.select}) {primary} at guard {spec.guard:.2f} (" +
                 ", ".join(f"{k}: {v}" for k, v in sel.items()) + f"; min_S {sel_min}, first_feasible {sel_first}) "
                 f"[{time.time() - self.t0:.0f} s]")
        return {"spec": dataclasses.asdict(spec), "stop": stop, "selected": sel, "primary": primary, "selected_min_S": sel_min,
                "selected_first": sel_first, "history": hist}, np.array(thetas)


def score_of(mt, groups, kinds, tol, target, floor_se):
    """The stopping score of a set on metrics mt (module docstring): S = sqrt(mean rho^2) over its groups, with each
    group's error e and ratio rho = Engine.ratio."""
    rho = np.array([Engine.ratio(mt, nm, kd, target, floor_se, t) for nm, kd, t in zip(groups, kinds, tol)])
    e = np.array([Engine.err(mt, nm, kd, target, False) for nm, kd in zip(groups, kinds)])
    return float(np.sqrt(np.mean(rho ** 2))), e, rho


def _short(d, target):
    if "intercept" in d:
        v = d[target] if target in d else d["mean_abs"]
        return f"{v:+.3f}" if target != "mean_abs" else f"{v:.3f}"
    return f"{d['mean_abs']:.3g}"


def _rep(rep):
    return (" | " + " ".join(f"{k} {v:.4g}" for k, v in rep.items())) if rep else ""
