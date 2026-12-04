"""Standard errors for the IRLS stopping score: replay a finished defect_irls set, optionally continue its path, and
jackknife the held-out score over the left-out MD runs.

The held-out score S_k (engine docstring) combines each reweighted group's leave-one-run-out error. How large it comes out
depends on which MD runs happen to be in the database, so the independent units are the runs. Delete-one-run jackknife:
    S_k^(-c) = S_k with run c's held-out rows removed,   SE(S_k) = sqrt((C-1)/C sum_c (S_k^(-c) - mean_c S_k^(-c))^2),
and for two iterates of the same path, on the same runs, the paired SE of S_j - S_k from S_j^(-c) - S_k^(-c). The
held-out residuals of the other runs are not recomputed: each already comes from a refit without its own run.

Stopping rule (the one the plan's selection implements): the path stops at the first iterate where the guard exceeds
1 + L or the held-out score rises above its running minimum (overfitting); the kept iterate is the lowest S before the
stop. Reported for L = 0.05, 0.10, 0.15, with the paired z of the kept iterate's gain over iterate 0 and of the first rise.

Replay: every recorded state is rebuilt from its multipliers, solved and left out exactly as in the run, and checked
against it (S and G to 1e-6, theta reported); the recorded multipliers are checked against the IRLS update; then
`--extend N` more iterates of the same update continue the path (no property harness: S, G and the test report only).

    python -m bench.si_qoi_uq.defect_irls.stopse RUN_DIR SET_DIR OUT_DIR [--set knn_EV_res] [--extend 4] [--rows-cache DIR]

SET_DIR holds the finished set (plan.json, defect_irls.json, thetas_<set>.npy). Its Rfixed_*.npy can be linked into
OUT_DIR to skip the fixed-row QR. Output: OUT_DIR/stopse_<set>.json (per iterate S, S_train, G, multipliers, held-out
group errors, SEs and paired SEs; the rule's decisions), OUT_DIR/stopse_<set>.npz (held-out and training residuals of
the variable rows per iterate, with their run and group).
"""
import argparse
import json
import pathlib
import time

import numpy as np

from .engine import Engine, score_of


def jack_se(v):
    """Delete-one jackknife standard error of a statistic from its C leave-one-out values."""
    v = np.asarray(v, float)
    C = len(v)
    return float(np.sqrt((C - 1) / C * np.sum((v - v.mean()) ** 2))) if C > 1 else float("nan")


def runs_of(P, groups):
    """The clusters that own rows of the given groups (the defect runs a score depends on)."""
    gis = [P.gid[g] for g in groups]
    return sorted(set(P.run_of_row[np.isin(P.groupV, gis)].tolist()) - {-1})


def delete_one_run(eng, rV, groups, kinds, tol, target, floor_se, runs):
    """(S, rho) with run c's held-out rows removed, for every c in runs: arrays (C,) and (C, n_groups)."""
    S, rho = [], []
    for c in runs:
        r = rV.copy()
        r[eng.P.run_of_row == c] = np.nan
        s, _, rh = score_of(eng.metrics(r), groups, kinds, tol, target, floor_se)
        S.append(s)
        rho.append(rh)
    return np.array(S), np.array(rho)


def irls_step(spec, mult, rho_train):
    """The engine's update, on multipliers: w <- clip(w rho_train^gamma, [lo, hi]), m = sqrt(w)."""
    w = np.asarray(mult, float) ** 2
    lo = np.ones_like(w) if spec.one_sided else np.ones_like(w) / spec.cap
    return np.sqrt(np.clip(w * np.asarray(rho_train, float) ** spec.gamma, lo, np.ones_like(w) * spec.cap))


def rule(S, G, limit):
    """First iterate that stops the path (G > 1 + limit, or S above its running minimum) and the kept iterate (lowest S
    before it). stop is None when the path never stops within the iterates given."""
    stop = next((k for k in range(len(S)) if G[k] > 1 + limit or (k > 0 and S[k] > min(S[:k]))), None)
    before = range(stop if stop is not None else len(S))
    kept = min(before, key=lambda k: S[k]) if len(before) else None
    why = None if stop is None else ("guard" if G[stop] > 1 + limit else "overfitting")
    return stop, kept, why


def replay(eng, spec, history, extend=0, thetas=None, log=print):
    """Rebuild every recorded state of `history` (a run_set history of spec), check it, then continue `extend` IRLS
    iterates. Returns one record per iterate (with rV and r_tr arrays) in path order."""
    P = eng.P
    kinds = [P.groups[P.gid[g]][1] for g in spec.groups]
    tol = np.array([spec.tol[g] for g in spec.groups], float)

    def G_of(ho):
        return max(ho["rest_E_meV_atom"] / eng.ref_guard[0], ho["rest_F_eV_A"] / eng.ref_guard[1])

    def one(mult, mW=None):
        st = eng.state(dict(zip(spec.groups, mult)), spec.rows, spec.holdout, mW)
        th, R = eng.solve(st)
        rV, guard, _ = eng.heldout(st, th, R)
        r_tr = P.yV - P.PV @ th
        ho, tr = {**eng.metrics(rV), **guard}, eng.metrics(r_tr)
        S, eh, rh = score_of(ho, spec.groups, kinds, tol, spec.target, spec.floor_se)
        St, et, rt = score_of(tr, spec.groups, kinds, tol, spec.target, spec.floor_se)
        return {"mult": [float(m) for m in mult], "S": S, "S_train": St, "G": G_of(ho), "rho_heldout": rh.tolist(),
                "rho_train": rt.tolist(), "e_heldout": eh.tolist(), "e_train": et.tolist(), "report": P.report(th) if P.report else {},
                "rest": {k: guard[k] for k in ("rest_E_meV_atom", "rest_F_eV_A")}, "theta": th, "rV": rV, "r_tr": r_tr}

    recs = []
    for i, h in enumerate(history):
        mult = [h["mult"][g] for g in spec.groups]
        r = one(mult, h.get("mW") or None)
        r.update(iter=h["iter"], source="replayed", S_recorded=h["S"], G_recorded=h["G"])
        dS, dG = abs(r["S"] - h["S"]) / h["S"], abs(r["G"] - h["G"]) / h["G"]
        r["theta_rel"] = (float(np.linalg.norm(r["theta"] - thetas[h["index"]]) / np.linalg.norm(thetas[h["index"]]))
                          if thetas is not None else None)
        if i + 1 < len(history):                       # the recorded path obeys the IRLS update
            nxt = irls_step(spec, mult, r["rho_train"])
            r["update_rel"] = float(np.max(np.abs(nxt / np.array([history[i + 1]["mult"][g] for g in spec.groups]) - 1)))
        log(f"replay it {h['iter']}: S {r['S']:.4f} (recorded {h['S']:.4f}, rel {dS:.1e}) G {r['G']:.4f} (rel {dG:.1e})"
            + (f" theta rel {r['theta_rel']:.1e}" if r["theta_rel"] is not None else "")
            + (f" update rel {r['update_rel']:.1e}" if "update_rel" in r else ""))
        if dS > 1e-6 or dG > 1e-6:
            raise RuntimeError(f"replay of iterate {h['iter']} does not reproduce the run (S rel {dS:.1e}, G rel {dG:.1e})")
        if r.get("update_rel", 0.0) > 1e-8:
            raise RuntimeError(f"recorded multipliers after iterate {h['iter']} do not follow the IRLS update ({r['update_rel']:.1e})")
        recs.append(r)
    for _ in range(extend):
        last = recs[-1]
        r = one(irls_step(spec, last["mult"], last["rho_train"]))
        r.update(iter=last["iter"] + 1, source="extended")
        log(f"extend it {r['iter']}: S {r['S']:.4f} (train {r['S_train']:.4f}) G {r['G']:.4f} mult "
            + " ".join(f"{m:.3g}" for m in r["mult"]))
        recs.append(r)
    return recs


def standard_errors(eng, spec, recs, limits=(0.05, 0.10, 0.15)):
    """Jackknife over the defect runs: SE of every S_k and of each group's rho, paired SEs of differences, and the
    rule's decision at each guard limit with the paired z of the kept iterate's gain and of the first rise."""
    P = eng.P
    kinds = [P.groups[P.gid[g]][1] for g in spec.groups]
    tol = np.array([spec.tol[g] for g in spec.groups], float)
    runs = runs_of(P, spec.groups)
    jk = [delete_one_run(eng, r["rV"], spec.groups, kinds, tol, spec.target, spec.floor_se, runs) for r in recs]
    S = np.array([r["S"] for r in recs])
    G = np.array([r["G"] for r in recs])

    def paired(j, k):
        return jack_se(jk[j][0] - jk[k][0])

    per = []
    for k in range(len(recs)):
        per.append({"se_S": jack_se(jk[k][0]), "se_rho": [jack_se(jk[k][1][:, g]) for g in range(len(spec.groups))],
                    "se_dS_prev": paired(k, k - 1) if k else None, "se_dS_first": paired(k, 0) if k else None})
    rise = next((k for k in range(1, len(S)) if S[k] > min(S[:k])), None)
    out = {"runs": len(runs), "per_iter": per, "limits": {}}
    if rise is not None:
        b = int(np.argmin(S[:rise]))
        out["first_rise"] = {"iter": recs[rise]["iter"], "best_before": recs[b]["iter"], "rise": float(S[rise] - S[b]),
                             "se": paired(rise, b), "z": float((S[rise] - S[b]) / paired(rise, b))}
    for L in limits:
        stop, kept, why = rule(S, G, L)
        d = {"stop": recs[stop]["iter"] if stop is not None else None, "why": why,
             "kept": recs[kept]["iter"] if kept is not None else None}
        if kept:
            gain, se = float(S[0] - S[kept]), paired(kept, 0)
            d.update(gain_vs_first=gain, se_gain=se, z_gain=gain / se)
        out["limits"][f"{L:.2f}"] = d
    return out


def main():
    from .__main__ import specs_from
    from .data import load

    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=pathlib.Path)
    ap.add_argument("set_dir", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--set", default="knn_EV_res")
    ap.add_argument("--extend", type=int, default=4)
    ap.add_argument("--rows-cache", type=pathlib.Path, default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(*s):
        print(f"[{time.time() - t0:7.0f} s]", *s, flush=True)

    with open(a.set_dir / "plan.json") as fh:
        plan = json.load(fh)
    with open(a.set_dir / "defect_irls.json") as fh:
        res = json.load(fh)
    s = res["sets"][a.set]
    thetas = np.load(a.set_dir / f"thetas_{a.set}.npy")
    sp = next(x for x in plan["sets"] if x["name"] == a.set)
    dopt = {**plan.get("data", {}), **sp.get("data", {})}
    if dopt != res["data"]:
        raise SystemExit(f"plan data options {dopt} differ from the run's {res['data']}")
    log(f"set {a.set} from {a.set_dir}: {len(s['history'])} recorded iterates, stopped by {s['stop']}; extend {a.extend}")
    P, _ = load(a.run, a.out, log, rows_cache=a.rows_cache, **dopt)
    eng = Engine(P, log=log, **plan.get("engine", {}))
    rb = res["benchmark"]["heldout"]
    for k, v in zip(("rest_E_meV_atom", "rest_F_eV_A"), eng.ref_guard):
        if abs(v - rb[k]) > 1e-6 * abs(rb[k]):
            raise SystemExit(f"benchmark guard {k} {v} differs from the run's {rb[k]}")
    spec = specs_from({**plan, "sets": [sp]}, eng)[0]
    for g in spec.groups:
        if abs(spec.tol[g] - s["spec"]["tol"][g]) > 1e-9 * abs(s["spec"]["tol"][g]):
            raise SystemExit(f"tolerance of {g} {spec.tol[g]} differs from the run's {s['spec']['tol'][g]}")
    recs = replay(eng, spec, s["history"], extend=a.extend, thetas=thetas, log=log)
    se = standard_errors(eng, spec, recs)
    keep = ("iter", "source", "mult", "S", "S_train", "G", "rho_heldout", "rho_train", "e_heldout", "e_train", "report", "rest",
            "S_recorded", "G_recorded", "theta_rel", "update_rel")
    out = {"set": a.set, "set_dir": str(a.set_dir), "groups": spec.groups, "tol": [spec.tol[g] for g in spec.groups],
           "target": spec.target, "guard": spec.guard, "stopped_by_run": s["stop"],
           "iterates": [{k: r[k] for k in keep if k in r} | se["per_iter"][i] for i, r in enumerate(recs)],
           **{k: v for k, v in se.items() if k != "per_iter"}}
    with open(a.out / f"stopse_{a.set}.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    np.savez(a.out / f"stopse_{a.set}.npz", rV=np.array([r["rV"] for r in recs]), r_tr=np.array([r["r_tr"] for r in recs]),
             theta=np.array([r["theta"] for r in recs]), run_of_row=P.run_of_row, groupV=P.groupV, iters=[r["iter"] for r in recs])
    for L, d in out["limits"].items():
        log(f"guard {L}: stop at {d['stop']} ({d['why']}), kept {d['kept']}"
            + (f", gain over it 0 {d['gain_vs_first']:.3f} +- {d['se_gain']:.3f} (z {d['z_gain']:.1f})" if "z_gain" in d else ""))
    if "first_rise" in out:
        f = out["first_rise"]
        log(f"first rise at it {f['iter']} over it {f['best_before']}: +{f['rise']:.4f} +- {f['se']:.4f} (z {f['z']:.2f})")
    log("SE(S) per iterate: " + " ".join(f"{r['iter']}:{p['se_S']:.3f}" for r, p in zip(recs, se["per_iter"])))
    log("done")


if __name__ == "__main__":
    main()
