"""Run a pre-registered plan of point-defect reweighting sets on a benchmark BLR run.

    python -m bench.si_qoi_uq.defect_irls RUN_DIR OUT_DIR [--plan PLAN.json] [--only SET,SET] [--rows-cache DIR]

RUN_DIR: the benchmark fit (cmd.txt, theta_map.json, model.npz). The plan (default plans/knn_ev_guard.json, the method) is copied
into OUT_DIR with its sha256 before anything runs: results and the rule they were selected by travel together.
A tolerance "x0.5" means 0.5 x the benchmark fit's training value of that group's metric.
Data options (bulk reference, site groups, validation scheme) come from the plan's "data" and each set's "data"; the
sets run in one process must share them (run sets with different data options as separate --only jobs). The plan's
"engine" options go to Engine (e.g. {"defect_leaves": true} for whole-cell multipliers).
Outputs: OUT_DIR/defect_irls.json (every set: rule, stop reason, selected iterations, full history), thetas_<set>.npy
(one theta per iteration or grid point), theta_benchmark.npy. Then the harness: python -m bench.si_qoi_uq.defect_irls.qoi.
"""
import argparse
import dataclasses
import hashlib
import json
import pathlib
import time

import numpy as np

from .engine import Engine, SetSpec

HERE = pathlib.Path(__file__).parent


def specs_from(plan, eng):
    rule = plan.get("rule", {})
    bt = eng.bench_eval["train"]
    kind = {g[0]: g[1] for g in eng.P.groups}
    out = []
    for s in plan["sets"]:
        target = s.get("target", rule.get("target", "intercept"))
        tol = {}
        for g, v in s["tol"].items():
            if isinstance(v, str) and v.startswith("x"):
                d = bt[g]
                base = d["mean_abs"] if (kind[g] == "V" or target == "mean_abs") else abs(d[target])
                tol[g] = float(v[1:]) * base
            else:
                tol[g] = float(v)
        kw = {k: v for k, v in {**rule, **s}.items() if k in {f.name for f in dataclasses.fields(SetSpec)}}
        kw.update(tol=tol, target=target, limits=tuple(kw.get("limits", (0.05, 0.10, 0.15))))
        out.append(SetSpec(**kw))
    return out


def main():
    from .data import load

    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--plan", type=pathlib.Path, default=HERE / "plans" / "knn_ev_guard.json")
    ap.add_argument("--only", default="")
    ap.add_argument("--rows-cache", type=pathlib.Path, default=None, help="cached design rows (data._rows)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(*s):
        print(f"[{time.time() - t0:7.0f} s]", *s, flush=True)

    raw = a.plan.read_bytes()
    plan = json.loads(raw)
    sha = hashlib.sha256(raw).hexdigest()
    (a.out / "plan.json").write_bytes(raw)
    log(f"plan {a.plan} sha256 {sha[:16]}")

    only = set(a.only.split(",")) - {""}
    names = [s["name"] for s in plan["sets"]]
    run_sets = [s for s in plan["sets"] if not only or s["name"] in only]
    if only - set(names):
        raise SystemExit(f"unknown sets {sorted(only - set(names))}")
    dopts = [json.dumps({**plan.get("data", {}), **s.get("data", {})}, sort_keys=True) for s in run_sets]
    if len(set(dopts)) != 1:
        raise SystemExit("the selected sets have different data options: run them as separate --only jobs")
    dopt = json.loads(dopts[0])
    log(f"data options {dopt}")
    P, extra = load(a.run, a.out, log, rows_cache=a.rows_cache, **dopt)
    eng = Engine(P, log=log, **plan.get("engine", {}))
    be = eng.bench_eval
    log("benchmark held-out: " + "  ".join(f"{k} {v:+.3f}" if not isinstance(v, dict) else
                                         f"{k} int {v.get('intercept', np.nan):+.3f} bias {v.get('bias', np.nan):+.3f} "
                                         f"|r| {v['mean_abs']:.3f}" for k, v in be["heldout"].items()))
    np.save(a.out / "theta_benchmark.npy", be["theta"])
    res_f = a.out / "defect_irls.json"
    res = json.load(open(res_f)) if res_f.exists() else {}
    keep = {k: v for k, v in extra.items() if k in ("sigma", "n_train", "n_pairs", "guard", "ref")}
    res.update({"plan_sha256": sha, "run": str(a.run), "extra": keep, "data": dopt, "groups": P.groups,
                "benchmark": {k: v for k, v in be.items() if k != "theta"}})
    res.setdefault("sets", {})
    for spec in specs_from({**plan, "sets": run_sets}, eng):
        if only and spec.name not in only:
            continue
        r, thetas = eng.run_set(spec)
        res["sets"][spec.name] = r
        np.save(a.out / f"thetas_{spec.name}.npy", thetas)
        json.dump(res, open(res_f, "w"), indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
