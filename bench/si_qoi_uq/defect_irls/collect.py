"""Collect the numbers behind the defect_irls figures from finished runs into results/defect_irls/ (small JSON files,
committed), so that figures.py reads results/ only, as the paper's own figures do.  Run layout under RUNS (on Sulis
/home/shared/su007/albapa/facu/acejax/si/runs; the job scripts in sulis/ write it):
  dirls_knn/knn_grid, dirls_abs/abs_grid, dirls_ev/knn_EV_res      o4d20: the two constant-weight sweeps and the IRLS path
  dirls_knn/knn_E/qoi/benchmark.json                               o4d20: the benchmark fit's properties
  dirls_o3d12_v2/{knn_grid,abs_grid,knn_EV_res}                    o3d12 (its benchmark properties in knn_grid/qoi)
  dirls_cr3/<fit>/*_intervals.json                                 the paper's headline intervals of a fit (cr3.py assemble)
  dirls_stopse/<model>_knn_EV_res/stopse_knn_EV_res.json           the stopping replay with standard errors (stopse.py)

    python -m bench.si_qoi_uq.defect_irls.collect RUNS     -> results/defect_irls/{sweeps,irls_path,intervals,stopping}.json
"""
import json
import pathlib
import sys

import numpy as np

RES = pathlib.Path(__file__).resolve().parents[1] / "results" / "defect_irls"
DEF = ("vacancy_energy", "dumbbell_interstitial_energy", "hexagonal_interstitial_energy", "tetrahedral_interstitial_energy")
MODELS = {"o4d20": {"knn_grid": "dirls_knn/knn_grid", "abs_grid": "dirls_abs/abs_grid", "knn_EV_res": "dirls_ev/knn_EV_res",
                    "benchmark": "dirls_knn/knn_E/qoi/benchmark.json"},
          "o3d12": {"knn_grid": "dirls_o3d12_v2/knn_grid", "abs_grid": "dirls_o3d12_v2/abs_grid",
                    "knn_EV_res": "dirls_o3d12_v2/knn_EV_res", "benchmark": "dirls_o3d12_v2/knn_grid/qoi/benchmark.json"}}
FITS = ("o4d20_benchmark", "o4d20_knn_EV_res_0", "o4d20_knn_EV_res_6", "o3d12_benchmark", "o3d12_knn_EV_res_4")
ROW_KEYS = ("qoi", "Q_hat", "dft", "err", "tol", "sigma", "half95", "source", "z", "cov68", "cov95", "sigma_delta_lam1",
            "sigma_committee_lam1")


def load(p):
    with open(p) as fh:
        return json.load(fh)


def last(d, pattern):
    """The newest output of a run directory (names carry a content hash; a rerun adds a file, never overwrites one)."""
    ps = sorted(d.glob(pattern))
    if not ps:
        raise SystemExit(f"no {pattern} in {d}")
    return ps[-1]


def props(q):
    """{QoI: {value, dft, err}} of one property-harness output (qoi.py)."""
    return {k: {f: v[f] for f in ("value", "dft", "err")} for k, v in q.items()}


def sweep(d, name):
    """A constant-multiplier set: one entry per grid point with the weight on the defect rows, the guard G and the
    properties.  knn_grid stores the multiplier of the difference rows (x1 = the rows at their base weight); abs_grid stores
    m, a duplicate of each defect cell's own energy row, so the cell's total weight is sqrt(1 + m^2) x base."""
    out = []
    for h in load(d / "defect_irls.json")["sets"][name]["history"]:
        m = float(h["iter"])
        out.append({"weight": float(np.sqrt(1 + m * m)) if name == "abs_grid" else m, "multiplier": m, "G": h["G"],
                    "properties": props(load(d / "qoi" / f"{name}_{h['index']}.json"))})
    return out


def irls_path(d):
    """The IRLS path as run: per iterate the group multipliers, the scores S (leave-one-run-out) and S_train, the guard G
    and the properties.  The replay in stopse.py recomputes S and G (to 1e-6) and adds standard errors."""
    run = load(d / "defect_irls.json")
    s = run["sets"]["knn_EV_res"]
    its = [{"iter": h["iter"], "mult": h["mult"], "S": h["S"], "S_train": h["S_train"], "G": h["G"],
            "properties": props(load(d / "qoi" / f"knn_EV_res_{h['index']}.json"))} for h in s["history"]]
    return {"plan_sha256": run["plan_sha256"], "groups": [g[0] for g in run["groups"]], "selected": s["selected"], "iterates": its}


def intervals(d):
    j = load(last(d, "*_intervals.json"))
    f = j["fit"]
    return {"spec": f["spec"], "multipliers": f.get("multipliers"), "coverage": j["coverage"],
            "rows": [{k: r.get(k) for k in ROW_KEYS} for r in j["rows"]]}


def main(R):
    RES.mkdir(parents=True, exist_ok=True)
    sweeps = {m: {"benchmark": props(load(R / p["benchmark"])), **{n: sweep(R / p[n], n) for n in ("knn_grid", "abs_grid")}}
              for m, p in MODELS.items()}
    path = {m: irls_path(R / p["knn_EV_res"]) for m, p in MODELS.items()}
    iv = {n: intervals(R / "dirls_cr3" / n) for n in FITS}
    stop = {m: load(R / "dirls_stopse" / f"{m}_knn_EV_res" / "stopse_knn_EV_res.json") for m in MODELS}
    for m in MODELS:
        L = f"{stop[m]['guard']:.2f}"
        kept = stop[m]["limits"][L]["kept"]
        assert path[m]["selected"][L] == kept, (m, "the run and its replay keep different iterates")
        assert f"{m}_knn_EV_res_{kept}" in iv, (m, "no intervals for the kept iterate")
        print(f"{m}: kept iterate {kept} (stop {stop[m]['limits'][L]['stop']}, {stop[m]['limits'][L]['why']})")
        for n in (f"{m}_benchmark", f"{m}_knn_EV_res_{kept}"):
            rows = {r["qoi"]: r for r in iv[n]["rows"]}
            print(f"  {n:20s} defect err (eV) " + " ".join(f"{rows[k]['err']:+.3f}" for k in DEF)
                  + f" | {iv[n]['coverage']['k95']}/{iv[n]['coverage']['n']} in their 95 % intervals")
    for name, obj in (("sweeps", sweeps), ("irls_path", path), ("intervals", iv), ("stopping", stop)):
        with open(RES / f"{name}.json", "w") as fh:
            json.dump(obj, fh, indent=1)
    print("wrote", ", ".join(sorted(p.name for p in RES.glob("*.json"))))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
