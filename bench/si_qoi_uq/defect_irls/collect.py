"""Collect the numbers behind the defect_irls figures from finished runs into results/defect_irls/ (small JSON files,
committed), so that figures.py reads results/ only, as the paper's own figures do.  Run layout under RUNS (on Sulis
/home/shared/su007/albapa/facu/acejax/si/runs; the job scripts in sulis/ write it):
  dirls_knn/knn_grid, dirls_abs/abs_grid, dirls_ev/knn_EV_res      o4d20: the two constant-weight sweeps and the IRLS path
  dirls_knn/knn_E/qoi/benchmark.json                               o4d20: the benchmark fit's properties
  dirls_o3d12_v2/{knn_grid,abs_grid,knn_EV_res}                    o3d12 (its benchmark properties in knn_grid/qoi)
  dirls_cr3/<fit>/*_intervals.json                                 the paper's headline intervals of a fit (cr3.py assemble)
  dirls_cr3_runs/<fit>/dirls_cr3_*_runs_*.json                     its jackknife factor with MD-run clusters (cr3.py factor
                                                                   --clusters runs; benchmark and kept fit of each model)
  siq/harness/test-runner, siq/harness/test-results                 the harness outputs of the never-fitted tests of each fit's
                                                                   mean model (sulis/extra_tests.sbatch) and the framework's
                                                                   CASTEP results
  dirls_stopse/<model>_knn_EV_res/stopse_knn_EV_res.json           the stopping replay with standard errors (stopse.py)

    python -m bench.si_qoi_uq.defect_irls.collect RUNS
        -> results/defect_irls/{sweeps,irls_path,intervals,stopping,clusters,overall}.json
"""
import json
import pathlib
import sys

import numpy as np

from ..assemble import Z95
from ..propagate import crps_gauss

RES = pathlib.Path(__file__).resolve().parents[1] / "results" / "defect_irls"
DEF = ("vacancy_energy", "dumbbell_interstitial_energy", "hexagonal_interstitial_energy", "tetrahedral_interstitial_energy")
MODELS = {"o4d20": {"knn_grid": "dirls_knn/knn_grid", "abs_grid": "dirls_abs/abs_grid", "knn_EV_res": "dirls_ev/knn_EV_res",
                    "benchmark": "dirls_knn/knn_E/qoi/benchmark.json"},
          "o3d12": {"knn_grid": "dirls_o3d12_v2/knn_grid", "abs_grid": "dirls_o3d12_v2/abs_grid",
                    "knn_EV_res": "dirls_o3d12_v2/knn_EV_res", "benchmark": "dirls_o3d12_v2/knn_grid/qoi/benchmark.json"}}
FITS = ("o4d20_benchmark", "o4d20_knn_EV_res_0", "o4d20_knn_EV_res_6", "o3d12_benchmark", "o3d12_knn_EV_res_4")
EXTRA = {"diinterstitial-64-energy": "diinterstitial-64", "grain_boundary_112_Sigma3_tilt": "grain_boundary_112_Sigma3_tilt",
         "vacancy-path-ref": "vacancy-path"}         # harness test -> the framework's CASTEP result for the same structures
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


def factor(d):
    """The jackknife factor record of a run directory (cr3.py factor), not its assembled intervals."""
    ps = [p for p in sorted(d.glob("dirls_cr3_*.json")) if not p.name.endswith("_intervals.json")]
    if not ps:
        raise SystemExit(f"no jackknife factor in {d}")
    return load(ps[-1])


def clusters(iv, fac):
    """Defect intervals with configuration clusters (the paper) and with MD-run clusters, delta-method sigma x lam_F for
    both (like for like: there is no committee with run clusters), plus the paper's headline (configuration clusters,
    the committee sigma where the two differ by more than 10 %).  CRPS in units of the tolerance, as the paper's scores."""
    rows = {r["qoi"]: r for r in iv["rows"]}
    err, tol = np.array([rows[k]["Q_hat"] - rows[k]["dft"] for k in DEF]), np.array([rows[k]["tol"] for k in DEF])
    lam = {"configs": iv["coverage"]["lam_F"], "runs": fac["lam"]["F"]}
    sig = {"configs_headline": np.array([rows[k]["sigma"] for k in DEF]),
           "configs_delta": lam["configs"] * np.array([rows[k]["sigma_delta_lam1"] for k in DEF]),
           "runs_delta": lam["runs"] * np.array([fac["sigma_delta_lam1"][k] for k in DEF])}
    out = {"qoi": list(DEF), "err": err.tolist(), "tol": tol.tolist(), "lam_F": lam, "n_clusters_runs": fac["C"]}
    for k, s in sig.items():
        out[k] = {"sigma": s.tolist(), "half95": (Z95 * s).tolist(), "covered": [bool(abs(e) <= Z95 * x) for e, x in zip(err, s)],
                  "crps": float(np.mean(crps_gauss(err / tol, s / tol)))}
    return out


def test_errors(d):
    """Test-split RMS errors (energy meV/atom, force eV/A) of the benchmark fit and of every iterate of a run's
    knn_EV_res set (index -> errors), from the run's own report."""
    run = load(d / "defect_irls.json")

    def f(r):
        return {"E_meV_atom": r["test_E_meV_atom"], "F_eV_A": r["test_F_eV_A"]}
    return {"benchmark": f(run["benchmark"]["report"]), **{h["index"]: f(h["report"]) for h in run["sets"]["knn_EV_res"]["history"]}}


def never_fitted(H, names):
    """Structures of the testing framework that no fit and no stopping rule uses, for the mean model of each fit (harness
    names): six di-interstitials (64-site cell) and the (112) Sigma3 tilt grain boundary against the framework's CASTEP
    results, and the barrier of the model's own relaxed vacancy path (vacancy-path-ref, NEB).  The framework's CASTEP
    vacancy path (test-results/...-vacancy-path) is not a result of that NEB test, so its barrier is kept as a reference
    value only, not compared.  H: the harness run root (test-runner/ and the framework's test-results/)."""
    ref = {t: load(H / "test-results" / f"model-CASTEP_ASE-test-{c}-properties.json") for t, c in EXTRA.items()}
    di_ref, gb_ref = ref["diinterstitial-64-energy"], ref["grain_boundary_112_Sigma3_tilt"]["gb_energy"]
    vp_ref = np.array(ref["vacancy-path-ref"]["vacancy_path"])
    out = {}
    for fit, name in names.items():
        pr = {t: load(H / "test-runner" / f"model-{name}-test-{t}-properties.json") for t in EXTRA}
        di, gb = pr["diinterstitial-64-energy"], pr["grain_boundary_112_Sigma3_tilt"]["gb_energy"]
        vp = np.array(pr["vacancy-path-ref"]["vacancy_path"])
        err = {k.replace("diinterstitial_formation_energy_", ""): di[k] - v for k, v in di_ref.items()}
        out[fit] = {"harness_name": name, "diinterstitial_err": err, "diinterstitial_mean_abs_err": float(np.mean(np.abs(list(err.values())))),
                    "gb_energy": gb, "gb_rel_err": (gb - gb_ref) / gb_ref, "vacancy_neb_barrier": float(vp.max() - vp[0])}
    return out, {"diinterstitial": di_ref, "gb_energy": gb_ref, "castep_vacancy_path_barrier": float(vp_ref.max() - vp_ref[0])}


def overall(iv, path, tests, nf):
    """Every property of every fit: model - DFT over the tolerance, how many are within tolerance and in their 95 %
    interval (configuration clusters, as the paper), the guard G, the test-split errors and the never-fitted structures."""
    out = {}
    for n in FITS:
        m = n.split("_")[0]
        it = None if n.endswith("_benchmark") else int(n.rsplit("_", 1)[1])
        rows = iv[n]["rows"]
        G = 1.0 if it is None else next(i["G"] for i in path[m]["iterates"] if i["iter"] == it)
        out[n] = {"model": m, "iterate": it, "G": G, "test": tests[m]["benchmark" if it is None else it],
                  "within_tolerance": sum(r["tol"] is not None and abs(r["err"]) <= r["tol"] for r in rows),
                  "n_with_tolerance": sum(r["tol"] is not None for r in rows), "covered95": iv[n]["coverage"]["k95"],
                  "properties": {r["qoi"]: {"err": r["err"], "tol": r["tol"],
                                            "err_over_tol": None if r["tol"] is None else r["err"] / r["tol"]} for r in rows},
                  "never_fitted": nf[n]}
    return out


def main(R):
    RES.mkdir(parents=True, exist_ok=True)
    sweeps = {m: {"benchmark": props(load(R / p["benchmark"])), **{n: sweep(R / p[n], n) for n in ("knn_grid", "abs_grid")}}
              for m, p in MODELS.items()}
    path = {m: irls_path(R / p["knn_EV_res"]) for m, p in MODELS.items()}
    iv = {n: intervals(R / "dirls_cr3" / n) for n in FITS}
    stop = {m: load(R / "dirls_stopse" / f"{m}_knn_EV_res" / "stopse_knn_EV_res.json") for m in MODELS}
    cl = {}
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
        for fit, n in (("benchmark", f"{m}_benchmark"), ("kept", f"{m}_knn_EV_res_{kept}")):
            fac = factor(R / "dirls_cr3_runs" / n)
            assert (fac["clusters"] == "runs" and fac["model"].startswith(m) and fac["spec"] == iv[n]["spec"]
                    and fac["multipliers"] == iv[n]["multipliers"]), (n, "the run-cluster factor is not this fit")
            c = cl[f"{m}_{fit}"] = {"fit": n, **clusters(iv[n], fac)}
            print(f"  {n:20s} defects covered, delta-method sigma: {sum(c['configs_delta']['covered'])}/4 with configuration "
                  f"clusters (CRPS {c['configs_delta']['crps']:.2f}), {sum(c['runs_delta']['covered'])}/4 with MD-run "
                  f"clusters (CRPS {c['runs_delta']['crps']:.2f})")
    names = {n: load(last(R / "dirls_cr3" / n, "*_intervals.json"))["fit"]["mean_name"] for n in FITS}
    nf, nf_ref = never_fitted(R / "siq" / "harness", names)
    tests = {m: test_errors(R / p["knn_EV_res"]) for m, p in MODELS.items()}
    ov = {"fits": overall(iv, path, tests, nf), "never_fitted_reference": nf_ref}
    for n, o in ov["fits"].items():
        print(f"  {n:20s} within tolerance {o['within_tolerance']}/{o['n_with_tolerance']}, in 95 % intervals {o['covered95']}, "
              f"G {o['G']:.3f}, test E {o['test']['E_meV_atom']:.3f} meV/atom, F {o['test']['F_eV_A']:.4f} eV/A, "
              f"di-interstitials mean |err| {o['never_fitted']['diinterstitial_mean_abs_err']:.2f} eV, "
              f"grain boundary {100 * o['never_fitted']['gb_rel_err']:+.1f} %")
    for name, obj in (("sweeps", sweeps), ("irls_path", path), ("intervals", iv), ("stopping", stop), ("clusters", cl),
                      ("overall", ov)):
        with open(RES / f"{name}.json", "w") as fh:
            json.dump(obj, fh, indent=1)
    print("wrote", ", ".join(sorted(p.name for p in RES.glob("*.json"))))


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
