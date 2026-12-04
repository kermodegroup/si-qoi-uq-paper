"""Silicon property harness on reweighted fits of a defect_irls run, one model per process (JAX compile memory grows
otherwise). Results go to OUT_DIR/qoi/<SET>_<i>.json (i: index into thetas_<SET>.npy) or qoi/benchmark.json, one file
per model (safe for Slurm array tasks), with each QoI's value, DFT value, error (model - DFT) and error / tolerance.
A model whose file exists is skipped. The shared harness (harness.run) also skips any model whose name already has
results, so the harness name carries a hash of the parameters, the E0 offsets and the model file: two different
models never share a name (before 2026-12-03 the name was set and iterate only, and an o3d12 run silently reused
the o4d20 results of the same set names).

    python -m bench.si_qoi_uq.defect_irls.qoi OUT_DIR RUN_DIR SPEC [SPEC ...]
SPEC: benchmark | SET (its primary selection) | SET:i | SET:all | SET@0.05 (selection at another guard limit)

    python -m bench.si_qoi_uq.defect_irls.qoi --list OUT_DIR      (the default model list, one SET:i per line: the
        benchmark, every set's selections at each guard limit, every grid point)
    python -m bench.si_qoi_uq.defect_irls.qoi --all OUT_DIR [--no-benchmark]    (every iterate of every set)
"""
import hashlib
import json
import pathlib
import sys

import numpy as np


def resolve(out, spec):
    if spec == "benchmark":
        return [("benchmark", np.load(out / "theta_benchmark.npy"))]
    res = json.load(open(out / "defect_irls.json"))
    nm, _, k = spec.replace("@", ":@").partition(":")
    s = res["sets"][nm]
    th = np.load(out / f"thetas_{nm}.npy")
    if k == "all":
        idx = range(len(th))
    elif k.startswith("@"):
        idx = [s["selected"][f"{float(k[1:]):.2f}"]]
    elif k:
        idx = [int(k)]
    else:
        idx = [s["primary"]]
    return [(f"{nm}_{i}", th[i]) for i in idx if i is not None]


def harness_name(out, tag, theta, e0, model_npz):
    """The harness model name of one fit: set directory, tag and a content hash of everything the harness model
    is built from (readout parameters, E0 offsets, the base model file's resolved path)."""
    h = hashlib.sha256(np.ascontiguousarray(theta, np.float64).tobytes())
    h.update(np.ascontiguousarray(e0, np.float64).tobytes())
    h.update(str(pathlib.Path(model_npz).resolve()).encode())
    return f"dirls_{out.name}_{tag}_{h.hexdigest()[:12]}"


def default_list(out):
    res = json.load(open(out / "defect_irls.json"))
    tags = ["benchmark"]
    for nm, s in res["sets"].items():
        idx = range(len(s["history"])) if s["spec"].get("grid") else [i for i in s["selected"].values() if i is not None]
        tags += [f"{nm}:{i}" for i in dict.fromkeys(idx)]
    return tags


def all_list(out, benchmark=True):
    res = json.load(open(out / "defect_irls.json"))
    return (["benchmark"] if benchmark else []) + [f"{nm}:{i}" for nm, s in res["sets"].items() for i in range(len(s["history"]))]


def main():
    if sys.argv[1] == "--list":
        print("\n".join(default_list(pathlib.Path(sys.argv[2]))))
        return
    if sys.argv[1] == "--all":
        print("\n".join(all_list(pathlib.Path(sys.argv[2]), "--no-benchmark" not in sys.argv)))
        return
    from ..harness import qois, run, save_samples
    from ..linear import LinearACE
    from ..propagate import KEYS, tol_abs

    out, rundir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    (out / "qoi").mkdir(exist_ok=True)
    for spec in sys.argv[3:]:
        for tag, th in resolve(out, spec):
            qf = out / "qoi" / f"{tag}.json"
            if qf.exists():
                print("have", tag, flush=True)
                continue
            th_b = np.load(out / "theta_benchmark.npy")
            lin = LinearACE(rundir / "model.npz")
            if len(th_b) == lin.len_readout + lin.NZ:
                lin.e0_cols, lin.p = True, len(th_b)
                lin.E0_pre = np.asarray(lin.model.E0, np.float64) - th_b[lin.len_readout:]
            f = out / f"samples_{tag}.npz"
            name = harness_name(out, tag, th, lin.E0_pre, rundir / "model.npz")
            save_samples(f, name, rundir / "model.npz", th[None], lin, theta_mean=th)
            run(f, [0], mean=True, log=lambda m: print(m, flush=True))
            q = qois(f"SIQ_{name}")
            import compare                                   # on sys.path once qois() has run
            ref = compare.qois("CASTEP")
            row = {}
            for k in KEYS:
                v, r = q.get(k), ref.get(k)
                if v is None or r is None or not np.isscalar(v) or not np.isscalar(r):
                    continue
                t = tol_abs(k, r)
                row[k] = {"value": float(v), "dft": float(r), "err": float(v - r), "err_tol": float((v - r) / t)}
            json.dump(row, open(qf, "w"), indent=1)
            print("done", tag, flush=True)


if __name__ == "__main__":
    main()
