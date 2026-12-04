"""Markdown table of a defect_irls run: per set the stop reason, selected iteration, multipliers, held-out score,
guard, test-split errors and (if qoi/ has them) the point-defect QoI errors and the count within tolerance.

    python -m bench.si_qoi_uq.defect_irls.summary OUT_DIR [> table.md]
"""
import json
import pathlib
import sys

import numpy as np

DEF = (("vacancy_energy", "vac"), ("dumbbell_interstitial_energy", "dumb"), ("hexagonal_interstitial_energy", "hex"),
       ("tetrahedral_interstitial_energy", "tet"))


def main():
    out = pathlib.Path(sys.argv[1])
    res = json.load(open(out / "defect_irls.json"))
    q = {f.stem: json.load(open(f)) for f in sorted((out / "qoi").glob("*.json"))}
    head = ["set", "stop", "sel", "mult", "S held-out", "G", "test E meV/at", "test F eV/A"] + [f"{s} err eV" for _, s in DEF] + \
        ["within tol"]
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))

    def qcols(tag):
        if tag not in q:
            return ["–"] * (len(DEF) + 1)
        r = q[tag]
        n = sum(abs(v["err_tol"]) <= 1 for v in r.values())
        return [f"{r[k]['err']:+.3f}" if k in r else "–" for k, _ in DEF] + [f"{n}/{len(r)}"]
    b = res["benchmark"]
    print("| " + " | ".join(["benchmark", "", "", "", "", "1", f"{b['report'].get('test_E_meV_atom', np.nan):.3f}",
                               f"{b['report'].get('test_F_eV_A', np.nan):.4f}"] + qcols("benchmark")) + " |")
    for nm, s in res["sets"].items():
        i = s["primary"]
        if i is None:
            print(f"| {nm} | {s['stop']} | none admissible |")
            continue
        h = s["history"][i]
        m = " ".join(f"{v:.3g}" for v in h["mult"].values())
        print("| " + " | ".join([nm, s["stop"], f"{h['iter']}", m, f"{h['S']:.3f}", f"{h['G']:.3f}",
                                   f"{h['report'].get('test_E_meV_atom', np.nan):.3f}", f"{h['report'].get('test_F_eV_A', np.nan):.4f}"] +
                                  qcols(f"{nm}_{i}")) + " |")


if __name__ == "__main__":
    main()
