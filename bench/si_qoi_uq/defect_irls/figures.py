"""The defect_irls figures and the README's tables of all properties, from results/defect_irls/ (collect.py) and the paper's
results/qoi_uq.csv only.  The figures are in the paper's style (bench/si_qoi_uq/figures.py: its context, surface, inks and
categorical slots).  Colours follow the entity in every figure: the benchmark (paper) fit slot 1, the kept IRLS fit slot 2,
the difference rows at base weight slot 5, the defect energies weighted directly slot 3.

    python -m bench.si_qoi_uq.defect_irls.figures      -> figures/defect_irls/fig{1..4}_*.{png,pdf}; prints the table
"""
import csv
import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .. import figures as F
from ..assemble import Z95
from ..propagate import COVER_KEYS, PHONON

HERE = pathlib.Path(__file__).resolve().parents[1]
RES, OUT = HERE / "results" / "defect_irls", HERE / "figures" / "defect_irls"
EL = ("diamond_bulk_modulus", "diamond_c11", "diamond_c12", "diamond_c44")
DEFECTS = ("vacancy", "dumbbell", "hexagonal", "tetrahedral")
LIGHT = "#d9d8d3"                                     # the standard-error band
TOL_BAND = "#ecebe6"                                  # the tolerance band, as the paper's figures


def load():
    R = {}
    for n in ("sweeps", "intervals", "stopping", "clusters", "overall"):
        with open(RES / f"{n}.json") as fh:
            R[n] = json.load(fh)
    return R


def kept_iterate(R, m):
    s = R["stopping"][m]
    return s["limits"][f"{s['guard']:.2f}"]["kept"]


def _legend_top(fig, handles, labels, ncol, pad_in, **adjust):
    """One legend above all panels, with its measured height reserved (as figures._top_legend) plus pad_in inches."""
    leg = fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False, fontsize="x-small", bbox_to_anchor=(0.5, 1.0))
    fig.canvas.draw()
    frac = leg.get_window_extent().height / fig.bbox.height
    fig.subplots_adjust(top=1 - frac - pad_in / fig.get_figheight(), **adjust)


def defect_intervals(R, out=OUT, name="fig1_defect_intervals"):
    """The paper's Fig. 6 (figures.model_compare, headline panel) for three o4d20 fits: the benchmark (its published
    intervals), the difference rows at base weight (knn_EV_res iterate 0, no reweighting) and the kept IRLS iterate.
    Per property (Q - Q_DFT) / tol with the 95 % interval (CR3 x lam_F headline), DFT a cross at 0, a symmetric-log axis
    linear within +-1 tolerance.  Slots 3 and 4 fail the normal-vision floor next to slot 1, so iterate 0 is slot 5."""
    with open(HERE / "results" / "qoi_uq.csv") as fh:
        paper = {r["qoi"]: {k: float(r[k]) for k in ("mean", "dft", "tol", "sigma")} for r in csv.DictReader(fh)
                 if r["model"] == "o4d20" and r["method"] == "CR3-headline" and r["scale"] == "lam_F"}

    def ours(n):
        return {r["qoi"]: {"mean": r["Q_hat"], "dft": r["dft"], "tol": r["tol"], "sigma": r["sigma"]}
                for r in R["intervals"][n]["rows"] if r.get("tol")}
    k = kept_iterate(R, "o4d20")
    it0, kept = ours("o4d20_knn_EV_res_0"), ours(f"o4d20_knn_EV_res_{k}")
    for q in COVER_KEYS:                                 # one DFT reference for every model
        assert all(abs(r[q]["dft"] - paper[q]["dft"]) < 1e-9 * max(1.0, abs(paper[q]["dft"])) for r in (it0, kept))
    models = (("benchmark (paper fit)", paper, 1), ("difference rows at base weight (iterate 0)", it0, 5),
              (f"IRLS, energies + virials (iterate {k})", kept, 2))
    fig, ax = plt.subplots(figsize=F._size(11, 4.6), facecolor=F.SURFACE)
    F._style(ax)
    x = np.arange(len(COVER_KEYS))
    ax.axhspan(-1, 1, color=TOL_BAND, zorder=0, label="± 1 tolerance")
    ax.axhline(0, color=F.GRID, lw=0.8, zorder=1)
    summary = {}
    for j, (lab, r, slot) in enumerate(models):
        e = np.array([(r[q]["mean"] - r[q]["dft"]) / r[q]["tol"] for q in COVER_KEYS])
        h = np.array([Z95 * r[q]["sigma"] / r[q]["tol"] for q in COVER_KEYS])
        cov = int((np.abs(e) <= h).sum())
        summary[lab] = {"covered": cov, "within_tolerance": int((np.abs(e) <= 1).sum()), "median_sigma_over_tol": float(np.median(h / Z95))}
        ax.errorbar(x + (j - 1) * 0.26, e, yerr=h, fmt=F.MARK[slot], ms=6.5 if F.MARK[slot] == "P" else 5.5, color=F.CAT[slot],
                    ecolor=F.CAT[slot], elinewidth=1.8, capsize=2.5, mec=F.SURFACE, mew=0.8, zorder=3,
                    label=f"{lab}: {cov}/{len(e)} covered, σ/tol {np.median(h / Z95):.2f}")
    ax.scatter(x, np.zeros(len(x)), marker="x", s=46, color=F.INK, linewidths=1.6, label="DFT (CASTEP)", zorder=4)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylabel("(Q − Q$_\\mathrm{DFT}$) / tol", color=F.INK, fontsize="small")
    hs, ls_ = ax.get_legend_handles_labels()
    order = [i for i, l_ in enumerate(ls_) if l_ not in ("± 1 tolerance", "DFT (CASTEP)")] + \
        [ls_.index("DFT (CASTEP)"), ls_.index("± 1 tolerance")]          # the models first, in one column
    ax.legend([hs[i] for i in order], [ls_[i] for i in order], fontsize="x-small", frameon=False, ncol=2,
              columnspacing=1.0, handletextpad=0.3, loc="lower left", bbox_to_anchor=(0, 1.13))
    ax.set_xticks(x, [F.short(q) for q in COVER_KEYS], rotation=60, ha="right")
    fig.tight_layout()
    F._save(fig, out, name)
    return summary


def stopping(R, out=OUT, name="fig2_stopping"):
    """The stopping signals of the IRLS path per model (stopse.py).  Left: the defect score S with one MD run left out
    (its jackknife standard error over the runs as a band) and on the training rows, against the iterate.  Right: the
    guard G (leave-one-out error on 200 training configurations that are never reweighted; benchmark fit = 1) with the
    10 % limit.  The kept iterate (the lowest S before the first iterate past the guard or with S rising) is the slot-2
    diamond; iterates past the recorded run (stopse.py --extend) are open markers.  Monochrome otherwise: the two scores
    are one quantity on two sets of rows, not two entities."""
    models = [m for m in ("o4d20", "o3d12") if m in R["stopping"]]
    fig, axes = plt.subplots(len(models), 2, figsize=F._size(11, 3.3 * len(models)), facecolor=F.SURFACE, squeeze=False,
                             gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.25, "hspace": 0.45})
    summary = {}
    for r, m in enumerate(models):
        d = R["stopping"][m]
        its = d["iterates"]
        k = np.array([i["iter"] for i in its])
        S, St, G, se = (np.array([i[f] for i in its]) for f in ("S", "S_train", "G", "se_S"))
        ext = np.array([i["source"] == "extended" for i in its])
        lim = d["limits"][f"{d['guard']:.2f}"]
        kept, stop = lim["kept"], lim["stop"]
        summary[m] = {"kept": kept, "stop": stop, "why": lim["why"], "S_min_at": int(k[np.argmin(S)]), "G_at_S_min": float(G[np.argmin(S)])}
        ax, axg = axes[r]
        for a in (ax, axg):
            F._style(a)
            if stop is not None:
                a.axvline(stop - 0.5, color=F.MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)
        ax.fill_between(k, S - se, S + se, color=LIGHT, lw=0, zorder=1)
        for a, ys in ((ax, ((S, "-"), (St, "--"))), (axg, ((G, "-"),))):
            for y, ls in ys:
                a.plot(k, y, color=F.INK, lw=1.3, ls=ls, zorder=2)
                a.plot(k[~ext], y[~ext], ls="none", marker="o", ms=3.6, color=F.INK, mec=F.SURFACE, mew=0.5, zorder=3)
                a.plot(k[ext], y[ext], ls="none", marker="o", ms=3.6, mfc=F.SURFACE, mec=F.INK, mew=0.9, zorder=3)
        axg.axhline(1 + d["guard"], color=F.MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
        i = int(np.flatnonzero(k == kept)[0])
        for a, y in ((ax, S[i]), (axg, G[i])):
            a.plot([kept], [y], ls="none", marker="D", ms=6, color=F.CAT[2], mec=F.SURFACE, mew=0.7, zorder=5)
        ax.set_title(f"{m}: defect score", color=F.INK, fontsize="small", loc="left")
        axg.set_title(f"{m}: guard G", color=F.INK, fontsize="small", loc="left")
        ax.set_ylabel("score (lower is better)", color=F.INK, fontsize="x-small")
        if G.max() > 1.6:
            axg.set_yscale("log")
            axg.set_yticks([1, 1.1, 1.5, 2, 3], ["1", "1.1", "1.5", "2", "3"])
            axg.minorticks_off()
        for a in (ax, axg):
            a.set_xticks(k)
            a.set_xlim(k.min() - 0.4, k.max() + 0.4)
            if r == len(models) - 1:
                a.set_xlabel("IRLS iterate", color=F.INK, fontsize="x-small")
    handles = [Line2D([], [], color=F.INK, lw=1.3, marker="o", ms=3.6, mec=F.SURFACE),
               Patch(color=LIGHT), Line2D([], [], color=F.INK, lw=1.3, ls="--", marker="o", ms=3.6, mec=F.SURFACE),
               Line2D([], [], ls="none", marker="o", ms=3.6, mfc=F.SURFACE, mec=F.INK),
               Line2D([], [], ls="none", marker="D", ms=6, color=F.CAT[2], mec=F.SURFACE),
               Line2D([], [], color=F.MUTED, lw=0.8, ls=(0, (4, 3))), Line2D([], [], color=F.MUTED, lw=0.8, ls=(0, (1, 2)))]
    labels = ["one MD run left out", "± 1 standard error over the runs", "training rows", "continued past the run",
              "kept iterate", "10 % guard", "stop"]
    _legend_top(fig, handles, labels, 4, 0.32, bottom=0.1, left=0.08, right=0.99)
    F._save(fig, out, name)
    return summary


def elastic_vs_weight(R, out=OUT, name="fig3_elastic_vs_weight"):
    """The diamond elastic constants as the point-defect energies are weighted up, by one multiplier on every defect cell
    (vacancy, interstitial, divacancy), in two ways: the difference rows (defect cell minus large-cell cold bulk at the
    same volume per site, knn_grid; x1 = the rows at base weight) and the defect cells' own energy rows (abs_grid; x1 =
    the benchmark fit itself).  Columns B, C11, C12, C44 as (model - DFT) / DFT in %, with the harness tolerance (10 % of
    DFT) shaded, and the guard G last, so the two weightings are compared at equal cost.  Rows: o4d20 and o3d12."""
    models = [m for m in ("o4d20", "o3d12") if m in R["sweeps"]]
    series = (("difference rows (defect − bulk)", "knn_grid", 2, "-"), ("defect energies directly (×1 = benchmark fit)", "abs_grid", 3, "--"))
    fig, axes = plt.subplots(len(models), 5, figsize=F._size(11, 2.6 * len(models)), facecolor=F.SURFACE, sharex=True, squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.05], "wspace": 0.42, "hspace": 0.35})
    pct = lambda q, k: 100 * q[k]["err"] / q[k]["dft"]
    summary = {}
    for r, m in enumerate(models):
        sw = R["sweeps"][m]
        data = {nm: [(round(p["weight"]), p["G"], p["properties"]) for p in sw[nm]] for _, nm, _, _ in series}
        data["abs_grid"] = [(1, 1.0, sw["benchmark"])] + data["abs_grid"]
        lo = min(pct(q, k) for s in data.values() for _, _, q in s for k in EL)
        hi = max(pct(q, k) for s in data.values() for _, _, q in s for k in EL)
        xg, gg = np.log2([w for w, _, _ in data["knn_grid"]]), np.array([g for _, g, _ in data["knn_grid"]])
        i = int(np.flatnonzero(gg > 1.10)[0])                         # where the difference rows pass the 10 % guard
        x_guard = xg[i - 1] + (1.10 - gg[i - 1]) / (gg[i] - gg[i - 1]) * (xg[i] - xg[i - 1])
        gmax = max(g for s in data.values() for _, g, _ in s)
        for c, k in enumerate(EL + ("G",)):
            ax = axes[r, c]
            F._style(ax)
            ax.axvline(x_guard, color=F.MUTED, lw=0.8, ls=(0, (1, 2)), zorder=1)
            if k == "G":
                ax.axhline(1.10, color=F.MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
                ax.set_ylim(0.97, 1 + 1.08 * (gmax - 1))
            else:
                ax.axhspan(-10, 10, color=TOL_BAND, zorder=0, label="± 10 % tolerance")
                ax.axhline(0, color=F.GRID, lw=0.8, zorder=1)
                ax.set_ylim(min(lo, -10) - 3, max(hi, 10) + 3)
            for lab, nm, slot, ls in series:
                s = data[nm]
                y = np.array([g if k == "G" else pct(q, k) for _, g, q in s])
                ax.plot(np.log2([w for w, _, _ in s]), y, ls=ls, color=F.CAT[slot], lw=1.6, marker=F.MARK[slot], ms=4.2,
                        mec=F.SURFACE, mew=0.6, label=lab, zorder=3)
                if k != "G":
                    bad = [w for (w, _, _), v in zip(s, y) if abs(v) > 10]
                    summary.setdefault(m, {}).setdefault(nm, {})[F.short(k)] = bad[0] if bad else None
            ax.set_title(f"{m}: {F.short(k) if k != 'G' else 'guard G'}", color=F.INK, fontsize="small", loc="left")
            ax.set_xticks(range(0, 8, 2), [f"×{2 ** i}" for i in range(0, 8, 2)])
            ax.set_xlim(-0.4, 7.4)
            if c == 0:
                ax.set_ylabel("(model − DFT) / DFT (%)", color=F.INK, fontsize="x-small")
            if r == len(models) - 1:
                ax.set_xlabel("weight on defect rows", color=F.INK, fontsize="x-small")
    h, lab = axes[0, 0].get_legend_handles_labels()
    h += [Line2D([], [], color=F.MUTED, lw=0.8, ls=(0, (4, 3))), Line2D([], [], color=F.MUTED, lw=0.8, ls=(0, (1, 2)))]
    lab += ["10 % guard (G = 1.1)", "where the difference rows reach it"]
    _legend_top(fig, h, lab, 3, 0.07 * fig.get_figheight(), bottom=0.12, left=0.07, right=0.99)
    F._save(fig, out, name)
    return {"first_weight_out_of_tolerance": summary}


def coverage_clusters(R, out=OUT, name="fig4_coverage_clusters"):
    """Coverage of the four point defects when the jackknife leaves out one configuration at a time (the paper) or one
    whole MD run at a time, for the benchmark and the kept fit of each model.  Delta-method sigma x lam_F for both
    clusterings (like for like: the paper's headline takes the committee sigma for some properties, and there is no
    committee with run clusters).  Bars: 95 % intervals of model - DFT; the grey band is the tolerance; DFT at 0.
    Configuration clusters thin with open markers, MD-run clusters thick and filled."""
    C = R["clusters"]
    rows = (("benchmark", "configs_delta", 1, False), ("benchmark", "runs_delta", 1, True),
            ("kept", "configs_delta", 2, False), ("kept", "runs_delta", 2, True))
    lab = {"configs_delta": "one configuration left out", "runs_delta": "one MD run left out"}
    models = [m for m in ("o4d20", "o3d12") if f"{m}_kept" in C]
    fig, axes = plt.subplots(len(models), 4, figsize=F._size(11, 2.8 * len(models)), facecolor=F.SURFACE, squeeze=False,
                             gridspec_kw={"hspace": 0.55, "wspace": 0.12})
    cov = {}
    for r, m in enumerate(models):
        lo = min(C[f"{m}_{f}"]["err"][j] - C[f"{m}_{f}"][c]["half95"][j] for f, c, _, _ in rows for j in range(4))
        hi = max(C[f"{m}_{f}"]["err"][j] + C[f"{m}_{f}"][c]["half95"][j] for f, c, _, _ in rows for j in range(4))
        pad = 0.06 * (hi - lo)
        for j, dname in enumerate(DEFECTS):
            ax = axes[r, j]
            F._style(ax)
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", color=F.GRID, lw=0.6)
            tol = C[f"{m}_benchmark"]["tol"][j]
            ax.axvspan(-tol, tol, color=TOL_BAND, zorder=0)
            ax.axvline(0, color=F.MUTED, lw=0.8, zorder=1)
            for i, (fit, c, slot, filled) in enumerate(rows):
                d = C[f"{m}_{fit}"]
                e, h, ok = d["err"][j], d[c]["half95"][j], d[c]["covered"][j]
                y = len(rows) - 1 - i
                ax.errorbar([e], [y], xerr=[h], fmt=F.MARK[slot], ms=5.5 if filled else 5, color=F.CAT[slot], ecolor=F.CAT[slot],
                            elinewidth=2.4 if filled else 1.0, capsize=2.5, mfc=F.CAT[slot] if filled else F.SURFACE,
                            mec=F.CAT[slot], mew=1.0, zorder=3)
                if not ok:
                    ax.text(e, y + 0.28, "misses", ha="center", va="bottom", fontsize=5.5, color=F.INK)
                cov.setdefault((fit, c), {}).setdefault(m, []).append(bool(ok))
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(-0.6, len(rows) - 0.2)
            ax.set_yticks([])
            ax.set_title(f"{m}: {dname}", color=F.INK, fontsize="small", loc="left")
            ax.set_xlabel("model − DFT (eV)", color=F.INK, fontsize="x-small")
    handles = [Line2D([], [], color=F.CAT[s], marker=F.MARK[s], ms=5.5 if fl else 5, lw=2.4 if fl else 1.0,
                      mfc=F.CAT[s] if fl else F.SURFACE, mec=F.CAT[s]) for _, _, s, fl in rows]
    labels = [f"{'benchmark' if fit == 'benchmark' else 'kept fit'}, {lab[c]}: "
              + ", ".join(f"{sum(cov[(fit, c)][m])}/4 ({m})" for m in models) + " covered" for fit, c, _, _ in rows]
    _legend_top(fig, handles, labels, 2, 0.3, bottom=0.09, left=0.02, right=0.99)
    F._save(fig, out, name)
    return {f"{fit} {c}": {m: f"{sum(v)}/4" for m, v in cov[(fit, c)].items()} for fit, c, _, _ in rows}


def _md(k):
    """A property's short name for a Markdown table: the paper's short name without TeX; phase energies as ΔE."""
    s = F.short(k)
    for a, b in (("$_{11}$", "11"), ("$_{12}$", "12"), ("$_{44}$", "44"), ("$_\\mathrm{us}$", "_us"), ("$_\\max$", "_max")):
        s = s.replace(a, b)
    return f"ΔE {s}" if k.startswith("dE_") else s


def _minus(s):
    return s.replace("-", "−")                        # the README's minus sign (numbers only: labels never pass here)


def overall_table(R):
    """Markdown of the README's tables: model - DFT over the tolerance for every property and fit (bold outside the
    tolerance), then the totals, the test-split errors and the never-fitted structures."""
    O = R["overall"]["fits"]
    cols = (("o4d20_benchmark", "o4d20 benchmark"), ("o4d20_knn_EV_res_0", "o4d20 iteration 0"), ("o4d20_knn_EV_res_6", "o4d20 kept"),
            ("o3d12_benchmark", "o3d12 benchmark"), ("o3d12_knn_EV_res_4", "o3d12 kept"))
    head = "| | " + " | ".join(c for _, c in cols) + " |\n|---|" + "---|" * len(cols)
    lines = ["| (model − DFT) / tolerance " + head[2:]]
    for k, p0 in O[cols[0][0]]["properties"].items():
        if p0["tol"] is not None:
            x = [O[n]["properties"][k]["err_over_tol"] for n, _ in cols]
            lines.append(f"| {_md(k)} | " + _minus(" | ".join(f"**{v:+.2f}**" if abs(v) > 1 else f"{v:+.2f}" for v in x)) + " |")
    rows = (("within tolerance", lambda o: f"{o['within_tolerance']} of {o['n_with_tolerance']}"),
            ("in their 95 % interval", lambda o: f"{o['covered95']} of {o['n_with_tolerance']}"),
            ("guard G", lambda o: f"{o['G']:.3f}"),
            ("test energy error (meV/atom)", lambda o: f"{o['test']['E_meV_atom']:.2f}"),
            ("test force error (eV/Å)", lambda o: f"{o['test']['F_eV_A']:.4f}"),
            ("phonon RMS error (THz)", lambda o: f"{o['properties'][PHONON]['err']:.3f}"),
            ("6 di-interstitials, mean abs. error (eV)", lambda o: f"{o['never_fitted']['diinterstitial_mean_abs_err']:.2f}"),
            ("Σ3(112) grain boundary, error", lambda o: f"{100 * o['never_fitted']['gb_rel_err']:+.1f} %"))
    lines += ["", "| totals, test split, never-fitted structures " + head[2:]]
    lines += [f"| {lab} | " + _minus(" | ".join(f(O[n]) for n, _ in cols)) + " |" for lab, f in rows]
    print("\n".join(lines))
    return {n: f"{O[n]['within_tolerance']}/{O[n]['n_with_tolerance']} within tolerance" for n, _ in cols}


def main():
    F.set_context("paper")
    R = load()
    for f in (defect_intervals, stopping, elastic_vs_weight, coverage_clusters, overall_table):
        print(f.__name__, json.dumps(f(R)))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
