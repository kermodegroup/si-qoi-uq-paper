"""Bulk reference of the defect - bulk difference rows (numpy/scipy only).

A difference row is D_i = E_i - sum_k c_ik E_k (energies per cell, one defect cell i, bulk 'dia' cells k), with
sum_k c_ik N_k = N_i, so the per-atom bulk energy is scaled to the defect cell's atom count and the one-body terms
cancel exactly.

  pair  analysis/diff_rows.py's pairing: the one 'dia' cell nearest in volume per atom and F_rms^2,
        d = |dv| / 0.3 A^3 + |dF^2| / 0.1 (eV/A)^2, c = N_i / N_k.
        In GAP-18, 97 % of defect snapshots pair with a 2-atom cell (c ~ 108): the defect snapshots are hotter
        (F_rms 0.6-1.3 eV/A) than any 16/54/128-atom bulk cell (<= 0.55), and only the 2-atom cells (a sheared primitive
        cell with one displaced atom, so one coherent distortion rather than thermal disorder) reach that force level.
        At the o4d20 benchmark the scaled partner carries +0.43 eV of the interstitial rows' error against +0.06 eV from
        the defect cell itself, and these rows do not track the relaxed defect energies (2026-12-02).
  knn   the mean per-atom energy of the k nearest 'dia' cells with at least pool_min atoms, c = N_i / (k N_k).
        Distance d = |v_host - v_k| / v_scale + |F^2_k - F^2_i| / F^2_i, where v_host = V_cell / N_sites is the host
        lattice's volume per site (N_sites = N_i + 1 for a vacancy, + 2 for a divacancy, - 1 for an interstitial).
        Averaging over k cells cuts the reference's noise by ~sqrt(k), and the scale factor is 1.7-4 instead of ~108.
  none  no reference (ablation): c = 0, so a 'difference row' is the defect cell's own energy row. A group multiplier m
        then duplicates that row, and the defect energy gets a total weight sqrt(1 + m^2) x its base weight.
"""
import numpy as np
import scipy.sparse as sp

SITE_OFFSET = {"interstitial": -1, "vacancy": 1, "divacancy": 2}     # lattice sites - atoms of a defect cell


def ref_matrix(q, pool, ref="knn", k=20, pool_min=54, v_scale=0.3, host=True):
    """Sparse (len(q types), len(pool types)) matrix C of the coefficients c_ik.
    q, pool: (types, atoms, cell volume, F^2 = mean squared force component) arrays of the defect cells and of the
    candidate configs (the training set)."""
    qt, qn, qv, qx = (np.asarray(a) for a in q)
    pt, pn, pv, px = (np.asarray(a) for a in pool)
    rows, cols, vals = [], [], []
    if ref == "pair":
        bulk = np.flatnonzero(pt == "dia")
        for i in range(len(qt)):
            d = np.abs(pv[bulk] / pn[bulk] - qv[i] / qn[i]) / 0.3 + np.abs(px[bulk] - qx[i]) / 0.1
            j = int(bulk[np.argmin(d)])
            rows.append(i)
            cols.append(j)
            vals.append(qn[i] / pn[j])
    elif ref == "knn":
        bulk = np.flatnonzero((pt == "dia") & (pn >= pool_min))
        if len(bulk) < k:
            raise ValueError(f"only {len(bulk)} bulk cells with >= {pool_min} atoms, k = {k}")
        vb = pv[bulk] / pn[bulk]
        for i in range(len(qt)):
            vq = qv[i] / (qn[i] + (SITE_OFFSET.get(qt[i], 0) if host else 0))
            d = np.abs(vb - vq) / v_scale + np.abs(px[bulk] - qx[i]) / max(float(qx[i]), 1e-3)
            nn = bulk[np.argsort(d, kind="stable")[:k]]
            rows += [i] * len(nn)
            cols += nn.tolist()
            vals += (qn[i] / pn[nn] / len(nn)).tolist()
    elif ref != "none":
        raise ValueError(ref)
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(qt), len(pt)))
