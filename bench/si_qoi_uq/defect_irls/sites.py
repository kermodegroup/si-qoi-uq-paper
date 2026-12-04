"""Interstitial site of a 216+1-atom cubic diamond cell (geometry only): the most displaced atom (from the nearest
diamond lattice site, after removing rigid drift) is called tetrahedral or hexagonal if it lies within 0.7 A of
such a site, otherwise split/dumbbell. Instantaneous labels: in hot MD the atom hops, and hexagonal vs dumbbell is
sometimes ambiguous. Checked 2026-12-02 on GAP-18: train 46 tet / 31 hex / 26 dumbbell, the three coldest frames
(F_rms 0.11 eV/A) tetrahedral within 0.01 A of the T site."""
import numpy as np

_FCC = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])


def _sub(off, n):
    g = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)])
    return ((_FCC + np.array(off))[None] + g[:, None]).reshape(-1, 3) / n % 1


def _sites(n):
    L = np.concatenate([_sub([0, 0, 0], n), _sub([.25, .25, .25], n)])
    T = np.concatenate([_sub([.5, .5, .5], n), _sub([.75, .75, .75], n)])
    H = []
    for t in T:                                          # hexagonal sites: midpoints of nearest T-T pairs
        d = (T - t + .5) % 1 - .5
        for j in np.argsort(np.linalg.norm(d, axis=1))[1:5]:
            H.append((t + d[j] / 2) % 1)
    H = np.array(H)
    H = H[np.unique(np.round(H * 32 * n).astype(int) % (32 * n), axis=0, return_index=True)[1]]
    return L, T, H


def _dmin(f, S, cell):
    d = (f[:, None] - S[None] + .5) % 1 - .5
    r = np.linalg.norm(d @ cell, axis=2)
    return r.min(1), r.argmin(1), d


def site_of(positions, cell):
    cell = np.asarray(cell, float)
    n = int(round((len(positions) / 8) ** (1 / 3)))     # n x n x n conventional cells (fractional coordinates)
    if abs(8 * n ** 3 - len(positions)) > 2:
        return "unknown"
    L, T, H = _sites(n)
    f = np.linalg.solve(cell.T, np.asarray(positions, float).T).T % 1
    for _ in range(3):
        dL, iL, d = _dmin(f, L, cell)
        f = (f - np.median(d[np.arange(len(f)), iL], axis=0)) % 1
    dL, _, _ = _dmin(f, L, cell)
    k = int(np.argmax(dL))
    dT = _dmin(f[k:k + 1], T, cell)[0][0]
    dH = _dmin(f[k:k + 1], H, cell)[0][0]
    if dT < 0.7 and dT < dH:
        return "tet"
    if dH < 0.7:
        return "hex"
    return "dumb"
