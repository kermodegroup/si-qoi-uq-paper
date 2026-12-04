# Point-defect reweighting with early stopping (`defect_irls`)

This package corrects the point-defect energies of the o3d12 and o4d20 fits.
It uses only the training data of the paper, so it needs no new DFT calculations.
It adds difference rows for the defect cells to each fit.
It then reweights these rows and the defect-cell virials by iteratively reweighted least squares (IRLS).
A leave-one-MD-run-out score and a guard on other training configurations stop the iteration.
The fits and the stopping rule never use the relaxed defect energies.
`RECON.md` records which choices of the method came after earlier results.

## Why the fits need it

The defect training configurations are hot MD snapshots.
The relaxed defect is an extrapolation from these snapshots.
The jackknife intervals of the paper do not include this extrapolation error (`RECON.md`, "Why the interstitial
formation energies are confidently wrong").
The 95 % intervals of the o4d20 benchmark fit include the DFT value for 1 of the 4 defect energies.

## Method

### Difference rows

A difference row is the energy of a defect cell minus a cold bulk reference:

```
D_i = E_i - (N_i / k) sum_{j in K_i} E_j / N_j
```

- E_i and N_i are the energy and the number of atoms of defect cell i.
- K_i holds the k = 20 diamond cells with at least 54 atoms that are nearest to cell i.
- The distance adds the difference in volume per lattice site (scale 0.3 Å³) and the relative difference in mean
  squared force.
- The bulk energy and the isolated-atom energy cancel, so the row keeps the defect formation energy.

The reference energy enters each row with a factor of 1.7 to 4.
The pairing of `analysis/diff_rows.py` matches 97 % of the defect cells to a 2-atom cell.
That pairing has a factor of approximately 108.
`reference.py` gives both references ("knn" and "pair").
It also gives "none", the energy rows of the defect cells themselves, for the comparison of Fig. 3.

### Reweighting

The reweighted rows are in five groups:

- the energy difference rows of the interstitial, vacancy and divacancy cells;
- the virials of the interstitial and vacancy cells.

Each iteration changes the weight w_g of the squared residuals of group g:

```
w_g <- clip(w_g (e_g / tau_g)^gamma, [1, 1e4]),   gamma = 0.25
```

- e_g is the mean absolute training residual of group g.
- tau_g is 0.01 eV per cell for the energy groups.
- tau_g is 0.25 times the mean absolute residual of the benchmark fit for the virial groups.
- The weights do not go below their start value.
- The rows of group g are multiplied by the multiplier m_g = sqrt(w_g).

The values of tau_g are smaller than the errors that the guard allows.
Thus tau_g sets the direction of the iteration, and the stopping rule sets its length.
Forces keep the weights of the benchmark fit.
At the kept o4d20 iteration, the energy multipliers are 4.5 to 5.1 and the virial multipliers are 2.6 to 2.8.

### Stopping rule

- The score S is the root mean square of e_g / tau_g over the groups, with leave-one-run-out residuals in e_g.
- Each of the 31 MD runs of defect cells is the validation set in turn: 8 interstitial, 20 vacancy and 3 divacancy runs.
- The guard G compares the energy and force errors with those of the benchmark fit.
- G uses 200 training configurations that are never reweighted, each one left out in turn.
- G is the larger of the energy ratio and the force ratio.

The rule has two steps:

1. Stop at the first iteration with G > 1.10, or with S above its lowest earlier value.
2. Keep the iteration with the lowest S before the stop.

The run selects the lowest S with G ≤ 1.10 (`engine.py`).
`stopse.py` applies the rule above to the same path and adds standard errors over the MD runs.
Both keep iteration 6 for o4d20 and iteration 4 for o3d12.

Leaving out one run is an exact refit without the rows of that run.
`engine.py` does this refit from QR factors of the other rows (`linalg.py`).
The tests compare it with explicit refits.

## Results

The model − DFT errors are in eV.
The intervals are the 95 % headline intervals of the paper (CR3 × λ_F, `cr3.py`).

### o4d20 defect energies and intervals (Fig. 1)

| | benchmark | difference rows, iteration 0 | IRLS, iteration 6 (kept) |
|---|---|---|---|
| vacancy | −0.111 | −0.035 | −0.010 |
| dumbbell interstitial | −0.372 | −0.232 | +0.061 |
| hexagonal interstitial | −0.412 | −0.275 | −0.069 |
| tetrahedral interstitial | −0.599 | −0.451 | −0.253 |
| defect energies in their 95 % interval | 1 of 4 | 3 of 4 | 4 of 4 |
| properties in their 95 % interval | 15 of 20 | 18 of 20 | 18 of 20 |
| guard G | 1 | 1.006 | 1.085 |

The kept fit misses two of the 20 properties: the simple hexagonal energy and the (100) surface energy.
The benchmark fit also misses these two properties.
For o3d12, iteration 4 is kept (G = 1.093).
Its defect errors are −0.23, −0.67, −0.48 and −0.81 eV.
The errors of the o3d12 benchmark are −0.88, −1.18, −1.45 and −1.74 eV.
The kept o3d12 fit has 19 of 20 properties in their intervals, and the benchmark has 17.

### Early stopping (Fig. 2)

- For o4d20, the guard stops the path at iteration 7 (G = 1.105), so iteration 6 is kept.
- The leave-one-run-out score S is lowest at iteration 7.
- S rises from iteration 8, but the training score continues to decrease.
- The rise of S at iteration 8 is 0.7 standard errors, so the guard is the limit that acts.
- For o3d12, the guard stops the path at iteration 5, so iteration 4 is kept.

### Elastic constants against the weight (Fig. 3)

The figure compares two ways to weight the defect cells, with one multiplier for all of them.
The x-axis gives this multiplier.
The first way adds the difference rows.
The second way gives more weight to the energy rows of the defect cells themselves.

- With direct weights, the o4d20 elastic constants move away from DFT.
- C44 leaves the 10 % tolerance at ×16, C11 at ×32 and B at ×64.
- With difference rows, all four o4d20 constants stay within 5 % of DFT up to ×64.
- At ×8 both ways cost the same (G = 1.09).
- At ×8, C44 is −4.7 % with difference rows and −9.0 % with direct weights.
- At ×8, the difference rows give smaller errors for the vacancy, hexagonal and tetrahedral defects.
- These errors are −0.02, −0.07 and −0.27 eV with difference rows, and −0.08, −0.13 and −0.35 eV with direct weights.
- At ×8, the dumbbell error is +0.08 eV with difference rows and +0.01 eV with direct weights.
- The o3d12 benchmark fit has B at −5.3 % and C11 at −15.0 %.
- For o3d12 up to ×8, B goes to −9.5 % with difference rows and to −16.9 % with direct weights.
- For o3d12 up to ×8, C11 goes to −13.4 % with difference rows and to −24.9 % with direct weights.

## Figures

The figures are in `bench/si_qoi_uq/figures/defect_irls/`, as PNG and PDF.

| file | content |
|---|---|
| `fig1_defect_intervals` | o4d20: errors and 95 % intervals of the 20 properties, for the benchmark, iteration 0 and the kept fit |
| `fig2_stopping` | the score S, the training score and the guard G against the iteration, for both models |
| `fig3_elastic_vs_weight` | B, C11, C12, C44 and G against the weight on the defect rows, for both ways of weighting |

## Make the figures

The numbers are in `bench/si_qoi_uq/results/defect_irls/`.
`figures.py` reads only these files and `results/qoi_uq.csv`.

1. Run `uv run python -m bench.si_qoi_uq.defect_irls.figures`.

To collect the numbers again from the run directories:

1. Make the Sulis directory `runs/` available on the local computer (copy or mount it).
2. Run `uv run python -m bench.si_qoi_uq.defect_irls.collect RUNS`, with RUNS the path to that directory.
3. Run the figures command above.

## Run the fits (Sulis)

The job scripts are in `sulis/`.
Each script gives its use and its output directory in its header.

1. Run each set on its plan with `sulis/knn_node.sbatch`:
   `PLAN=<plan> ROOT=<root> sbatch sulis/knn_node.sbatch SET:NCORES[:benchmark]`.
   - `knn_grid` and `knn_E` (benchmark properties) on `plans/knn_point_defects.json`, root `dirls_knn`.
   - `abs_grid` on `plans/abs_point_defects.json`, root `dirls_abs`.
   - `knn_EV_res` on `plans/knn_ev_guard.json`, root `dirls_ev`.
2. Run the three o3d12 sets with `sbatch sulis/o3d12_node.sbatch`.
3. Run the intervals of each fit with `sulis/cr3_node.sbatch` (output `runs/dirls_cr3/<fit>/`).
4. Run the stopping replay of each model with `sulis/stopse_node.sbatch` (output `runs/dirls_stopse/<model>_knn_EV_res/`).

The five fits of step 3 are `o4d20_benchmark`, `o4d20_knn_EV_res_0`, `o4d20_knn_EV_res_6`, `o3d12_benchmark` and
`o3d12_knn_EV_res_4`.
Each run copies its plan into its output directory and records the sha256 of the plan.
To change a rule, change the plan, not the code.

## Files

- `engine.py`: the IRLS engine (rows, metrics, update, exact leave-out, guard, selection).
- `linalg.py`: chunked QR, complement factors and Woodbury updates.
- `data.py`: builds the problem from an ace-jax run (rows, the MD runs to leave out, guard configurations).
- `reference.py`: the bulk references of the difference rows.
- `sites.py`: the site of an interstitial configuration (for the optional per-site groups).
- `__main__.py`: runs the sets of a plan.
- `qoi.py`, `summary.py`: the property harness on each iteration, and its tables.
- `stopse.py`: replays a path, applies the stopping rule and gives standard errors.
- `cr3.py`: the headline intervals of the paper for a reweighted fit.
- `collect.py`, `figures.py`: the numbers and the figures.
- `plans/`: the plans of the three runs.
- `sulis/`: the job scripts.
- `tests/test_defect_irls.py`: the tests (numpy only).
