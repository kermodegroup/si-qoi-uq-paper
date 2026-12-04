#!/usr/bin/env bash
# The frozen o4d20 plans, unchanged, on the o3d12 base fit (same data, weights and fit flags; basis order 3, degree 12):
# difference-row grid (+ benchmark QoIs), raw-energy grid and the IRLS method (energies + virials), side by side on one
# hmem node. The o3d12 design rows are built once first (runs/defect_irls_rows_o3d12).
# Usage: sbatch o3d12_node.sbatch        -> runs/dirls_o3d12_v2/<SET>/
#SBATCH --job-name=si-o3d12
#SBATCH --account=su007-abp
#SBATCH --partition=hmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=600G
#SBATCH --time=08:00:00
#SBATCH --output=/home/shared/su007/albapa/facu/acejax/si/runs/dirls_o3d12/%x-%j.out
set -eo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
source /home/shared/su007/albapa/facu/acejax/env.sh
S=/home/shared/su007/albapa/facu/acejax/si
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SIQ_FW=$S/silicon-testing-framework SIQ_RUNS=$S/runs/siq PYTHONPATH=$S/si-qoi-uq-paper
export RUN=$S/runs/o3d12_base ROWS=$S/runs/defect_irls_rows_o3d12 ROOT=${ROOT:-dirls_o3d12_v2}
D=$S/si-qoi-uq-paper/bench/si_qoi_uq/defect_irls
IFS=, read -ra ALL <<< "$(python -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0)))))')"
echo "job $SLURM_JOB_ID on $(hostname), ${#ALL[@]} cores, $(date -Is); base $RUN"
sha256sum $D/plans/knn_point_defects.json $D/plans/abs_point_defects.json $D/plans/knn_ev_guard.json
mkdir -p $S/runs/$ROOT/_rows
if [ ! -f $ROWS/meta.json ]; then
    export OMP_NUM_THREADS=${#ALL[@]} OPENBLAS_NUM_THREADS=${#ALL[@]} MKL_NUM_THREADS=${#ALL[@]}
    ( cd $S/si-qoi-uq-paper && python -c "
import pathlib
from bench.si_qoi_uq.defect_irls.data import load
load(pathlib.Path('$RUN'), pathlib.Path('$S/runs/$ROOT/_rows'), rows_cache='$ROWS', ref='knn')
print('rows built')" ) > $S/runs/$ROOT/_rows/build.log 2>&1
fi
echo "rows ready $(date -Is): $(du -sh $ROWS | cut -f1)"
off=0
launch() {                                          # launch PLAN SET NCORES [benchmark]
    local cpus; cpus=$(IFS=,; echo "${ALL[*]:$off:$3}")
    off=$((off + $3))
    mkdir -p $S/runs/$ROOT/$2
    PLAN=$D/plans/$1 bash $D/sulis/knn_one.sh $2 $cpus $4 > $S/runs/$ROOT/$2/job.log 2>&1 &
}
launch knn_point_defects.json knn_grid 28 benchmark
launch abs_point_defects.json abs_grid 28
launch knn_ev_guard.json knn_EV_res 28
wait
grep -h "done\|FAILED\|Error" $S/runs/$ROOT/*/job.log || true
echo "all done $(date -Is)"
