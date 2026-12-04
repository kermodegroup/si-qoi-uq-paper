#!/usr/bin/env bash
# Several sets of plans/knn_point_defects.json side by side on one hmem node, each pinned to its own cores (the compute
# partition was queued to 2026-12-07 on 2026-12-02; hmem/vhmem share QoS part_hmem: 384 cores, 3 nodes per user).
# Usage: sbatch knn_node.sbatch SET:NCORES[:benchmark] [SET:NCORES ...]
# Another plan: PLAN=<plan.json> ROOT=<runs subdir> sbatch --output=<dir>/%x-%j.out ... (both default to the knn run).
#SBATCH --job-name=si-knn
#SBATCH --account=su007-abp
#SBATCH --partition=hmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=126
#SBATCH --mem=600G
#SBATCH --time=12:00:00
#SBATCH --output=/home/shared/su007/albapa/facu/acejax/si/runs/dirls_knn/%x-%j.out
set -eo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
source /home/shared/su007/albapa/facu/acejax/env.sh
S=/home/shared/su007/albapa/facu/acejax/si
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SIQ_FW=$S/silicon-testing-framework SIQ_RUNS=$S/runs/siq PYTHONPATH=$S/si-qoi-uq-paper
D=$S/si-qoi-uq-paper/bench/si_qoi_uq/defect_irls/sulis
IFS=, read -ra ALL <<< "$(python -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0)))))')"
echo "job $SLURM_JOB_ID on $(hostname), ${#ALL[@]} cores, $(date -Is): $*"
off=0
for a in "$@"; do
    IFS=: read -r set n bench <<< "$a"
    cpus=$(IFS=,; echo "${ALL[*]:$off:$n}")
    off=$((off + n))
    mkdir -p $S/runs/${ROOT:-dirls_knn}/$set
    bash $D/knn_one.sh $set $cpus $bench > $S/runs/${ROOT:-dirls_knn}/$set/job.log 2>&1 &
done
wait
grep -h "done\|FAILED\|Error" $S/runs/${ROOT:-dirls_knn}/*/job.log || true
echo "all done $(date -Is)"
