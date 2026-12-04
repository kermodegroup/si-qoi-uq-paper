#!/usr/bin/env bash
# The paper's intervals for one defect_irls fit (defect_irls/cr3.py), on one compute node:
#   1. factor   CR3 factor of the fit's own weighted system, lam from the test split, delta sigmas, 200 committee members
#               (32 cores: scipy on Sulis slows down at 64)
#   2. harness  the 200 members, 32 processes x 4 cores (as committee.sh)
#   3. assemble the paper's headline intervals and coverage
# Usage (env): RUN=<base run> SET_DIR=<defect_irls set dir> SPEC=<SET:IT|benchmark> ROWS=<rows cache>
#              [CLUSTERS=configs|runs: the jackknife clusters] [COMMITTEE=0: step 1 only (lam_F and the delta sigmas)]
#              MEAN_SAMPLES=<SET_DIR/samples_<tag>.npz of the fit's harness run> OUT=<output dir> sbatch cr3_node.sbatch
#SBATCH --job-name=si-cr3
#SBATCH --account=su007-abp
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=480G
#SBATCH --time=04:00:00
set -eo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
source /home/shared/su007/albapa/facu/acejax/env.sh
S=/home/shared/su007/albapa/facu/acejax/si
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SIQ_FW=$S/silicon-testing-framework SIQ_RUNS=$S/runs/siq PYTHONPATH=$S/si-qoi-uq-paper
TEST=$S/data/si_accuracy_cost/test.xyz
mkdir -p $OUT/committee_logs
IFS=, read -ra ALL <<< "$(python -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0)))))')"
echo "job $SLURM_JOB_ID on $(hostname), ${#ALL[@]} cores, $(date -Is): $RUN $SET_DIR $SPEC"
cd $S/si-qoi-uq-paper && git log -1 --format=%h 2>/dev/null || true
sha256sum bench/si_qoi_uq/defect_irls/cr3.py

F32=$(IFS=,; echo "${ALL[*]:0:32}")
OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32 taskset -c $F32 \
  python -m bench.si_qoi_uq.defect_irls.cr3 factor $RUN $SET_DIR $SPEC $OUT --rows-cache $ROWS --test $TEST \
  --mean-samples $MEAN_SAMPLES --clusters ${CLUSTERS:-configs} > $OUT/factor_${SLURM_JOB_ID}.log 2>&1
J=$(tail -n 1 $OUT/factor_${SLURM_JOB_ID}.log)
SAMPLES=$(python -c "import json; print(json.load(open('$J'))['samples'])")
TAG=$(python -c "import json; print(json.load(open('$J'))['tag'])")
echo "factor done $(date -Is): $J"
if [ "${COMMITTEE:-1}" = 0 ]; then echo "factor only (COMMITTEE=0): done $(date -Is)"; exit 0; fi

NP=32; HT=$(( ${#ALL[@]} / NP ))
export OMP_NUM_THREADS=$HT XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=$HT"
for i in $(seq 0 $((NP - 1))); do
  ks=$(seq -s, $i $NP 199)
  chunk=$(IFS=,; echo "${ALL[*]:$((i * HT)):$HT}")
  taskset -c $chunk python -m bench.si_qoi_uq.harness run $SAMPLES --ks $ks --times $OUT/committee_logs/${TAG}_$i.times.json \
    > $OUT/committee_logs/${TAG}_$i.log 2>&1 &
done
wait
echo "committee done $(date -Is): $(grep -h 'done (' $OUT/committee_logs/${TAG}_*.log | wc -l) members, $(grep -h FAIL $OUT/committee_logs/${TAG}_*.log | wc -l) failed tests"

python -m bench.si_qoi_uq.defect_irls.cr3 assemble $J > $OUT/assemble_${SLURM_JOB_ID}.log 2>&1
tail -n 1 $OUT/assemble_${SLURM_JOB_ID}.log
echo "all done $(date -Is)"
