#!/usr/bin/env bash
# Structures that no fit and no stopping rule uses, from the testing framework (CASTEP results in its test-results/), for
# the mean model of each samples file: six di-interstitials (64-site cell), the (112) Sigma3 tilt grain boundary and the
# vacancy migration path (63-atom cell, NEB). One model per process, in parallel. The harness writes the properties to
# its run root (runs/siq/harness/test-runner/), where collect.py reads them.
# Usage: mkdir -p runs/dirls_extra; sbatch extra_tests.sbatch SAMPLES_NPZ [SAMPLES_NPZ ...]
#        (the MEAN_SAMPLES file of each fit, as for cr3_node.sbatch)
#SBATCH --job-name=si-extra
#SBATCH --account=su007-abp
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=400G
#SBATCH --time=06:00:00
#SBATCH --output=/home/shared/su007/albapa/facu/acejax/si/runs/dirls_extra/%x-%j.out
set -eo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
source /home/shared/su007/albapa/facu/acejax/env.sh
S=/home/shared/su007/albapa/facu/acejax/si
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SIQ_FW=$S/silicon-testing-framework SIQ_RUNS=$S/runs/siq PYTHONPATH=$S/si-qoi-uq-paper
TESTS="vacancy-path-ref diinterstitial-64-energy grain_boundary_112_Sigma3_tilt"
IFS=, read -ra ALL <<< "$(python -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0)))))')"
HT=$(( ${#ALL[@]} / $# )); [ $HT -gt 24 ] && HT=24
export OMP_NUM_THREADS=$HT XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=$HT"
mkdir -p $S/runs/dirls_extra
cd $S/si-qoi-uq-paper
i=0
for f in "$@"; do
  chunk=$(IFS=,; echo "${ALL[*]:$((i * HT)):$HT}")
  name=$(basename $f .npz)
  ( taskset -c $chunk python -m bench.si_qoi_uq.harness run $f --mean --tests $TESTS \
      > $S/runs/dirls_extra/${name}_$(echo $f | md5sum | cut -c1-6).log 2>&1 || echo "FAILED $f" ) &
  i=$((i + 1))
done
wait
echo "all done $(date -Is)"
