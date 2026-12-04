#!/usr/bin/env bash
# Standard errors of the IRLS stopping score (defect_irls/stopse.py): replay one finished set, extend its path by EXTEND
# iterates and jackknife the held-out score over the MD runs. No property harness. One set per job.
# Usage (env): RUN=<base run> SET_DIR=<finished set dir> SET=<set name> ROWS=<rows cache> OUT=<output dir> [EXTEND=4]
#              sbatch --output=$OUT/stopse-%j.out stopse_node.sbatch
#SBATCH --job-name=si-stopse
#SBATCH --account=su007-abp
#SBATCH --partition=hmem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=250G
#SBATCH --time=04:00:00
set -eo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
source /home/shared/su007/albapa/facu/acejax/env.sh
S=/home/shared/su007/albapa/facu/acejax/si
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 SIQ_FW=$S/silicon-testing-framework SIQ_RUNS=$S/runs/siq PYTHONPATH=$S/si-qoi-uq-paper
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32
mkdir -p "$OUT"
for f in "$SET_DIR"/Rfixed_*.npy; do [ -e "$f" ] && ln -sf "$f" "$OUT"/; done
echo "job $SLURM_JOB_ID on $(hostname), $(date -Is): $SET from $SET_DIR, extend ${EXTEND:-4}"
cd $S/si-qoi-uq-paper
python -m bench.si_qoi_uq.defect_irls.stopse "$RUN" "$SET_DIR" "$OUT" --set "$SET" --extend "${EXTEND:-4}" --rows-cache "$ROWS"
echo "done $(date -Is)"
