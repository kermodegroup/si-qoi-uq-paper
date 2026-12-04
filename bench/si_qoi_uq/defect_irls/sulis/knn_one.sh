#!/usr/bin/env bash
# One set of plans/knn_point_defects.json on the o4d20 benchmark, then the property harness on every iterate.
# Usage (inside a job): knn_one.sh SET CPU_LIST [benchmark]     -> runs/${ROOT:-dirls_knn}/SET/
# Env PLAN (default plans/knn_point_defects.json) and ROOT (default dirls_knn) select another plan and output root;
# RUN (default runs/o4d20_base) and ROWS (default runs/defect_irls_rows) another base model and its rows cache.
# CPU_LIST: comma-separated cores for this set (taskset); the harness runs one model per 14-core chunk of it.
set -eo pipefail
SET=$1; CPUS=$2
S=/home/shared/su007/albapa/facu/acejax/si
OUT=$S/runs/${ROOT:-dirls_knn}/$SET
RUN=${RUN:-$S/runs/o4d20_base}
mkdir -p $OUT/qoi_logs
cd $S/si-qoi-uq-paper
IFS=, read -ra C <<< "$CPUS"
NT=${#C[@]}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
echo "$SET: fit on $NT cores ($CPUS) of $(hostname), $(date -Is)"
taskset -c $CPUS python -m bench.si_qoi_uq.defect_irls $RUN $OUT \
    --plan ${PLAN:-$S/si-qoi-uq-paper/bench/si_qoi_uq/defect_irls/plans/knn_point_defects.json} --only $SET --rows-cache ${ROWS:-$S/runs/defect_irls_rows}
python -m bench.si_qoi_uq.defect_irls.qoi --all $OUT $([ "$3" = benchmark ] || echo --no-benchmark) > $OUT/qoi_all.txt
HT=14; NP=$(( NT / HT )); [ $NP -ge 1 ] || { NP=1; HT=$NT; }
export OMP_NUM_THREADS=$HT OPENBLAS_NUM_THREADS=$HT MKL_NUM_THREADS=$HT
echo "$SET: harness on $(wc -l < $OUT/qoi_all.txt) models, $NP at a time on $HT cores each, $(date -Is)"
declare -a PIDS
while read -r spec; do
    while :; do
        for s in $(seq 0 $((NP - 1))); do
            p=${PIDS[$s]:-}
            if [ -z "$p" ] || ! kill -0 "$p" 2>/dev/null; then slot=$s; break 2; fi
        done
        sleep 5
    done
    chunk=$(IFS=,; echo "${C[*]:$((slot * HT)):$HT}")
    ( taskset -c $chunk python -m bench.si_qoi_uq.defect_irls.qoi $OUT $RUN "$spec" > "$OUT/qoi_logs/${spec/:/_}.txt" 2>&1 \
        || echo "$SET: harness FAILED on $spec" ) &
    PIDS[$slot]=$!
done < $OUT/qoi_all.txt
wait
python -m bench.si_qoi_uq.defect_irls.summary $OUT > $OUT/summary.md
echo "$SET: done, $(ls $OUT/qoi/*.json 2>/dev/null | wc -l) QoI files, $(date -Is)"
