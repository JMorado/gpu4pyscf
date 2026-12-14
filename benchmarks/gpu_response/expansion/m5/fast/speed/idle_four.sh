#!/bin/bash
#SBATCH -c 16
#SBATCH --gres=gpu:4
#SBATCH --time=00:12:00
#SBATCH --mem=52G
#SBATCH -o speed/bench-%j.log
set -eo pipefail
cd ../../../benchmark
source env.sh
export OMP_NUM_THREADS="${QM_THREADS:-4}"
cd ../expansion/m5/fast
export PYTHONPATH="$PWD" AUDIT_REUSE=0
out=speed/four-$SLURM_JOB_ID
mkdir "$out"
echo "$OMP_NUM_THREADS" >"$out/threads"
echo "${QM_NUCLEAR:-stock}" >"$out/nuclear"
echo "${QM_WEIGHT:-stock}" >"$out/weight"
echo "${QM_LANES:-stock}" >"$out/lanes"
echo "${QM_NARROW:-stock}" >"$out/narrow"
echo "${QM_ANCHOR_MO:-stock}" >"$out/anchor_mo"
echo "${QM_FINAL_MO:-stock}" >"$out/final_mo"
echo "${QM_WARM_GRID:-stock}" >"$out/warm_grid"
echo "${QM_BOUNDED_CACHE:-stock}" >"$out/bounded_cache"
echo "${QM_FINAL_LANES:-stock}" >"$out/final_lanes"
echo "${QM_SCF_FUSE:-0}" >"$out/scf_fuse"
echo "${QM_GRAM:-stock}" >"$out/gram"
echo "${QM_SCF_VERIFY:-original}" >"$out/scf_verify"
echo "${QM_SECOND_PREDICT:-ranked}" >"$out/second_predict"
echo "${QM_RESPONSE_BLAS:-original}" >"$out/response_blas"
echo "${QM_SPATIAL:-gpu}" >"$out/spatial"
echo "${QM_DIRECT_DF:-off}" >"$out/direct_df"
echo "${QM_EXCHANGE_REUSE:-off}" >"$out/exchange_reuse"
echo "${QM_POOL:-stock}" >"$out/pool"
echo "${QM_SURFACE:-stock}" >"$out/surface"
echo "${QM_ATOMIC:-off}" >"$out/atomic"
echo "${QM_CORE:-off}" >"$out/core"
echo "${QM_START_GRAM:-off}" >"$out/start_gram"
echo "${QM_FINAL_GRID:-60}" >"$out/final_grid"
echo "${QM_START_POINTS:-off}" >"$out/start_points"
echo "${QM_AO_DUAL:-off}" >"$out/ao_dual"
echo "${QM_PAIR_FIELDS:-off}" >"$out/pair_fields"
echo "${QM_TRACE_REUSE:-off}" >"$out/trace_reuse"
echo "${QM_DF_SCREEN:-off}" >"$out/df_screen"
echo "${QM_TERMINAL:-off}" >"$out/terminal"
echo "${QM_OCC_DIIS:-off}" >"$out/occ_diis"
echo "${QM_GRID_ACC:-off}" >"$out/grid_acc"
echo "${QM_TILE:-off}" >"$out/tile"
echo "${QM_PRED_CACHE:-off}" >"$out/pred_cache"
echo "${QM_TRIAL_TOL:-2e-6}" >"$out/trial_tol"
echo "${QM_SUBSPACE:-original}" >"$out/subspace"
echo "${QM_RESPONSE_CAP:-off}" >"$out/response_cap"
echo "${QM_ANCHOR:-original}" >"$out/anchor"
echo "${QM_OCC_REUSE:-original}" >"$out/occ_reuse"
echo "${QM_SCF_GRID:-original}" >"$out/scf_grid"
echo "${QM_SECOND_PACK:-original}" >"$out/second_pack"
echo "${QM_OCC_BLAS:-original}" >"$out/occ_blas"
echo "${QM_START_SCREEN:-original}" >"$out/start_screen"
echo "${QM_DF_SETUP:-original}" >"$out/df_setup"
echo "${QM_GRID_BLOCK:-4096}" >"$out/grid_block"
echo "${QM_INNER_BATCH:-off}" >"$out/inner_batch"
echo "${QM_HALF_GRID:-0}" >"$out/half_grid"
echo "${QM_DIGIT_GRID:-off}" >"$out/digit_grid"
echo "${QM_DIGIT_CACHE:-off}" >"$out/digit_cache"
echo "${QM_START_ALIGN:-1}" >"$out/start_align"
echo "${QM_START_TENSOR:-0}" >"$out/start_tensor"
echo "${QM_EXTRA_STEP:-off}" >"$out/extra_step"
mkdir -p "$out/src/speed"
cp speed/*.py "$out/src/speed/"
cp targeted.py "$out/src/"
touch "$out/src/speed/__init__.py"
export PYTHONPATH="$PWD/$out/src:$PWD"
printf "%s\n" "${QM_MODE:-warp}" >"$out/mode"
printf "%s\n" "${QM_BLAS:-native}" >"$out/blas"
printf "%s\n" "${QM_INNER_GRID:-off}" >"$out/inner_grid"
printf "%s\n" "${QM_AO_CACHE:-double}" >"$out/ao_cache"
printf "%s\n" "${QM_JOINT:-off}" >"$out/joint"
printf "%s\n" "${QM_POINT_GGA:-0}" >"$out/point_gga"
printf "%s\n" "${QM_METRIC:-original}" >"$out/metric"
printf "%s\n" "${QM_DIIS_SPACE:-default}" >"$out/diis_space"
printf "%s\n" "${QM_REVERSE:-off}" >"$out/reverse"
printf "%s\n" "${QM_SCF_REFINE:-off}" >"$out/scf_refine"
printf "%s\n" "${QM_GRID_REUSE:-off}" >"$out/grid_reuse"
printf "%s\n" "${QM_INNER_DF:-off}" >"$out/inner_df"
printf "%s\n" "${QM_GRAPH:-off}" >"$out/graph"
python -u "$out/src/speed/four.py" "$out"
IFS=, read -ra cards <<<"$CUDA_VISIBLE_DEVICES"
test "${#cards[@]}" = 4
for t in {1..90}; do
    busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1200{n++}END{print n+0}')
    if ((busy==0)); then ((++ready)); else ready=0; fi
    if ((ready>=3)); then break; fi
    sleep 2
done
test "$ready" -ge 3
date +%s.%N > "$out/start"
nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_gpu_memory --format=csv -l 3 >"$out/load.csv" &
monitor=$!
pids=()
for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="${cards[$i]}" python -u "$out/src/speed/four.py" "$out" "$i" >"$out/$i.log" 2>&1 &
    pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
date +%s.%N > "$out/end"
kill "$monitor" || true
exit "$rc"
