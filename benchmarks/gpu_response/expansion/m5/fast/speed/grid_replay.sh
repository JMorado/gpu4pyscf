#!/bin/bash
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:12:00
#SBATCH --mem=14G
#SBATCH -o speed/bench-%j.log
set -eo pipefail
cd ../../../benchmark
source env.sh
cd ../expansion/m5/fast
out=speed/paired-$SLURM_JOB_ID
mkdir -p "$out/src/speed"
cp speed/*.py "$out/src/speed/"
cp targeted.py "$out/src/"
touch "$out/src/speed/__init__.py"
for t in {1..120}; do
  free=$(python -c "import cupy as cp; print(cp.cuda.runtime.memGetInfo()[0]>>20)")
  if ((free>21000)); then break; fi
  sleep 2
done
test "$free" -gt 21000
AUDIT_REUSE=0 PYTHONPATH="$PWD/$out/src:$PWD" python -u "$out/src/speed/grid_replay.py" "$@"
