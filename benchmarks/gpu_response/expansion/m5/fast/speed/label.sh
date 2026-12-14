#!/bin/bash
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:12:00
#SBATCH --mem=14G
#SBATCH -o speed/bench-%j.log
set -eo pipefail
cd ../../../benchmark
source env.sh
export OMP_NUM_THREADS="${QM_THREADS:-4}"
cd ../expansion/m5/fast
PYTHONPATH="$PWD" python -u speed/label.py "$@"
