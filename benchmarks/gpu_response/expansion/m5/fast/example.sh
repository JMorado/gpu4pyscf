#!/bin/bash
#SBATCH -c 4
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --mem=14G
#SBATCH -o water-%j.log
set -eo pipefail
cd ../../../benchmark
source env.sh
cd ../expansion/m5/fast
source speed/digit_settings.sh
AUDIT_REUSE=1 QM_SCF_AUDIT=1 python -u example.py
