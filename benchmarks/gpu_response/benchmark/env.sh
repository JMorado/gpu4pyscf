source "$PWD/.venv/bin/activate"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
libs=$PWD/.venv/lib/python3.12/site-packages
export LD_LIBRARY_PATH=$(printf '%s:' "$libs"/nvidia/*/lib "$libs"/cutensor/lib)${LD_LIBRARY_PATH:-}
