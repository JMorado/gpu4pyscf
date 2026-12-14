# Source in a clean shell from expansion/m5/fast for the four-worker benchmark.
# Keep sample size and audit flags separate from the numerical configuration.
export QM_JOINT=wide68 \
       QM_POINT_GGA=1 \
       QM_BLAS=range \
       QM_MODE=carry \
       QM_GC=layered \
       QM_INNER_GRID=0.01 \
       QM_AO_CACHE=single \
       QM_GRID_REUSE=all \
       QM_INNER_DF=packed \
       QM_DIIS_SPACE=12 \
       QM_SCF_REFINE=orbital \
       QM_RESPONSE_BLAS=fixed60 \
       QM_SPATIAL=square \
       QM_REVERSE=fixed60 \
       QM_OCC_BLAS=select \
       QM_SCF_GRID=select60 \
       QM_SECOND_PACK=both \
       QM_OCC_REUSE=1 \
       QM_ANCHOR=quarter \
       QM_RESPONSE_CAP=40 \
       QM_GRAM=fixed48 \
       QM_METRIC=both56 \
       QM_SUBSPACE=tight \
       QM_DF_SCREEN=batch
