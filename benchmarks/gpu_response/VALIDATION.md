# Numerical checks and performance

## What is approximate

The target is the same restricted density-fitted hybrid functional and level-3 quadrature on every measured case. The code accelerates SCF startup, density-fitting contractions and iterative response solves. It uses lower precision inside selected operations. It retains the SCF energy convergence tolerance of $10^{-10}$ hartree and requires both response residuals to be below $10^{-7}$ in atomic units. The **verified** flag records the internal verification path. For an independent check set both `AUDIT_REUSE=1` and `QM_SCF_AUDIT=1` as in the water example.

The provisional Krylov solver can use a BF16 grid with FP32 accumulation. The accelerated adjoint computes $A^\mathsf T Z$ on selected 16,384-row blocks by splitting each FP64 column into five signed base-254 digits with an individual scale. One packed INT8 matrix product gives 25 digit-pair dot products. With at most five terms on an equal-weight diagonal, the largest absolute integer sum is bounded by

$$
5\cdot 16384\cdot 127^2 < 2^{31}.
$$

The kernel reconstructs the result in FP64. Integer summation is exact within this bound, while the finite digit expansion approximates the inputs. Consequently the comparison to native FP64 products and the independent final residual checks both matter. The default accelerated settings leave the optional digit cache disabled. Large molecules use a separate bounded-memory path.

## Measurements on four RTX 3090 GPUs

The control used `speed/aligned_settings.sh`. The trial used `speed/digit_settings.sh`. The elapsed times include the first molecule on each worker. Every completed molecule enters the error and timing summaries.

| Panel | Control wall time | Trial wall time | Largest absolute probe energy change |
| --- | ---: | ---: | ---: |
| 32 | 29.37 s | 28.75 s | 0.000000222 kcal/mol |
| 240 | 194.45 s | 188.94 s | 0.00003851 kcal/mol |
| 512 | 413.89 s | 402.64 s | 0.00004279 kcal/mol |

Probe energy changes compare predictions through fourth order for each separate probe at charges of ±0.417 and ±0.834 e. The numbers describe differences between solvers. They do not measure physical error against an experiment or a finite-field calculation.

The 240-case trial reduced response time for 228 molecules. Paired mean worker savings were 89 ms, with a bootstrap 95% interval of 81–97 ms. Both solvers required additional refinement on eight molecules. The largest two probe differences fell below 0.000000019 kcal/mol in independent reruns with identical SCF energies.

For 18 separately audited cases, a fresh density-fitting rebuild in the original AO order gave maximum fixed-density energy discrepancy below $2.01\times10^{-11}$ hartree, orbital gradient norm below $8.98\times10^{-6}$, and first- and second-order residuals below $9.70\times10^{-8}$ and $7.90\times10^{-8}$. The maximum single-site polarization energy difference against the separately audited control was below 0.00000492 kcal/mol.

## Reproduction details

The 32-case comparison used local Slurm jobs 52973 and 53000. The 240-case comparison used 52962 and 53007. Independent checks were jobs 53001–53005 and the paired outlier reruns were 53009–53010. The synthetic kernel check was 53006. Archive-specific analysis scripts such as onebody_audit.py and aligned_outliers.py require the original run directories. The example and frozen-panel runs do not require those historical outputs.

The independent 512-case panel (52968 vs 53011) ran faster for 490 response calculations and 441 complete worker cases. Mean paired worker savings were 88.4 ms (95% bootstrap interval 79.6–98.1 ms). Maximum first- and second-order residuals were below 9.91e-8 and 7.84e-8, respectively. All 50 cases above 722 basis functions had already been measured separately in job 52916 with the same bounded solver. The resident-grid optimizations are disabled on that path. Its elapsed time was 611.80 s.

The projected elapsed time is (49,950 × 402.643 / 512 + 611.802) / 3,600 = **11.08 hours on four GPUs**. This extrapolation has not been tested on the full 50,000 minima. Transfer to other hardware or numerical-library versions requires new measurements.

The standalone water example in job 53012 produced −0.588175 kcal/mol at the first site with +0.417 e. Independent residuals were below 2.42e-8 and 9.11e-9. The single-ID worker in job 53013 also passed for 1929.
