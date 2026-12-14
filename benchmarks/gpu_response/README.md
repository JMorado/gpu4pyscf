# GPU response to external point charges

This benchmark computes how a closed-shell molecule's electrons respond to four external charge sites at a fixed molecular geometry. A single ground-state calculation supplies the orbitals for the linear and nonlinear response equations. Its outputs include the induced electrostatic potential, dipoles, second moments, and polarization energy coefficients through fourth order for individual sites.

For the equations, array shapes, signs and units, see [Response theory and output conventions](THEORY.md). The calculation describes static electronic induction. Permanent electrostatics, solvent sampling, repulsion, dispersion, nuclear relaxation and hydration free energies are outside its scope.

## First calculation

The code was tested on Linux with Python 3.12, NVIDIA RTX 3090 GPUs, GCC with OpenMP, PySCF 2.15.1, GPU4PySCF 1.9.3 and CuPy 14.2.0. The benchmark is an application of the released GPU4PySCF package. Its Python modules live here alongside the upstream source. The worker loads a separate cuBLAS 13 library by path for selected products while the regular environment uses CUDA 12.

In a fresh checkout, start from the repository root and run the following commands. The local working checkout already links to the tested environment and cuBLAS directory, so skip installation there.

```bash
cd benchmarks/gpu_response/benchmark
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps --target cublas13 nvidia-cublas==13.6.3.23
```

Start a fresh shell at the repository root for each run. The environment script uses the current directory to locate the libraries. Keep the working directory at `expansion/m5/fast` when running the engine or submitting jobs.

```bash
cd benchmarks/gpu_response/benchmark
source env.sh
cd ../expansion/m5/fast
python quartic/build.py
python test_algebra.py
sbatch example.sh
```

On a machine with a GPU already allocated, use `bash example.sh` in place of `sbatch example.sh`. The script runs [example.py](expansion/m5/fast/example.py) with independent checks. It builds water from Cartesian coordinates, places four charge sites in bohr, and prints the predicted polarization energy for a charge of +0.417 e at the first site. It writes `water_response.npz` in the working directory and replaces it on subsequent runs. Slurm writes the console output to `water-JOBID.log`. Expect about −0.588175 kcal/mol for this geometry. No molecular dataset is needed for this example.

## Label molecules from a packed input

For a fresh checkout provide `benchmarks/gpu_response/expansion/all.npz`. The local working checkout links to the original input. The dataset, environment and generated results are excluded from Git.

| Input key | Shape | Meaning |
| --- | --- | --- |
| `embedb_id`, `conf`, `charge` | (N,) each | Unique integer molecule ID, conformer ID and total molecular charge |
| `offset` | (N+1,) | Start and end indices in the concatenated atom arrays |
| `Z` | (A,) | Atomic numbers for all A atoms |
| `coordinates_bohr` | (A, 3) | Nuclear positions in bohr |
| `probe_xyz_bohr` | (N, 4, 3) | Four external charge positions per molecule in bohr |

From `expansion/m5/fast` use a clean shell without prior `QM_*` overrides. Pass IDs, not zero-based row numbers. Multiple IDs share a single worker.

```bash
source speed/digit_settings.sh
sbatch speed/label.sh --mode carry 1929
AUDIT_REUSE=1 QM_SCF_AUDIT=1 sbatch speed/label.sh --mode carry 40809 33787
```

The first command selects the accelerated solver configuration. The label script also needs `--mode carry`. Molecules above 722 basis functions automatically use the bounded-memory implementation. Each output is written to a temporary file and renamed under `speed/labels/carry/` with a subdirectory encoding the settings. Existing labels are skipped by ID. For an independent audit use an unused ID or a fresh working directory. Audit flags alone do not change the output path. Avoid mixing datasets or different geometries under the same ID.

```python
from pathlib import Path
import numpy as np

path, = Path("speed/labels/carry").glob("**/digits-5/**/1929.npz")
with np.load(path) as a:
    assert a["verified"] and max(a["residual"], a["second_residual"]) < 1e-7
    q, i = 0.417, 0
    E = q**2*a["energy"][i] + q**3*a["cubic"][i,i,i] + q**4*a["quartic_diag"][i]
    print("Polarization energy (kcal/mol)", 627.509474*E)
```

## Reproduce the throughput tests

Run from the same directory with the original packed input. Four GPUs must be available on one Slurm node. The driver checks that the cards are idle before it starts timing. The 50 largest molecules require more memory and time.

```bash
source speed/digit_settings.sh
sbatch speed/digit_check.sh
QM_SAMPLE=32 sbatch speed/idle_four.sh
QM_SAMPLE=512 sbatch speed/idle_four.sh
QM_SAMPLE=50 sbatch --mem=56G --time=00:35:00 speed/idle_four.sh
```

Use a new shell and source `speed/aligned_settings.sh` instead to obtain the previous solver as a control. After the jobs finish, replace the placeholders below with numeric job IDs. Compare matching 512-molecule panels. The large job must cover the 50 largest cases.

```bash
python speed/align_report.py CONTROL512 TRIAL512
python speed/independent.py TRIAL512 LARGE50 CONTROL512
```

The four-worker results live in `speed/four-JOBID/`. The frozen panel files contain only the row index, molecule ID and basis size. The 512 cases exclude the 240 tuning cases and 18 audit IDs. The estimate for 50,000 minima scales the measured 512-case wall time by 49,950/512 and adds the separate wall time of all 50 largest molecules. Scheduling, retries and sustained production I/O can change the total. See [validation notes](VALIDATION.md).

## Source and dependencies

The [solver entry point](expansion/m5/fast/speed/minimum.py) calls the [response driver](expansion/m5/fast/speed/fullgrid.py). The [integer expansion](expansion/m5/fast/speed/digit_product.py) is restricted to eligible adjoint products. Unselected experimental options are not part of the validated configuration. The [Libxc 7.0.0 derivative source](expansion/m5/fast/quartic/hyb_gga_xc_wb97.c) retains its [MPL 2.0 license](expansion/m5/fast/quartic/MPL-2.0). The build script extracts the unpolarized functional kernel and generates a local shared library.
