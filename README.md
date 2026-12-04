# Phase-leading simulated bifurcation

PLSB uses oscillator momentum to predict the positions used to compute the Ising coupling field. This repository provides PLbSB and PLdSB, the bSB/dSB and TEbSB/TEdSB baselines, and two SNP-based QHap-fast workflows for haplotype phasing.

## Installation

Run the commands from the repository root. The tested GPU environment uses Linux, Python 3.12 and PyTorch 2.11.0 with CUDA 12.8.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.5.3 scipy==1.18.1 pandas==3.0.5 openpyxl==3.1.5
```

For CPU-only runs, change `cu128` to `cpu` in the PyTorch command. For chromosome phasing, install the additional dependencies in the same environment.

```bash
python -m pip install numba==0.68.1 networkx==3.6.1 pysam==0.24.1 pyfaidx==0.9.0.4
```

## Run Max-Cut and QUBO benchmarks

Test instances are in `data/benchmarks/`. Run a single solver directly or use `compare.py` at the repository root to compare all six.

```bash
python solvers/PLSB.py data/benchmarks/gset_benchmark/G2 --variant PLbSB --backend cpu --n-iter 30 --batch-size 8
python compare.py --instances G1 bqp50-1 --backend cpu --runs 1 --n-iter 30 --batch-size 8 --output-dir outputs/quick
python compare.py --main-table --backend gpu --output-dir outputs/table1
```

The `--main-table` command selects the 31 instances in Table 1. Omit it to run all 132. Use `--algorithms` to select solvers, for example `--algorithms bSB PLbSB`. The default budget is 100 runs with 128 trajectories and 10,000 nominal iterations per run. The driver writes CSV and Excel files in `--output-dir`. The included [instance catalog](data/benchmark_targets.csv) gives the objective direction and target for each instance. Beasley inputs use the minimization convention.

## Run HG002 chromosome 22 phasing

Restore the indexed BAM, then run the entry point for the workflow and solver you want. Use a new output directory for each run.

```bash
python qhap/fetch_chr22.py
python qhap/iterative/bSB/run.py --output outputs/iterative-bsb
python qhap/iterative/PLbSB/run.py --output outputs/iterative-plbsb
python qhap/singlepass/bSB/run.py --output outputs/singlepass-bsb
python qhap/singlepass/PLbSB/run.py --output outputs/singlepass-plbsb
```

Each solver directory contains its entry point (`run.py`) and solver implementation (`solver.py`). The iterative workflow keeps QHap-fast’s outer rounds and fragment-based correction. The single-pass workflow solves each component once and refines the partition using genomic-prefix flips. Defaults are `--seed 666 --batch-size 128 --threads 8`. To run all four combinations twice, use `python qhap/run.py --repeats 2 --output outputs/chr22-all`.

Each run writes `phasing_output/phased.vcf`, timings in `result.json`, and `evaluation.json` when a truth VCF is supplied. The bundled dataset includes its truth VCF. For your own inputs, pass `--bam`, `--vcf` and optionally `--truth` and `--chrom`. See `python qhap/run.py --help` for all options.

The [eight component graphs](data/chr22/components) can also be loaded directly. Each `.npz` contains a symmetric CSR matrix `J = -W` and the genomic position for each row.

```python
import numpy as np
from scipy.sparse import load_npz

path = "data/chr22/components/block_001.npz"
J = load_npz(path)
with np.load(path) as graph:
    positions = graph["nodes"]
```

Benchmark inputs come from [Gset](https://web.stanford.edu/~yyye/yyye/Gset/), [Beasley’s OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/bqpinfo.html) and [K2000](https://github.com/hariby/SA-complete-graph). The phasing code and chr22 inputs are adapted from [QHap](https://github.com/Zr1311/QHap). If you download the BAM parts from the [chr22 data release](https://github.com/Zr1311/PLSB/releases/tag/chr22-data-v1), assemble them with `python qhap/fetch_chr22.py --parts-dir PATH`.
