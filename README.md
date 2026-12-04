# Phase-leading simulated bifurcation

Phase-leading simulated bifurcation (PLSB) uses oscillator momentum to predict the positions that enter the Ising coupling field. This repository contains the ballistic and discrete solvers, their SB and tabu-enhanced SB baselines, and two SNP-based QHap-fast workflows for haplotype phasing. The optimization benchmarks and the HG002 chromosome 22 example can be run independently.

[Installation](#installation) · [Optimization benchmarks](#optimization-benchmarks) · [Chromosome 22 phasing](#chromosome-22-phasing) · [Evaluation against the gold standard](#evaluation-against-the-gold-standard) · [QHap source files](#qhap-source-files)

## Installation

The GPU runs use Linux, Python 3.12 and PyTorch 2.11 with CUDA 12.8. Clone the repository and run the examples from its root.

```bash
git clone https://github.com/Zr1311/PLSB.git
cd PLSB
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==2.5.3 scipy==1.18.1 pandas==3.0.5 openpyxl==3.1.5
```

For a CPU installation, use `https://download.pytorch.org/whl/cpu` as the PyTorch index. For haplotype phasing, also install the BAM/VCF and graph-processing dependencies in the same environment.

```bash
python -m pip install pysam==0.24.1 pyfaidx==0.9.2.2 numba==0.68.1 networkx==3.6.1
```

## Optimization benchmarks

For a short CPU comparison of all six solvers, run one Gset Max-Cut instance and one Beasley QUBO instance.

```bash
python compare.py --instances G1 bqp50-1 --backend cpu --runs 1 \
  --n-iter 30 --batch-size 8 --output-dir outputs/quick
```

For the 31 instances in Table 1, use the command below. Each solver runs 100 times per instance, with 128 trajectories and 10,000 nominal iterations per run. A run contributes the best final objective in its batch. Omit `--main-table` to run all 132 instances, or pass `--algorithms bSB PLbSB` to select a pair of solvers.

```bash
python compare.py --main-table --backend gpu --output-dir outputs/table1
```

The output directory contains `SB_raw_results.csv` (one row per run), `SB_comparison.csv` (one row per solver and instance), `SB_summary.csv` (one row per solver), and `SB_comparison.xlsx` (the same three tables in one workbook). The instance-level table reports hits, mean runtime and estimated time to solution. Its default target success probability is 0.99.

| File or collection | Contents |
| --- | --- |
| [compare.py](compare.py) | Loads instances, runs the selected solvers, scores their final objectives and writes the tables. |
| [PLSB.py](solvers/PLSB.py) · [SB.py](solvers/SB.py) · [tesb.py](solvers/tesb.py) | Standalone implementations of PLbSB/PLdSB, bSB/dSB and TEbSB/TEdSB, respectively. Each accepts `--help`. The [package initializer](solvers/__init__.py) identifies the solver modules as a Python package. |
| [Gset](data/benchmarks/gset_benchmark) | 71 weighted Max-Cut graphs. Each `G<number>` file contains one graph. |
| [Beasley](data/benchmarks/beasley) | 60 sparse QUBO instances. In `bqp<size>-<index>.sparse`, `size` is the number of binary variables. The driver uses the minimization convention. |
| [K2000](data/benchmarks/k2000/WK2000_1.rud) | The weighted complete graph on 2,000 vertices, stored as `WK2000_1.rud`. |
| [benchmark_targets.csv](data/benchmark_targets.csv) | Instance names, sizes, objective directions, best-known values and Table 1 membership. |

To run PLbSB alone on G2, use `python solvers/PLSB.py data/benchmarks/gset_benchmark/G2 --variant PLbSB --backend cpu --n-iter 30 --batch-size 8`.

## Chromosome 22 phasing

Both workflows start from aligned reads and unphased heterozygous SNP calls for HG002 on the CHM13v2 assembly. QHap extracts alleles observed together on a read and builds a weighted SNP graph. A cut determines which SNP assignments to flip within each connected component.

| Input | Purpose |
| --- | --- |
| `chr22.bam` and [chr22.bam.bai](data/chr22/chr22.bam.bai) | Read alignments and their coordinate index. The command below assembles the BAM from 18 release parts. |
| [chr22.input.vcf](data/chr22/chr22.input.vcf) | Unphased SNP calls. Extraction reads the alleles at these positions from the BAM. |
| [chr22.phased_snps.vcf.gz](data/chr22/chr22.phased_snps.vcf.gz) | Phased HG002 genotypes distributed with the QHap benchmark. The evaluator uses these as the gold standard after phasing. |
| [inputs.json](data/chr22/inputs.json) · [fetch_chr22.py](data/chr22/fetch_chr22.py) | The manifest records the source revision, download URLs, file sizes and SHA-256 checksums. The script restores and verifies the BAM using this manifest. |

Restore the BAM once. The fetch script verifies each part, the assembled BAM and the three accompanying files. If you already have the 18 parts from the [chr22 release](https://github.com/Zr1311/PLSB/releases/tag/chr22-data-v1), pass `--parts-dir PATH` to assemble them locally.

```bash
python data/chr22/fetch_chr22.py
```

The **iterative** workflow retains QHap-fast’s repeated graph partitioning and fragment-based correction. The **single-pass** workflow solves each component once and then reverses genomic prefixes that increase the cut value. Each of the four implementations has its own original Table 3 entry point.

| Workflow | bSB | PLbSB |
| --- | --- | --- |
| Iterative | [iterative/bSB/run.py](QHap/iterative/bSB/run.py) | [iterative/PLbSB/run.py](QHap/iterative/PLbSB/run.py) |
| Single-pass | [singlepass/bSB/run.py](QHap/singlepass/bSB/run.py) | [singlepass/PLbSB/run.py](QHap/singlepass/PLbSB/run.py) |

For example, run single-pass PLbSB on HG002 chromosome 22 and score the inferred haplotypes against the supplied truth VCF.

```bash
python QHap/singlepass/PLbSB/run.py \
  --bam data/chr22/chr22.bam --vcf data/chr22/chr22.input.vcf \
  --truth data/chr22/chr22.phased_snps.vcf.gz --output outputs/singlepass-plbsb
```

Use a new output directory for each run. The defaults are seed 666, 128 trajectories per solve and eight extraction workers. Each solve uses 500 iterations for components with fewer than 5,000 SNPs and 1,000 iterations for components with 5,000 SNPs or more. The iterative workflow selects CUDA when available. The single-pass entry points also accept `--backend cpu` and `--backend gpu`.

To run all four combinations with the same inputs, use the following Bash loop.

```bash
for workflow in iterative singlepass; do
  for solver in bSB PLbSB; do
    python "QHap/$workflow/$solver/run.py" \
      --bam data/chr22/chr22.bam --vcf data/chr22/chr22.input.vcf \
      --truth data/chr22/chr22.phased_snps.vcf.gz \
      --output "outputs/chr22-all/$workflow/$solver"
  done
done
```

For another sample, supply its indexed BAM and unphased SNP VCF with `--bam` and `--vcf`. To evaluate it, add `--truth` and `--chrom` for the same sample, assembly and chromosome. A saved fragment file can be passed with `--fragments` when extraction has already been completed.

### Evaluation against the gold standard

Each entry point writes the inferred haplotypes to `phasing_output/phased.vcf`. Supplying `--truth` runs the method’s `metrics/evaluate.py` on that VCF and saves the report in `evaluation.json`. To score an existing phased VCF separately, use the same evaluator.

```bash
python QHap/singlepass/PLbSB/metrics/evaluate.py \
  --phased outputs/singlepass-plbsb/phasing_output/phased.vcf \
  --truth data/chr22/chr22.phased_snps.vcf.gz \
  --chrom chr22 --truth-gt-mode gt \
  --output outputs/singlepass-plbsb/rescored.json
```

The evaluator groups inferred SNPs by phase set (`PS`) and matches genomic positions to uniquely occurring, phased, biallelic SNPs in the truth VCF. The `gt` option reads the phased genotype (`GT`) from the truth sample field. The two haplotype labels are interchangeable within a phase set, so the evaluator tests both orientations and retains the smaller error count for each metric.

| Metric | Interpretation |
| --- | --- |
| Hamming error (HE) | Counts sites where the inferred allele order disagrees with the truth. The chromosome-wide rate is the summed count divided by the number of distinct matched positions, `N`. |
| Switch error (SE), QHap convention | Counts runs of consecutive phase disagreements within each phase set. A run of three reversed SNPs counts as one disagreement run. The chromosome-wide rate for this benchmark is the summed count divided by `N − 1`. |

In `evaluation.json`, `hamming_error` and `switch_error_n_minus_one` give the counts, denominators, percentages and per-block results. The standalone command above writes the same report to `rescored.json`. To score a single-pass partition **before** prefix refinement, use `phasing_output/phased_initial.vcf` as the `--phased` input.

### Run outputs

| File | Contents |
| --- | --- |
| `phasing_output/phased.vcf` | Final genotype calls with the inferred phase and phase-set identifiers. |
| `result.json` | Solver settings, timings and, when a truth VCF is supplied, HE and SE. For BAM runs, `end_to_end_wall_seconds` is extraction time plus phasing time. Evaluation has its own timer. |
| `commands.json`, `extraction.log`, `phasing.log`, `evaluation.log` | Commands and console output for each stage that ran. |

### Component graphs

The BAM workflows build eight connected components from the chr22 reads. For direct graph analysis, the repository also provides the matrices in [block_001.npz through block_008.npz](data/chr22/components). Each file stores a symmetric CSR coupling matrix `J = -W` and a `nodes` array mapping matrix rows to genomic positions. The accompanying [components.csv](data/chr22/components.csv) lists each component’s SNP count, undirected edge count and genomic range.

```python
import numpy as np
from scipy.sparse import load_npz

path = "data/chr22/components/block_001.npz"
J = load_npz(path)
with np.load(path) as graph:
    positions = graph["nodes"]
```

## QHap source files

```text
QHap/
├── iterative/
│   ├── PLbSB/
│   └── bSB/
└── singlepass/
    ├── PLbSB/
    └── bSB/
```

Each method directory contains the original `QHap/` source tree from its Table 3 experiment. The archive names `01_original_workflow` and `02_native_singlepass` correspond to `iterative/` and `singlepass/` here. Inside each method directory, `run.py` launches extraction, phasing and optional evaluation. It checks for the local source files and `requirements.txt` at startup.

| File or module in each method directory | Purpose |
| --- | --- |
| [run.py](QHap/iterative/PLbSB/run.py) · [requirements.txt](QHap/iterative/PLbSB/requirements.txt) | End-to-end entry point and the archive’s pinned Python dependencies. |
| [extractHAIRS.py](QHap/iterative/PLbSB/extractHAIRS.py) | Reads the alignments at the input SNPs and writes observed alleles grouped by fragment. |
| [SNP-based/index_quantum_maxcut_phasing_n_return.py](QHap/iterative/PLbSB/SNP-based/index_quantum_maxcut_phasing_n_return.py) | Main phasing program. It builds the SNP graph from the fragments and calls the component solver. |
| [get_init_matrix.py](QHap/iterative/PLbSB/SNP-based/get_init_matrix.py) · [init_haplotype.py](QHap/iterative/PLbSB/SNP-based/init_haplotype.py) | Form the sparse read-by-SNP observation matrix and initialize the allele assignments. |
| [get_matrix.py](QHap/iterative/PLbSB/SNP-based/get_matrix.py) · [get_Snps_Map_n_block.py](QHap/iterative/PLbSB/SNP-based/get_Snps_Map_n_block.py) | Derive SNP edge weights from the fragment evidence and identify connected components. |
| [BSB_get_haplotype_fast.py](QHap/iterative/PLbSB/SNP-based/BSB_get_haplotype_fast.py) | Implements the selected workflow’s component-level partitioning and phase assignment. |
| [coupling_product.py](QHap/iterative/PLbSB/SNP-based/coupling_product.py) · [ordered_spmm.py](QHap/iterative/PLbSB/SNP-based/ordered_spmm.py) | Apply the sparse coupling matrix on CPU or GPU. The GPU kernel uses a fixed row-reduction order. |
| [metrics/evaluate.py](QHap/iterative/PLbSB/metrics/evaluate.py) | Compares the phased VCF against the gold standard and reports chromosome-wide and per-block metrics. The same evaluator is present in all four trees. |

The solver and correction modules below are specific to the workflow. Their paths are relative to the method’s `SNP-based/` directory.

| Workflow | Files | Purpose |
| --- | --- | --- |
| Iterative | [plsb_backend.py](QHap/iterative/PLbSB/SNP-based/plsb_backend.py) · [tabu_SB_gpu.py](QHap/iterative/bSB/SNP-based/tabu_SB_gpu.py) | Initialize, run and score the partition solver. `tabu_SB_gpu.py` contains QHap’s ballistic SB update. |
| Iterative | [phase_leading_SB.py](QHap/iterative/PLbSB/SNP-based/phase_leading_SB.py) · [tau_rule.py](QHap/iterative/PLbSB/SNP-based/tau_rule.py) · [tau_rule.json](QHap/iterative/PLbSB/SNP-based/tau_rule.json) | The iterative PLbSB run uses the phase-leading update and reads its lead-time rule from the JSON file. |
| Iterative | [merge_phasing_files.py](QHap/iterative/PLbSB/SNP-based/merge_phasing_files.py) · [phasing_post_processing.py](QHap/iterative/PLbSB/SNP-based/phasing_post_processing.py) | The merge utility combines a pair of VCF and fragment inputs for QHap’s optional Pore-C mode. The post-processing module uses fragment evidence to correct the phase assignments. |
| Single-pass | [SB.py](QHap/singlepass/bSB/SNP-based/SB.py) · [PLSB.py](QHap/singlepass/PLbSB/SNP-based/PLSB.py) | The bSB and PLbSB trees each include the native solver used for that experiment. |
| Single-pass | [phasing_io.py](QHap/singlepass/PLbSB/SNP-based/phasing_io.py) · [prefix_refinement.py](QHap/singlepass/PLbSB/SNP-based/prefix_refinement.py) | Convert between the SNP graph and VCF representation, and select genomic-prefix flips by their cut gain. |

## Data sources and checksums

Run `sha256sum -c data/SHA256SUMS` from the repository root to verify the bundled datasets against [their checksums](data/SHA256SUMS). Git preserves the data bytes using [.gitattributes](.gitattributes). [.gitignore](.gitignore) excludes local environments, the restored BAM and generated run outputs.

Benchmark instances come from [Gset](https://web.stanford.edu/~yyye/yyye/Gset/), [Beasley’s OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/bqpinfo.html) and [the K2000 collection](https://github.com/hariby/SA-complete-graph). The phasing code and chromosome 22 inputs are adapted from [QHap](https://github.com/Zr1311/QHap). Upstream notices accompany [QHap](QHap/LICENSE) and [K2000](licenses/K2000-MIT.txt).
