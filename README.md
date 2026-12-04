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
python -m pip install pysam==0.24.1 pyfaidx==0.9.0.4 numba==0.68.1 networkx==3.6.1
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
| [PLSB.py](solvers/PLSB.py) · [SB.py](solvers/SB.py) · [tesb.py](solvers/tesb.py) | Standalone implementations of PLbSB/PLdSB, bSB/dSB and TEbSB/TEdSB, respectively. Each accepts `--help`. |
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
| [inputs.json](data/chr22/inputs.json) | Source revision, download URLs, file sizes and SHA-256 checksums for restoring the inputs. |

Restore the BAM once. The fetch script verifies each part, the assembled BAM and the three accompanying files. If you already have the 18 parts from the [chr22 release](https://github.com/Zr1311/PLSB/releases/tag/chr22-data-v1), pass `--parts-dir PATH` to assemble them locally.

```bash
python QHap/fetch_chr22.py
```

Choose one of the four commands below. The **iterative** workflow retains QHap-fast’s repeated graph partitioning and fragment-based correction. The **single-pass** workflow solves each component once and then flips genomic prefixes that increase the cut value. Within each workflow, the two commands select the bSB or PLbSB solver.

```bash
python QHap/iterative/bSB/run.py --output outputs/iterative-bsb
python QHap/iterative/PLbSB/run.py --output outputs/iterative-plbsb
python QHap/singlepass/bSB/run.py --output outputs/singlepass-bsb
python QHap/singlepass/PLbSB/run.py --output outputs/singlepass-plbsb
```

Use a new output directory for each run. Defaults are seed 666, 128 trajectories per solve and eight extraction workers. Each solve uses 500 iterations for a component with fewer than 5,000 SNPs and 1,000 iterations for one with 5,000 or more. To run all four combinations twice at the same seed, use `python QHap/run.py --repeats 2 --output outputs/chr22-all`.

**Using your own inputs.** Pass `--bam` and `--vcf` to any of the four entry points. To score the inferred haplotypes, also supply `--truth` and `--chrom` for the same sample, assembly and chromosome.

```bash
python QHap/singlepass/PLbSB/run.py --bam sample.bam --vcf sample.snps.vcf.gz \
  --truth sample.truth.vcf.gz --chrom chr22 --output outputs/sample
```

### Evaluation against the gold standard

With the bundled inputs, each entry point writes the inferred haplotypes to `phasing_output/phased.vcf` and automatically compares them with `data/chr22/chr22.phased_snps.vcf.gz`. To score an existing phased VCF separately, run the evaluator directly.

```bash
python QHap/evaluate.py \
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

| Path under `QHap/` | Role |
| --- | --- |
| [fetch_chr22.py](QHap/fetch_chr22.py) · [run.py](QHap/run.py) | Restore the benchmark alignment and launch one or more phasing runs, respectively. |
| [extractHAIRS.py](QHap/extractHAIRS.py) | Extracts read fragments carrying allele observations at input SNPs. |
| [phase.py](QHap/phase.py) · [observations.py](QHap/observations.py) · [graph.py](QHap/graph.py) | `phase.py` orchestrates phasing. `observations.py` builds the read-by-SNP observations and initial allele assignments. `graph.py` calculates edge weights and finds connected components. |
| [phasing_io.py](QHap/phasing_io.py) · [evaluate.py](QHap/evaluate.py) | Convert graph edges to a solver matrix and write phased VCFs (`phasing_io.py`). Score those VCFs against the gold standard (`evaluate.py`). |
| [coupling_product.py](QHap/coupling_product.py) · [ordered_spmm.py](QHap/ordered_spmm.py) | Compute sparse coupling products on CPU or GPU. The GPU kernel in `ordered_spmm.py` sums each row in a fixed order. |
| [iterative/workflow.py](QHap/iterative/workflow.py) · [partition.py](QHap/iterative/partition.py) · [phasing_post_processing.py](QHap/iterative/phasing_post_processing.py) | Run the outer partitioning rounds, solve and score one partition, and correct the resulting phase calls using read fragments, respectively. |
| [singlepass/workflow.py](QHap/singlepass/workflow.py) · [prefix_refinement.py](QHap/singlepass/prefix_refinement.py) | Solve each component once and refine the partition by genomic-prefix flips selected by cut gain. |
| [iterative/bSB](QHap/iterative/bSB) · [iterative/PLbSB](QHap/iterative/PLbSB) · [singlepass/bSB](QHap/singlepass/bSB) · [singlepass/PLbSB](QHap/singlepass/PLbSB) | Each directory has a `run.py` entry point and a `solver.py`. The iterative pair implements QHap’s ballistic update and its phase-leading variant. The single-pass pair connects the native solvers in `solvers/` to the SNP graph. |

The `__init__.py` files mark the [solvers](solvers/__init__.py) and [QHap](QHap/__init__.py) packages and expose `process_blocks` for the [iterative](QHap/iterative/__init__.py) and [single-pass](QHap/singlepass/__init__.py) workflows.

## Data sources and checksums

Run `sha256sum -c data/SHA256SUMS` from the repository root to verify the bundled files against [their checksums](data/SHA256SUMS). Git preserves the data bytes using [.gitattributes](.gitattributes). [.gitignore](.gitignore) excludes local environments, the restored BAM and generated run outputs.

Benchmark instances come from [Gset](https://web.stanford.edu/~yyye/yyye/Gset/), [Beasley’s OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/bqpinfo.html) and [the K2000 collection](https://github.com/hariby/SA-complete-graph). The phasing code and chromosome 22 inputs are adapted from [QHap](https://github.com/Zr1311/QHap). Upstream notices accompany [QHap](QHap/LICENSE) and [K2000](licenses/K2000-MIT.txt).
