# Phase-leading simulated bifurcation for combinatorial optimization

Phase-leading simulated bifurcation (PLSB) uses oscillator momentum to predict the positions at which the Ising coupling field is evaluated. PLbSB uses the bounded predicted positions. PLdSB uses their signs. The repository contains the six solvers compared in the paper, the Max-Cut and QUBO benchmarks, and the two SNP-based QHap-fast workflows used on HG002 chromosome 22.

## Installation

Run the commands below from the repository root. The benchmark supports CPU and CUDA execution. Install a CUDA-enabled PyTorch build for GPU runs. The paper reports timings from a Linux server with an NVIDIA T4 (16 GB), eight vCPUs and 32 GiB of system memory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For chromosome phasing, install the QHap dependencies in the same environment. The four workflow directories include their own requirements files. The recorded phasing environment used Python 3.12.3 and PyTorch 2.11.0 with CUDA 12.8. GPU phasing uses Triton on Linux.

```bash
python -m pip install -r qhap/02_native_singlepass/PLbSB/QHap/requirements.txt
```

## Max-Cut and Beasley QUBO benchmarks

| Solver family | Ballistic | Discrete | Implementation |
|---|---|---|---|
| Simulated bifurcation | bSB | dSB | [SB.py](solvers/SB.py) |
| Tabu-enhanced SB | TEbSB | TEdSB | [tesb.py](solvers/tesb.py) |
| Phase-leading SB | PLbSB | PLdSB | [PLSB.py](solvers/PLSB.py) |

The full benchmark contains [71 Gset graphs](data/benchmarks/gset_benchmark), [60 Beasley QUBO instances](data/benchmarks/beasley) and [K2000](data/benchmarks/k2000/WK2000_1.rud). The [instance catalog](data/benchmark_targets.csv) gives each problem size, objective direction, best-known value and membership in Table 1. Beasley coefficients and targets use the minimization convention of the paper, with signs reversed from the OR-Library maximization problems. The comparison driver performs the QUBO-to-Ising conversion, including the local fields and objective offset.

A short CPU run exercises all six solvers on one Max-Cut graph and one QUBO instance.

```bash
python benchmarks/compare.py --instances G1 bqp50-1 --backend cpu --runs 1 --n-iter 30 --batch-size 8 --output-dir outputs/smoke
```

To run the 31 instances in Table 1, use the following command. To run all 132 instances, omit `--main-table`. To choose solvers, pass names such as `--algorithms bSB PLbSB`. For a single Max-Cut instance, each solver file also provides its own command-line entry point.

```bash
python benchmarks/compare.py --main-table --backend gpu --output-dir outputs/table1
python solvers/PLSB.py data/benchmarks/gset_benchmark/G2 --variant PLbSB --backend gpu --seed 666
```

The paper uses 100 independent runs per solver and instance, with seeds 666–765 and 128 parallel trajectories per run. SB and PLSB use 10,000 production iterations. SB tests five integration steps for 1,000 iterations each. TESB uses a 1,000-iteration warm-up, four trials of 1,000 iterations for the coupling scale, and 9,000 production iterations after restart. PLSB calculates its coupling scale, lead times and integration steps from the input.

Each run contributes the best final objective among its 128 trajectories. The driver writes the run-level objectives and timings to `SB_raw_results.csv`, with per-instance summaries in `SB_comparison.csv` and `SB_comparison.xlsx`. The [Table 1 results](results/benchmark_table1.csv) give observed hits, mean solver-call time and estimated time to solution at 99% success probability. Solver-call time includes parameter preparation. For a zero-hit entry, `zero_hit_threshold_s` gives the empirical reporting threshold used for `>L` in the paper.

In the ballistic family, PLbSB reached the best-known value on 22 of the 31 instances, TEbSB on nine and bSB on none. In the discrete family, PLdSB had lower estimated time to solution than dSB on 30 instances.

## HG002 chromosome 22 haplotype phasing

The phasing input consists of CycloneSEQ reads aligned to CHM13v2.0, their BAM index and an input VCF containing 28,657 heterozygous SNPs. The phased truth VCF is used during evaluation. The index and both VCFs are included in [data/chr22](data/chr22). The BAM is 2,334,072,485 bytes and is distributed in 18 parts.

Restore the BAM from the public QHap release and verify the four inputs with the following commands. The script checks the SHA-256 digest of each part and of the assembled BAM. Allow about 4.7 GB of free space during restoration.

```bash
python scripts/fetch_chr22.py
python scripts/fetch_chr22.py --check
python qhap/run.py --check
```

The same 18 parts are also available in the [PLSB chromosome 22 data release](https://github.com/Zr1311/PLSB/releases/tag/chr22-data-v1). To assemble parts downloaded separately, run `python scripts/fetch_chr22.py --parts-dir /path/to/parts`. The [input manifest](data/chr22/inputs.json) records file sizes, checksums and the upstream release URLs.

| Workflow | bSB entry point | PLbSB entry point |
|---|---|---|
| Original iterative SNP-based QHap-fast | [run.py](qhap/01_original_workflow/bSB/run.py) | [run.py](qhap/01_original_workflow/PLbSB/run.py) |
| Single pass with genomic-prefix refinement | [run.py](qhap/02_native_singlepass/bSB/run.py) | [run.py](qhap/02_native_singlepass/PLbSB/run.py) |

In the original iterative workflow, PLbSB replaces the ballistic coupling rule while retaining QHap’s coupling normalization, unit integration step and outer rounds. It divides 128 trajectories equally among the lead times `0.001 × [0, 0.005, 0.05, 0.1, 0.25, 0.5, 1, 2]`. In the single-pass workflow, each connected component is solved once by native bSB or endogenous-parameter PLbSB. Both use the same genomic-prefix refinement, which accepts up to ten cut-improving prefix reversals per component.

The first command runs one method. The second reproduces the design of Table 3, with two executions per method at seed 666. Give each command a fresh output directory. Each production solve uses 128 trajectories and 500 iterations for components with fewer than 5,000 vertices, or 1,000 iterations otherwise.

```bash
python qhap/02_native_singlepass/PLbSB/run.py --output outputs/chr22-single-plbsb --seed 666
python qhap/run.py --output outputs/table3 --seed 666 --repeats 2 --threads 8
```

Each run starts from BAM and VCF, extracts fragments, constructs the SNP graph, solves its connected components, writes a phased VCF and evaluates it against the HG002 truth. The [eight initial component graphs](data/chr22/components) are available separately for graph-level experiments. They cover 28,656 SNPs. `J.npz` is the symmetric SciPy CSR Ising matrix, with `J = -W` for the weighted Max-Cut graph. Row `i` corresponds to the one-based VCF genomic position in `nodes.npy[i]`. The [component index](data/chr22/components.csv) gives vertex and undirected edge counts and genomic spans.

| Table 3 workflow | Solver | Mismatched sites | Disagreement runs | End-to-end time (s) |
|---|---|---:|---:|---:|
| Original iterative | bSB | 7,048 | 5 | 147.26 |
| Original iterative | PLbSB | 2,077 | 3 | 130.89 |
| Single pass and prefix refinement | bSB | 7,868 | 28 | 102.72 |
| Single pass and prefix refinement | PLbSB | 0 | 0 | 98.61 |

The QHap evaluator chooses haplotype orientation separately for each metric within each phase set. HE counts mismatched sites and SE counts contiguous runs of disagreement. The chromosome-wide denominators are 28,656 and 28,655. End-to-end time is the sum of fragment extraction and complete phasing time, averaged over the two executions. Evaluation is timed separately. See the [workflow results](results/chr22_workflows.csv) and the component-level results for the [original](results/chr22_iterative_components.csv) and [single-pass](results/chr22_singlepass_components.csv) workflows.

The [four phased VCFs from the T4 runs](results/chr22_phased) allow independent evaluation of Table 3. For example:

```bash
python qhap/01_original_workflow/PLbSB/QHap/metrics/evaluate.py --phased results/chr22_phased/iterative_PLbSB.vcf.gz --truth data/chr22/chr22.phased_snps.vcf.gz --chrom chr22 --truth-gt-mode gt --output outputs/iterative-plbsb-evaluation.json
```

In an end-to-end check on an RTX 5060 Laptop GPU at seed 666, both single-pass runs reproduced the T4 phased VCFs byte for byte. The original iterative workflow draws its initial positions and momenta on the GPU. For seven of the eight initial components, their checksums differed between the RTX 5060 and T4 runs despite identical graphs and seeds. Both iterative runs on the RTX 5060 yielded HE = 7,581 and SE = 2. The table above reports the T4 measurements.

## Sources

- The ballistic and discrete baselines follow Goto et al. [High-performance combinatorial optimization based on classical mechanics](https://doi.org/10.1126/sciadv.abe7953).
- The tabu-enhanced baselines follow Tao et al. [Tabu-Enhanced Simulated Bifurcation for combinatorial optimization](https://doi.org/10.1038/s42005-026-02538-2).
- The benchmark data come from the [Stanford Gset collection](https://web.stanford.edu/~yyye/yyye/Gset/), [Beasley’s OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/bqpinfo.html) and the [K2000 distribution](https://github.com/hariby/SA-complete-graph/blob/9a236ea2cfc387aac4ddbef683c8b2be35adcc17/WK2000_1.rud). The [K2000 license notice](licenses/K2000-MIT.txt) is included.
- The SNP-based phasing code is adapted from Zhang et al., [QHap](https://arxiv.org/abs/2603.25762). Each implementation retains the upstream Apache-2.0 license. The [QHap data archive](https://github.com/Zr1311/QHap/tree/d6648df60e6ddce391b1a0f804ca15d3fca0c2bd/data) documents the CycloneSEQ alignment and HG002 T2TQ100 truth set.

To verify the tracked data files from the repository root on Linux, run `sha256sum --quiet -c data/SHA256SUMS`.
