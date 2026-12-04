"""Build the SNP graph and phase its connected components with QHap-fast."""

import argparse
import json
from pathlib import Path
import time

from .graph import main as connected_components
from .observations import build_snp_sparse_matrix, generate_haplotype_data, process_sparse_matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True, choices=("iterative", "singlepass"))
    parser.add_argument("--solver", required=True, choices=("bSB", "PLbSB"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--tau-rule", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("vcf", type=Path)
    parser.add_argument("fragments", type=Path)
    args = parser.parse_args()
    output = args.vcf.resolve().parent
    phased = output / "phasing_output"
    if phased.exists():
        parser.error(f"Phasing output already exists: {phased}")
    if args.backend == "gpu" and not args.prepare_only:
        import torch
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable on this device")

    durations = {}
    start = time.perf_counter()
    reads = build_snp_sparse_matrix(args.vcf, args.fragments)
    matrix = reads["sparse_matrix"]
    positions = reads["position_to_column"]
    durations["Initialize matrix"] = time.perf_counter() - start
    start = time.perf_counter()
    initial, _ = generate_haplotype_data(args.vcf, matrix, positions)
    durations["Initialize haplotype"] = time.perf_counter() - start
    start = time.perf_counter()
    weights = process_sparse_matrices(matrix, positions, initial, reads["sparse_correct_rate"])
    durations["Process matrices"] = time.perf_counter() - start
    start = time.perf_counter()
    components = connected_components(weights, positions)
    durations["Get SNP blocks"] = time.perf_counter() - start

    start = time.perf_counter()
    if args.workflow == "iterative":
        from .iterative import process_blocks
        from .iterative.partition import resolve_options

        options = resolve_options(solver=args.solver.lower(), batch_size=args.batch_size,
                                  seed=args.seed, journal=output / "solver.jsonl", tau_rule=args.tau_rule)
        process_blocks(components, initial, str(phased), str(args.vcf),
                       fragment_reads_file=str(args.fragments), matrix_data=matrix,
                       pos_map=positions, solver_options=options)
    else:
        from .singlepass import process_blocks

        process_blocks(components, initial, phased, str(args.vcf), batch_size=args.batch_size,
                       run_seed=args.seed, backend=args.backend, method=args.solver,
                       prepare_only=args.prepare_only)
    durations["Process blocks"] = time.perf_counter() - start
    (output / "stage_times.json").write_text(json.dumps(durations, indent=2) + "\n", encoding="utf-8")
    with (output / "run_time.txt").open("w", encoding="utf-8") as stream:
        stream.write(f"Solver: {args.solver} ({args.workflow})\n")
        for stage, seconds in durations.items():
            stream.write(f"{stage}: {seconds:.6f} s\n")


if __name__ == "__main__":
    main()
