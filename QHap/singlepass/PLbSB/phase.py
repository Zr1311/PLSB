"""Phase the connected components of a SNP graph with PLbSB in the singlepass QHap workflow."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.sparse import save_npz, triu
import torch

from .graph import (
    build_snp_sparse_matrix, connected_components, edges_to_sparse_matrix,
    generate_haplotype_data, process_sparse_matrices, save_phased_vcf,
)


def refine_prefixes(matrix, spins, node_coordinates, max_moves=10):
    """Increase the existing Ising cut by at most max_moves prefix flips.

    The cut convention is C(s)=(s.T J s-sum(J))/4. Each gain is computed from
    all edges crossing a genomic boundary. Input matrix, node order and
    supplied spins remain unchanged. Returns a new spin vector and a log.
    """
    started = time.perf_counter()
    a = matrix.astype(np.float64).tocsr()
    s = np.asarray(spins, dtype=np.float64).copy()
    coordinates = np.asarray(node_coordinates, dtype=np.int64)
    if a.shape != (len(s), len(s)) or coordinates.shape != s.shape:
        raise ValueError('Matrix, spins and original node coordinates must agree')
    if not np.all(np.isin(s, [-1., 1.])) or len(np.unique(coordinates)) != len(s):
        raise ValueError('Binary spins and unique coordinates are required')
    if type(max_moves) is not int or max_moves < 0:
        raise ValueError('max_moves must be a nonnegative integer')
    if (a - a.T).nnz or np.any(a.diagonal()) or not np.all(np.isfinite(a.data)):
        raise ValueError('The preserved finite symmetric zero-diagonal graph is required')
    upper = triu(a, 1, format='coo')
    order = np.argsort(coordinates, kind='stable')
    rank = np.empty_like(order)
    rank[order] = np.arange(len(s))
    left = np.minimum(rank[upper.row], rank[upper.col])
    right = np.maximum(rank[upper.row], rank[upper.col])
    tolerance = 64 * np.finfo(np.float64).eps * max(1., float(np.abs(upper.data).sum()))
    moves = []
    for _ in range(max_moves):
        if len(s) < 2 or not upper.nnz:
            break
        weights = -upper.data * s[upper.row] * s[upper.col]
        difference = (np.bincount(left, weights=weights, minlength=len(s)) -
                      np.bincount(right, weights=weights, minlength=len(s)))
        gains = np.cumsum(difference)[:-1]
        boundary = int(np.argmax(gains))
        gain = float(gains[boundary])
        if gain <= tolerance:
            break
        s[order[:boundary + 1]] *= -1
        moves.append(dict(left_coordinate=int(coordinates[order[boundary]]),
                          right_coordinate=int(coordinates[order[boundary + 1]]),
                          nodes_flipped=boundary + 1, predicted_cut_gain=gain))
    return s, dict(moves=moves, max_moves=max_moves, roundoff_tolerance=tolerance,
                   seconds=time.perf_counter() - started,
                   algorithm='greedy positive genomic-prefix cut gain',
                   scope='proposed extra refinement; not the coupling-only algorithm')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cut(matrix, state):
    s = np.asarray(state, dtype=np.float64)
    return float((s @ (matrix @ s)-matrix.sum())/4)


def phasing_record(initial_haplotype, positions, spins, block_index):
    lookup = {pos: index for index, pos in enumerate(initial_haplotype['positions'])}
    result = {}
    for position, spin in zip(positions, spins):
        index = lookup[position]
        alleles = (initial_haplotype['sequence1'][index], initial_haplotype['sequence2'][index])
        result[position] = alleles[::-1] if spin == -1 else alleles
    return dict(block_idx=block_index-1, phase_set=min(positions), positions=positions, phasing=result)


def process_blocks(components_data, initial_haplotype, output_dir, vcf_file,
                   batch_size=128, run_seed=666, backend='auto', prepare_only=False):
    """Build each graph in QHap node order, solve once, refine, and write VCFs."""
    from .solver import NATIVE_SOLVER_FILE, solve_partition

    method = "PLbSB"
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    if backend == 'auto':
        backend = 'gpu' if torch.cuda.is_available() else 'cpu'
    if backend == 'gpu' and not torch.cuda.is_available() and not prepare_only:
        raise RuntimeError('CUDA is required for --backend gpu')
    torch.set_num_threads(1)
    write_json(output/'environment.json', dict(python=sys.version, platform=platform.platform(),
               numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__,
               cuda=torch.version.cuda, backend=backend,
               gpu=torch.cuda.get_device_name(0) if backend == 'gpu' and not prepare_only else None))
    write_json(output/'initial_haplotype.json', initial_haplotype)
    rows, prepared_rows, zero_phasing, initial_phasing, final_phasing = [], [], [], [], []
    for block_index, (nodes, edges) in enumerate(components_data, 1):
        positions = list(nodes)
        if len(positions) < 2 or not edges:
            continue
        matrix, node_map = edges_to_sparse_matrix(edges, positions)
        matrix = matrix.astype(np.float64).tocsr()
        coordinates = np.asarray(positions, dtype=np.int64)
        folder = output/'graphs'/f'block_{block_index:03d}'
        folder.mkdir(parents=True)
        save_npz(folder/'J.npz', matrix)
        np.save(folder/'nodes.npy', coordinates)
        prepared = dict(block=block_index, N=matrix.shape[0], edges=matrix.nnz//2,
                        matrix_sha256=sha(folder/'J.npz'))
        prepared_rows.append(prepared)
        zero_phasing.append(phasing_record(initial_haplotype, positions,
                                           np.ones(len(positions), dtype=np.int8), block_index))
        if prepare_only:
            continue
        solve_seed = int(np.random.SeedSequence([run_seed, block_index, 1]).generate_state(1)[0])
        n_iter = 500 if len(positions) < 5000 else 1000
        raw, selected_cut, solve_record = solve_partition(matrix, n_iter, batch_size, solve_seed, backend)
        applied = np.ones(raw.size, dtype=np.int8)
        if selected_cut >= 0 and not np.all(raw == raw[0]):
            minority = 1 if np.count_nonzero(raw == 1) <= np.count_nonzero(raw == -1) else -1
            applied[raw == minority] = -1
        final, refinement = refine_prefixes(matrix, applied, coordinates, max_moves=10)
        final = final.astype(np.int8)
        initial_cut, final_cut = cut(matrix, applied), cut(matrix, final)
        gain = sum(move['predicted_cut_gain'] for move in refinement['moves'])
        if abs(final_cut-initial_cut-gain) >= 1e-6:
            raise ArithmeticError('Prefix gains do not match the final cut')
        row = dict(method=method, **prepared, run_seed=run_seed, solve_seed=solve_seed,
                   n_iter=n_iter, batch_size=batch_size, source_sha256=sha(NATIVE_SOLVER_FILE),
                   **solve_record, initial_cut=initial_cut, final_cut=final_cut, refinement=refinement)
        write_json(output/'components'/f'block_{block_index:03d}.json', row)
        states = output/'states'
        states.mkdir(exist_ok=True)
        np.savez_compressed(states/f'block_{block_index:03d}.npz', raw=raw, applied=applied, final=final)
        rows.append(row)
        initial_phasing.append(phasing_record(initial_haplotype, positions, applied, block_index))
        final_phasing.append(phasing_record(initial_haplotype, positions, final, block_index))
        print(f'Block {block_index}: N={len(positions)}, prefix moves={len(refinement["moves"])}', flush=True)
    save_phased_vcf(vcf_file, zero_phasing, str(output/'initial_haplotypes.vcf'))
    write_json(output/'prepared.json', dict(method=method, components=prepared_rows,
               initial_haplotype_seed=42, run_seed=run_seed, batch_size=batch_size))
    if prepare_only:
        return
    save_phased_vcf(vcf_file, initial_phasing, str(output/'phased_initial.vcf'))
    save_phased_vcf(vcf_file, final_phasing, str(output/'phased.vcf'))
    result = dict(method=method, seed=run_seed, components=rows,
                  solver_seconds=sum(row['solver_seconds'] for row in rows),
                  pilot_seconds=sum(row['pilot_seconds'] for row in rows),
                  refinement_seconds=sum(row['refinement']['seconds'] for row in rows),
                  total_prefix_moves=sum(len(row['refinement']['moves']) for row in rows))
    write_json(output/'complete.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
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
    process_blocks(components, initial, phased, str(args.vcf), batch_size=args.batch_size,
                   run_seed=args.seed, backend=args.backend, prepare_only=args.prepare_only)
    durations["Process blocks"] = time.perf_counter() - start
    (output / "stage_times.json").write_text(json.dumps(durations, indent=2) + "\n", encoding="utf-8")
    with (output / "run_time.txt").open("w", encoding="utf-8") as stream:
        stream.write("Solver: PLbSB (singlepass)\n")
        for stage, seconds in durations.items():
            stream.write(f"{stage}: {seconds:.6f} s\n")


if __name__ == "__main__":
    main()
