#!/usr/bin/env python3
"""Single-pass SNP-based QHap with native bSB or PLbSB and genomic-prefix refinement."""
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace
import numpy as np
import scipy
from scipy.sparse import save_npz
import torch
from .phasing_io import edges_to_sparse_matrix, save_phased_vcf
from .prefix_refinement import refine_prefixes
from solvers import PLSB, SB
from .coupling_product import coupling_product


class PhasingBSB(SB.BSB):
    def _matmul_torch(self, value):
        if self._dense_J is not None:
            return super()._matmul_torch(value)
        return coupling_product(self.J, value)


class PhasingPLBSB(PLSB.PLBSB):
    def matmul_torch(self, value):
        if self._dense_J is not None:
            return super().matmul_torch(value)
        return coupling_product(self.J, value)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def as_numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def cut(matrix, state):
    s = np.asarray(state, dtype=np.float64)
    return float((s @ (matrix @ s)-matrix.sum())/4)


def solve_partition(matrix, n_iter, batch_size, solve_seed, backend, method):
    """Use the specified solver unchanged; include the bSB pilot in solve time."""
    if backend == 'gpu':
        torch.cuda.synchronize()
    started = time.perf_counter()
    pilot_seconds = 0.0
    if method == 'bSB':
        args = SimpleNamespace(dt=None, n_iter=n_iter, backend=backend, device=None,
                               no_cuda_graph=False, seed=solve_seed, xi=None, mode='bSB')
        dt = SB.select_dt(matrix, None, args, solver_class=PhasingBSB)
        if backend == 'gpu':
            torch.cuda.synchronize()
        pilot_seconds = time.perf_counter()-started
        solver = PhasingBSB(matrix, n_iter=n_iter, batch_size=batch_size, dt=dt,
                     backend=backend+'-float32', seed=solve_seed)
    else:
        solver = PhasingPLBSB(matrix, n_iter=n_iter, batch_size=batch_size,
                              backend=backend+'-float32', seed=solve_seed)
    solver.update()
    cuts = as_numpy(solver.calc_cut()).reshape(-1)
    selected = int(np.argmax(cuts))
    raw = as_numpy(solver.spins())[:, selected].astype(np.int8)
    if backend == 'gpu':
        torch.cuda.synchronize()
    solve_seconds = time.perf_counter()-started
    if not np.all(np.isin(raw, [-1, 1])):
        raise ValueError('Native solver returned nonbinary spins')
    record = dict(selected_trajectory=selected, runtime_info=dict(solver.runtime_info),
                  solver_seconds=solve_seconds, pilot_seconds=pilot_seconds)
    return raw, float(cuts[selected]), record


def phasing_record(initial_haplotype, positions, spins, block_index):
    lookup = {pos: index for index, pos in enumerate(initial_haplotype['positions'])}
    result = {}
    for position, spin in zip(positions, spins):
        index = lookup[position]
        alleles = (initial_haplotype['sequence1'][index], initial_haplotype['sequence2'][index])
        result[position] = alleles[::-1] if spin == -1 else alleles
    return dict(block_idx=block_index-1, phase_set=min(positions), positions=positions, phasing=result)


def process_blocks(components_data, initial_haplotype, output_dir, vcf_file,
                   batch_size=128, run_seed=666, backend='auto', prepare_only=False, *, method):
    """Build each graph in QHap node order, solve once, refine, and write VCFs."""
    solver_source = SB.__file__ if method == "bSB" else PLSB.__file__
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
        raw, selected_cut, solve_record = solve_partition(matrix, n_iter, batch_size, solve_seed, backend, method)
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
                   n_iter=n_iter, batch_size=batch_size, source_sha256=sha(solver_source),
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
