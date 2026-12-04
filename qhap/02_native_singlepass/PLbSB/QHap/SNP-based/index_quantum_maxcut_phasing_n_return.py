#!/usr/bin/env python3
"""SNP-based QHap preprocessing, one native solve per block, and prefix refinement."""
import argparse
import json
import os
import sys
import time
import get_init_matrix
import get_Snps_Map_n_block
from init_haplotype import generate_haplotype_data
from get_matrix import process_sparse_matrices
from BSB_get_haplotype_fast import process_blocks, METHOD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fast', action='store_true', help='Compatibility flag; this implementation uses the fast workflow.')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=666)
    parser.add_argument('--backend', choices=['auto', 'cpu', 'gpu'], default='auto')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('vcf_file')
    parser.add_argument('fragment_reads_file')
    args = parser.parse_args()
    if args.seed < 0 or args.batch_size < 1:
        parser.error('seed must be nonnegative and batch size must be positive')
    output_dir = os.path.dirname(os.path.abspath(args.vcf_file))
    phasing_output_dir = os.path.join(output_dir, 'phasing_output')
    if os.path.exists(phasing_output_dir):
        parser.error('Use a fresh VCF/output directory; phasing_output already exists')
    timings = {}
    started = time.perf_counter()
    result = get_init_matrix.build_snp_sparse_matrix(args.vcf_file, args.fragment_reads_file)
    matrix = result['sparse_matrix']
    correct_rates = result['sparse_correct_rate']
    pos_map = result['position_to_column']
    timings['Initialize matrix'] = time.perf_counter()-started
    started = time.perf_counter()
    init_haplotype, all_nodes = generate_haplotype_data(args.vcf_file, matrix, pos_map)
    timings['Initialize haplotype'] = time.perf_counter()-started
    started = time.perf_counter()
    matrix_weight = process_sparse_matrices(matrix, pos_map, init_haplotype, correct_rates)
    timings['Process matrices'] = time.perf_counter()-started
    started = time.perf_counter()
    components_graphs = get_Snps_Map_n_block.main(matrix_weight, pos_map)
    timings['Get SNP blocks'] = time.perf_counter()-started
    started = time.perf_counter()
    process_blocks(components_graphs, init_haplotype, phasing_output_dir, args.vcf_file,
                   batch_size=args.batch_size, run_seed=args.seed, backend=args.backend,
                   prepare_only=args.prepare_only)
    timings['Process blocks'] = time.perf_counter()-started
    with open(os.path.join(output_dir, 'run_time.txt'), 'w', encoding='utf-8') as out:
        out.write('Solver: native ' + METHOD + '\n')
        for name, seconds in timings.items():
            out.write(f'{name}: {seconds:.6f} s\n')
    with open(os.path.join(output_dir, 'stage_times.json'), 'w', encoding='utf-8') as out:
        json.dump(timings, out, indent=2)
    print('Prepared graphs' if args.prepare_only else 'Phased VCF saved', phasing_output_dir)


if __name__ == '__main__':
    main()
