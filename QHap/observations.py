"""Construct SNP observations and edge contributions from QHap read fragments."""
import random

import pandas as pd


def read_vcf_file(vcf_path):
    vcf_columns = ['CHROM', 'POS', 'ID', 'REF', 'ALT', 'QUAL', 'FILTER', 'INFO', 'FORMAT', 'default']
    vcf_df = pd.read_csv(vcf_path, sep='\t', comment='#', names=vcf_columns, encoding='utf-8')

    sorted_pos = sorted(vcf_df['POS'].unique())
    pos_info_list = []
    for pos in sorted_pos:
        row = vcf_df[vcf_df['POS'] == pos].iloc[0]
        pos_info_list.append((row['REF'], row['ALT']))

    return sorted_pos, pos_info_list


def create_mapping(sorted_pos):
    pos_to_col_idx = {pos: idx for idx, pos in enumerate(sorted_pos)}
    col_idx_to_pos = {idx: pos for idx, pos in enumerate(sorted_pos)}
    return pos_to_col_idx, col_idx_to_pos


def process_phasing_file(phasing_path, pos_info_list, sorted_pos, pos_to_col_idx):
    fragment_to_idx = {}
    idx_to_fragment = {}
    sparse_matrix_data = []
    sparse_correct_rate_data = []
    row_idx = 0

    with open(phasing_path, 'r', encoding='utf-8') as infile:
        for line in infile:
            parts = line.strip().split()
            if not parts:
                continue

            fragment = parts[1]
            fragment_to_idx[fragment] = row_idx
            idx_to_fragment[row_idx] = fragment

            n = int(parts[0])
            blocks = parts[2: 2 + 2 * n]
            quality_str = parts[-1]

            for i in range(n):
                k = int(blocks[2 * i])
                s = blocks[2 * i + 1]

                for j, c in enumerate(s):
                    pos_index = k + j
                    if pos_index > len(pos_info_list):
                        continue

                    ref, alt = pos_info_list[pos_index - 1]
                    base = ref if c == '0' else alt
                    pos = sorted_pos[pos_index - 1]
                    col_idx = pos_to_col_idx[pos]

                    if base != '-':
                        sparse_matrix_data.append((row_idx, col_idx, base))

                    if j < len(quality_str):
                        quality = ord(quality_str[j]) - 33
                        error_rate = 10 ** (-quality / 10)
                        correct_rate = 1 - error_rate
                        if correct_rate > 0:
                            sparse_correct_rate_data.append((row_idx, col_idx, correct_rate))

            row_idx += 1

    return {
        'sparse_matrix': sparse_matrix_data,
        'sparse_correct_rate': sparse_correct_rate_data,
        'fragment_to_index': fragment_to_idx,
        'index_to_fragment': idx_to_fragment
    }


def build_snp_sparse_matrix(vcf_path, phasing_path):
    sorted_pos, pos_info_list = read_vcf_file(vcf_path)
    pos_to_col_idx, col_idx_to_pos = create_mapping(sorted_pos)
    processed = process_phasing_file(phasing_path, pos_info_list, sorted_pos, pos_to_col_idx)

    result = {
        'sorted_positions': sorted_pos,
        'position_info': pos_info_list,
        'position_to_column': pos_to_col_idx,
        'column_to_position': col_idx_to_pos,
        **processed
    }
    return result


def read_sparse_matrix_from_memory(sparse_matrix_data, pos_to_col_idx):
    column_indices = set()
    for row_idx, col_idx, base in sparse_matrix_data:
        column_indices.add(col_idx)

    col_idx_to_pos = {col_idx: pos for pos, col_idx in pos_to_col_idx.items()}

    selected_positions = set()
    for col_idx in column_indices:
        if col_idx in col_idx_to_pos:
            selected_positions.add(col_idx_to_pos[col_idx])

    return selected_positions


def process_snp_data_from_memory(vcf_path, sparse_matrix_data, pos_to_col_idx):
    random.seed(42)

    selected_positions = read_sparse_matrix_from_memory(sparse_matrix_data, pos_to_col_idx)

    snp_dict = {}

    vcf_columns = ['CHROM', 'POS', 'ID', 'REF', 'ALT', 'QUAL', 'FILTER', 'INFO', 'FORMAT', 'default']
    vcf_df = pd.read_csv(vcf_path, sep='\t', comment='#', names=vcf_columns, encoding='utf-8')

    for _, row in vcf_df.iterrows():
        pos = int(row['POS'])

        if pos in selected_positions:
            ref_base = row['REF']
            alt_base = row['ALT']
            snp_dict[pos] = {'ref': ref_base, 'alt': alt_base}

    sorted_positions = sorted(snp_dict.keys())

    seq1 = []
    seq2 = []

    for pos in sorted_positions:
        bases = [snp_dict[pos]['ref'], snp_dict[pos]['alt']]
        random.shuffle(bases)
        seq1.append(bases[0])
        seq2.append(bases[1])

    init_haplotype = {
        'positions': sorted_positions,
        'sequence1': seq1,
        'sequence2': seq2
    }

    all_nodes = sorted_positions

    return init_haplotype, all_nodes


def generate_haplotype_data(vcf_file, matrix_data, pos_map):
    init_haplotype, all_nodes = process_snp_data_from_memory(
        vcf_file,
        matrix_data,
        pos_map
    )

    return init_haplotype, all_nodes


def process_sparse_matrices(matrix, pos_map, init_haplotype, correct_rates):
    col_idx_to_pos = {col_idx: pos for pos, col_idx in pos_map.items()}

    h1_map = {}
    h2_map = {}

    positions = init_haplotype['positions']
    sequence1 = init_haplotype['sequence1']
    sequence2 = init_haplotype['sequence2']

    for i, pos in enumerate(positions):
        h1_map[pos] = sequence1[i]
        h2_map[pos] = sequence2[i]

    snp_data = {}
    for row_idx, col_idx, base in matrix:
        snp_data[(row_idx, col_idx)] = base

    correct_rate_data = {}
    for row_idx, col_idx, rate in correct_rates:
        correct_rate_data[(row_idx, col_idx)] = rate

    ternary_matrix = {}
    for (row_idx, col_idx), base in snp_data.items():
        if col_idx not in col_idx_to_pos:
            continue

        pos = col_idx_to_pos[col_idx]

        if pos not in h1_map or pos not in h2_map:
            continue

        h1_base = h1_map[pos]
        h2_base = h2_map[pos]

        if base == h1_base:
            ternary_matrix[(row_idx, col_idx)] = 1
        elif base == h2_base:
            ternary_matrix[(row_idx, col_idx)] = -1

    weighted_matrix_data = []
    for (row_idx, col_idx), value in ternary_matrix.items():
        rate = correct_rate_data.get((row_idx, col_idx), 1.0)
        weighted_value = value * rate
        if weighted_value != 0:
            weighted_matrix_data.append((row_idx, col_idx, weighted_value))

    return weighted_matrix_data
