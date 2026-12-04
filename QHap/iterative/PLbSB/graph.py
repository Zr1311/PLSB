"""Build SNP observations and weighted graph components, then write phased VCF records."""

from collections import defaultdict, deque
import math
from multiprocessing import Pool, cpu_count
import random
import time
from typing import Dict, List, Optional, Set, Tuple, Union

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix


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


def process_chunk_optimized(chunk_data: List[Tuple[int, int, float]], col_indices: List[int],
                            fragment_reads_1_line_count: int, a: float) -> Dict[Tuple[int, int], float]:
    row_data = defaultdict(list)
    for row_idx, col_idx, value in chunk_data:
        row_data[row_idx].append((col_idx, value))

    local_weights = {}

    for row_idx, col_value_pairs in row_data.items():
        num_nz = len(col_value_pairs)
        if num_nz < 2:
            continue

        col_value_pairs.sort(key=lambda x: x[0])
        normalization_divisor = 1.0 / (num_nz - 1)

        for idx1 in range(num_nz):
            col1, val1 = col_value_pairs[idx1]
            abs_val1 = abs(val1)

            end_idx = num_nz
            for idx2 in range(idx1 + 1, end_idx):
                col2, val2 = col_value_pairs[idx2]
                abs_val2 = abs(val2)

                q1_comp = 1.0 - abs_val1
                q2_comp = 1.0 - abs_val2

                p1 = abs_val1 * abs_val2 + q1_comp * q2_comp
                p2 = abs_val1 * q2_comp + abs_val2 * q1_comp

                if p2 == 0:
                    weight = 10.0
                elif p1 == 0:
                    weight = -10.0
                else:
                    if val1 * val2 > 0:
                        weight = math.log10(p1 / p2)
                    else:
                        weight = math.log10(p2 / p1)

                if 0 < fragment_reads_1_line_count < row_idx + 1:
                    norm_weight = weight * normalization_divisor * a
                else:
                    norm_weight = weight * normalization_divisor

                if abs(norm_weight) < 1e-9:
                    continue

                pair_key = (min(col1, col2), max(col1, col2))
                if pair_key in local_weights:
                    local_weights[pair_key] += norm_weight
                else:
                    local_weights[pair_key] = norm_weight

    return local_weights


def make_fragment_chunks(matrix_data: List[Tuple[int, int, float]],
                         target_chunk_size: int,
                         fragment_reads_1_line_count: int = 0) -> List[List[Tuple[int, int, float]]]:
    """Keep each fragment intact and make accumulation independent of record order."""
    row_data = defaultdict(list)
    for row_idx, col_idx, value in matrix_data:
        row_data[row_idx].append((col_idx, value))

    fragments = []
    for row_idx, observations in row_data.items():
        observations.sort()
        secondary_reads = 0 < fragment_reads_1_line_count < row_idx + 1
        fragments.append((secondary_reads, observations, row_idx))
    # Row identifiers change when extraction workers return records in a
    # different order. Sort by content instead, retaining duplicate fragments
    # and their original read-source class for the optional factor a.
    fragments.sort(key=lambda fragment: (fragment[0], fragment[1]))

    chunks = []
    chunk = []
    for _, observations, row_idx in fragments:
        if chunk and len(chunk) + len(observations) > target_chunk_size:
            chunks.append(chunk)
            chunk = []
        chunk.extend((row_idx, col_idx, value) for col_idx, value in observations)
    if chunk:
        chunks.append(chunk)
    return chunks


def compute_edge_weights_optimized(matrix_weight: List[Tuple[int, int, float]],
                                   pos_to_col_idx: Dict[int, int],
                                   fragment_reads_1_line_count: int = 0,
                                   a: float = 1.0) -> Tuple[Optional[Dict[Tuple[int, int], float]],
Optional[Dict[int, int]],
Optional[Set[int]]]:
    print(f"Processing matrix data with {len(matrix_weight)} records")

    col_idx_to_pos = {idx: pos for pos, idx in pos_to_col_idx.items()}
    col_indices = sorted(col_idx_to_pos.keys())

    if not col_indices:
        print("Error: Empty column mapping")
        return None, None, None

    matrix_data = []
    for row_idx, col_idx, value in matrix_weight:
        float_val = float(value)
        if float_val != 0 and col_idx in col_idx_to_pos:
            matrix_data.append((row_idx, col_idx, float_val))

    print(f"{len(matrix_data)} non-zero records after filtering")

    if not matrix_data:
        return {}, col_idx_to_pos, set(col_idx_to_pos.values())

    # Fixed task partitioning also preserves the floating-point accumulation
    # order when the number of available workers changes.
    optimal_chunk_size = max(1000, len(matrix_data) // 32)
    chunks = make_fragment_chunks(matrix_data, optimal_chunk_size,
                                  fragment_reads_1_line_count)
    num_processes = min(cpu_count(), 8, len(chunks))

    print(f"Split data into {len(chunks)} complete-fragment chunks "
          f"with a target of {optimal_chunk_size} records each")

    with Pool(processes=num_processes) as pool:
        from functools import partial
        process_func = partial(
            process_chunk_optimized,
            col_indices=col_indices,
            fragment_reads_1_line_count=fragment_reads_1_line_count,
            a=a
        )

        results = [pool.apply_async(process_func, (chunk,)) for chunk in chunks]

        total_weights = {}
        for result in results:
            partial_dict = result.get()
            for key, val in partial_dict.items():
                if abs(val) < 1e-9:
                    continue
                if key in total_weights:
                    total_weights[key] += val
                    if abs(total_weights[key]) < 1e-9:
                        del total_weights[key]
                else:
                    total_weights[key] = val

    print(f"Calculated {len(total_weights)} non-zero weights between column pairs")

    edge_weights = {}
    all_positions = set(col_idx_to_pos.values())

    for (i, j), weight in total_weights.items():
        if abs(weight) < 1e-9:
            continue
        pos1 = col_idx_to_pos[i]
        pos2 = col_idx_to_pos[j]
        edge_weights[(pos1, pos2)] = -weight

    return edge_weights, col_idx_to_pos, all_positions


class UnionFindOptimized:
    def __init__(self, nodes: Set[int]):
        self.nodes = sorted(nodes)
        self.node_to_idx = {node: i for i, node in enumerate(self.nodes)}
        self.idx_to_node = {i: node for i, node in enumerate(self.nodes)}

        n = len(self.nodes)
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, node: int) -> int:
        idx = self.node_to_idx[node]
        if self.parent[idx] != idx:
            self.parent[idx] = self.find(self.idx_to_node[self.parent[idx]])
        return self.idx_to_node[self.parent[idx]]

    def union(self, x: int, y: int) -> None:
        px, py = self.find(x), self.find(y)
        if px == py:
            return

        px_idx, py_idx = self.node_to_idx[px], self.node_to_idx[py]
        if self.rank[px_idx] < self.rank[py_idx]:
            self.parent[px_idx] = py_idx
        elif self.rank[px_idx] > self.rank[py_idx]:
            self.parent[py_idx] = px_idx
        else:
            self.parent[py_idx] = px_idx
            self.rank[px_idx] += 1


def find_connected_components_ultra_optimized(edge_weights: Dict[Tuple[int, int], float],
                                              all_positions: Set[int]) -> List[
    Tuple[Set[int], List[Tuple[int, int, float]]]]:
    if not edge_weights:
        return []

    uf = UnionFindOptimized(all_positions)

    for (pos1, pos2), _ in edge_weights.items():
        uf.union(pos1, pos2)

    components_dict = defaultdict(set)
    for node in all_positions:
        root = uf.find(node)
        components_dict[root].add(node)

    components_data = []
    single_node_components = 0

    for component in components_dict.values():
        if len(component) == 1:
            single_node_components += 1
            continue

        component_edges = []
        for (pos1, pos2), weight in edge_weights.items():
            if pos1 in component and pos2 in component:
                component_edges.append((pos1, pos2, weight))

        components_data.append((component, component_edges))
        print(f"Component {len(components_data)}: {len(component)} nodes, {len(component_edges)} edges")

    print(f"Found {len(components_dict)} total components, {single_node_components} single-node components filtered")
    print(f"Retained {len(components_data)} valid components (>=2 nodes)")

    return components_data


def find_connected_components_bfs_optimized(edge_weights: Dict[Tuple[int, int], float],
                                            all_positions: Set[int]) -> List[
    Tuple[Set[int], List[Tuple[int, int, float]]]]:
    nodes = sorted(all_positions)
    node_to_idx = {node: i for i, node in enumerate(nodes)}

    n = len(nodes)
    adjacency = [[] for _ in range(n)]

    edge_dict = {}
    for (pos1, pos2), weight in edge_weights.items():
        if abs(weight) < 1e-9:
            continue
        if pos1 in node_to_idx and pos2 in node_to_idx:
            idx1, idx2 = node_to_idx[pos1], node_to_idx[pos2]
            adjacency[idx1].append(idx2)
            adjacency[idx2].append(idx1)
            edge_dict[(min(pos1, pos2), max(pos1, pos2))] = weight

    for i in range(n):
        adjacency[i] = list(set(adjacency[i]))

    visited = [False] * n
    components_data = []
    single_node_components = 0

    for start_idx in range(n):
        if visited[start_idx]:
            continue

        component_indices = []
        queue = deque([start_idx])
        visited[start_idx] = True

        while queue:
            current_idx = queue.popleft()
            component_indices.append(current_idx)

            for neighbor_idx in adjacency[current_idx]:
                if not visited[neighbor_idx]:
                    visited[neighbor_idx] = True
                    queue.append(neighbor_idx)

        if len(component_indices) == 1:
            single_node_components += 1
            continue

        component = {nodes[idx] for idx in component_indices}

        component_edges = []
        for idx1 in component_indices:
            node1 = nodes[idx1]
            for idx2 in adjacency[idx1]:
                node2 = nodes[idx2]
                if node1 < node2 and node2 in component:
                    edge_key = (node1, node2)
                    if edge_key in edge_dict:
                        component_edges.append((node1, node2, edge_dict[edge_key]))

        components_data.append((component, component_edges))
        print(f"Component {len(components_data)}: {len(component)} nodes, {len(component_edges)} edges")

    print(f"Found {n - sum(visited) + len(components_data) + single_node_components} total components, "
          f"{single_node_components} single-node components filtered")
    print(f"Retained {len(components_data)} valid components (>=2 nodes)")

    return components_data


def main_optimized(matrix_weight: List[Tuple[int, int, float]],
                   pos_to_col_idx: Dict[int, int],
                   return_networkx: bool = False,
                   use_union_find: bool = True,
                   min_component_size: int = 2,
                   fragment_reads_1_line_count: int = 0,
                   a: float = 1.0) -> Union[List[Tuple[Set[int], List[Tuple[int, int, float]]]], List]:
    compute_weights_start_time = time.time()

    edge_weights, col_idx_to_pos, all_positions = compute_edge_weights_optimized(
        matrix_weight,
        pos_to_col_idx,
        fragment_reads_1_line_count=fragment_reads_1_line_count,
        a=a
    )
    if edge_weights is None:
        print("Edge weight calculation failed")
        return None

    compute_weights_end_time = time.time()
    compute_weights_time = compute_weights_end_time - compute_weights_start_time
    print(f"Edge weight calculation time: {compute_weights_time:.2f}s")

    find_components_start_time = time.time()

    if use_union_find:
        print("Finding connected components using Union-Find...")
        components_data = find_connected_components_ultra_optimized(edge_weights, all_positions)
    else:
        print("Finding connected components using BFS...")
        components_data = find_connected_components_bfs_optimized(edge_weights, all_positions)

    find_components_end_time = time.time()
    find_components_time = find_components_end_time - find_components_start_time
    print(f"Component detection time: {find_components_time:.2f}s")

    if return_networkx:
        print("Converting to NetworkX format...")
        convert_start_time = time.time()

        components_graphs = []
        for nodes, edges in components_data:
            G = nx.Graph()
            G.add_nodes_from(nodes)
            filtered_edges = [(u, v, w) for u, v, w in edges if abs(w) >= 1e-9]
            G.add_weighted_edges_from(filtered_edges)
            components_graphs.append(G)

        convert_time = time.time() - convert_start_time
        print(f"NetworkX conversion time: {convert_time:.2f}s")

        total_time = compute_weights_time + find_components_time + convert_time
        print(f"Total time: {total_time:.2f}s")
        return components_graphs
    else:
        total_time = compute_weights_time + find_components_time
        print(f"Total time: {total_time:.2f}s")
        return components_data


def connected_components(matrix_weight, pos_to_col_idx, return_networkx=False, use_union_find=False, min_component_size=2,
         fragment_reads_1_line_count=0, a=1.0):
    return main_optimized(
        matrix_weight,
        pos_to_col_idx,
        return_networkx,
        use_union_find,
        min_component_size,
        fragment_reads_1_line_count=fragment_reads_1_line_count,
        a=a
    )


def compute_edge_weights(matrix_weight, pos_to_col_idx, fragment_reads_1_line_count=0, a=1.0):
    return compute_edge_weights_optimized(matrix_weight, pos_to_col_idx, fragment_reads_1_line_count, a)


def find_connected_components_union_find(edge_weights, all_positions):
    return find_connected_components_ultra_optimized(edge_weights, all_positions)


def find_connected_components_from_edges_optimized(edge_weights, all_positions):
    return find_connected_components_bfs_optimized(edge_weights, all_positions)


def process_chunk(chunk_data, col_indices, fragment_reads_1_line_count=0, a=1.0):
    return process_chunk_optimized(chunk_data, col_indices, fragment_reads_1_line_count, a)


def edges_to_sparse_matrix(edges_data, nodes_list, negate=True):
    """
    将边列表转换为稀疏矩阵格式，用于BSB算法。

    参数:
    - edges_data: 边数据列表，每项为 (node1, node2, weight)
    - nodes_list: 节点列表
    - negate: 是否对权重取负

    返回:
    - G: scipy.sparse.csr_matrix
    - node_map: 节点到索引的映射
    """
    node_map = {node: idx for idx, node in enumerate(nodes_list)}
    n_v = len(nodes_list)

    if not edges_data:
        # 处理没有边的情况（孤立节点）
        return csr_matrix((n_v, n_v)), node_map

    # 向量化处理
    edges_array = np.array(edges_data, dtype=object)
    nodes1 = edges_array[:, 0]
    nodes2 = edges_array[:, 1]
    weights = edges_array[:, 2].astype(float)

    # 使用向量化操作获取索引
    row_indices = np.array([node_map[n] for n in nodes1])
    col_indices = np.array([node_map[n] for n in nodes2])

    # 构建双向边
    row = np.concatenate([row_indices, col_indices])
    col = np.concatenate([col_indices, row_indices])
    data = np.concatenate([weights, weights])

    if negate:
        data = -data

    G = coo_matrix((data, (row, col)), shape=(n_v, n_v))
    return G.tocsr(), node_map


def read_vcf_header(vcf_file):
    """
    读取VCF文件的头部信息
    """
    header_lines = []
    with open(vcf_file, 'r') as f:
        for line in f:
            if line.startswith('#'):
                header_lines.append(line.rstrip())
            else:
                break
    return header_lines


def parse_vcf_line(line):
    """
    解析VCF数据行
    """
    fields = line.strip().split('\t')
    return {
        'chrom': fields[0],
        'pos': int(fields[1]),
        'id': fields[2],
        'ref': fields[3],
        'alt': fields[4],
        'qual': fields[5],
        'filter': fields[6],
        'info': fields[7],
        'format': fields[8],
        'sample': fields[9]
    }


def modify_vcf_line(vcf_line_dict, phase_info, phase_set):
    """
    修改VCF行，添加phasing信息

    参数:
    - vcf_line_dict: 解析后的VCF行字典
    - phase_info: (hap1_allele, hap2_allele) 元组
    - phase_set: phase set ID (block的第一个位点)
    """
    # 解析FORMAT和SAMPLE字段
    format_fields = vcf_line_dict['format'].split(':')
    sample_values = vcf_line_dict['sample'].split(':')

    # 获取GT字段的索引
    gt_index = format_fields.index('GT')
    gt_value = sample_values[gt_index]

    # 确定phased genotype
    hap1_allele, hap2_allele = phase_info

    # 构建phased GT
    if hap1_allele == vcf_line_dict['ref']:
        gt1 = '0'
    else:
        gt1 = '1'

    if hap2_allele == vcf_line_dict['ref']:
        gt2 = '0'
    else:
        gt2 = '1'

    phased_gt = f"{gt1}|{gt2}"

    # 更新GT值
    sample_values[gt_index] = phased_gt

    # 添加PS字段
    if 'PS' not in format_fields:
        format_fields.append('PS')
        sample_values.append(str(phase_set))
    else:
        ps_index = format_fields.index('PS')
        sample_values[ps_index] = str(phase_set)

    # 重建FORMAT和SAMPLE字段
    new_format = ':'.join(format_fields)
    new_sample = ':'.join(sample_values)

    # 构建新的VCF行
    fields = [
        vcf_line_dict['chrom'],
        str(vcf_line_dict['pos']),
        vcf_line_dict['id'],
        vcf_line_dict['ref'],
        vcf_line_dict['alt'],
        vcf_line_dict['qual'],
        vcf_line_dict['filter'],
        vcf_line_dict['info'],
        new_format,
        new_sample
    ]

    return '\t'.join(fields)


def save_phased_vcf(vcf_file, all_phasing_results, output_path):
    """
    生成phased VCF文件

    参数:
    - vcf_file: 原始VCF文件路径
    - all_phasing_results: 包含所有block的phasing结果
    - output_path: 输出VCF文件路径
    """
    # 读取VCF头部
    header_lines = read_vcf_header(vcf_file)

    # 添加PS格式说明（如果不存在）
    ps_header = '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase set identifier">'
    if ps_header not in header_lines:
        # 在最后一个FORMAT行后添加PS说明
        for i in range(len(header_lines) - 1, -1, -1):
            if header_lines[i].startswith('##FORMAT='):
                header_lines.insert(i + 1, ps_header)
                break

    # 创建位置到phasing信息的映射
    pos_to_phasing = {}
    for block_info in all_phasing_results:
        for pos in block_info['phasing']:
            pos_to_phasing[pos] = {
                'phase_info': block_info['phasing'][pos],
                'phase_set': block_info['phase_set']
            }

    # 写入输出文件
    with open(output_path, 'w') as out_f:
        # 写入头部
        for header_line in header_lines:
            out_f.write(header_line + '\n')

        # 处理数据行
        with open(vcf_file, 'r') as in_f:
            for line in in_f:
                if line.startswith('#'):
                    continue

                vcf_dict = parse_vcf_line(line)
                pos = vcf_dict['pos']

                if pos in pos_to_phasing:
                    # 有phasing信息，修改行
                    phasing_info = pos_to_phasing[pos]
                    modified_line = modify_vcf_line(
                        vcf_dict,
                        phasing_info['phase_info'],
                        phasing_info['phase_set']
                    )
                    out_f.write(modified_line + '\n')
                else:
                    # 没有phasing信息，保持原样（或者可以设置PS=0表示unphased）
                    out_f.write(line)
