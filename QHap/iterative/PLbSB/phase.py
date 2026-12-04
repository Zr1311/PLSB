"""Phase the connected components of a SNP graph with PLbSB in the iterative QHap workflow."""

import argparse
from collections import Counter, OrderedDict, defaultdict
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple
import warnings

from numba import jit, prange
import numpy as np
import torch

from .graph import (
    build_snp_sparse_matrix, connected_components, edges_to_sparse_matrix,
    generate_haplotype_data, process_sparse_matrices, save_phased_vcf,
)


class PhasingPostProcessorOptimized:
    def __init__(self, vcf_file, fragment_reads_file, phased_vcf_file, matrix_data, pos_map):
        self.vcf_file = vcf_file
        self.fragment_reads_file = fragment_reads_file
        self.phased_vcf_file = phased_vcf_file
        self.matrix_data = matrix_data
        self.pos_map = pos_map

        self.idx_to_pos = OrderedDict((idx, pos) for pos, idx in sorted(pos_map.items()))

        self.vcf_data = self._read_vcf_data_optimized()
        self.reads_data = self._parse_fragment_reads_optimized()
        self.phasing_result = self._read_phased_vcf_optimized()

        self._preprocess_reads_data()

        self.position_stats = {}
        self._initialize_position_stats()

    def _read_vcf_data_optimized(self) -> Dict:
        vcf_data = OrderedDict()
        with open(self.vcf_file, 'r') as f:
            lines = [line for line in f if not line.startswith('#')]

        parsed_lines = []
        for line in lines:
            fields = line.strip().split('\t')
            pos = int(fields[1])
            parsed_lines.append((pos, fields))

        parsed_lines.sort(key=lambda x: x[0])

        for pos, fields in parsed_lines:
            vcf_data[pos] = {
                'chrom': fields[0],
                'ref': fields[3],
                'alt': fields[4],
                'qual': fields[5],
                'genotype': fields[9].split(':')[0] if len(fields) > 9 else '0/1'
            }
        return vcf_data

    def _parse_fragment_reads_optimized(self) -> List[Dict]:
        reads_data = []

        with open(self.fragment_reads_file, 'r') as f:
            lines = f.readlines()

        for line_num, line in enumerate(lines):
            parts = line.strip().split()
            if not parts:
                continue

            fragment_id = parts[1]
            n_blocks = int(parts[0])
            blocks = parts[2:2 + 2 * n_blocks]
            quality_str = parts[-1] if len(parts) > 2 + 2 * n_blocks else ''

            fragment_positions = []
            fragment_alleles = []
            fragment_qualities = []

            for i in range(n_blocks):
                start_pos_idx = int(blocks[2 * i]) - 1
                allele_str = blocks[2 * i + 1]

                for j, allele in enumerate(allele_str):
                    if allele in ['0', '1']:
                        pos_idx = start_pos_idx + j
                        actual_pos = self.idx_to_pos.get(pos_idx)

                        if actual_pos:
                            fragment_positions.append(actual_pos)
                            fragment_alleles.append(int(allele))
                            fragment_qualities.append(
                                ord(quality_str[j]) - 33 if j < len(quality_str) else 20
                            )

            if fragment_positions:
                reads_data.append({
                    'fragment_id': fragment_id,
                    'positions': np.array(fragment_positions, dtype=np.int32),
                    'alleles': np.array(fragment_alleles, dtype=np.int8),
                    'qualities': np.array(fragment_qualities, dtype=np.int8),
                    'line_num': line_num
                })

        return reads_data

    def _read_phased_vcf_optimized(self) -> Dict:
        phasing_result = OrderedDict()

        with open(self.phased_vcf_file, 'r') as f:
            lines = [line for line in f if not line.startswith('#')]

        parsed_lines = []
        for line in lines:
            fields = line.strip().split('\t')
            pos = int(fields[1])
            parsed_lines.append((pos, fields))

        parsed_lines.sort(key=lambda x: x[0])

        for pos, fields in parsed_lines:
            format_fields = fields[8].split(':')
            sample_values = fields[9].split(':')

            format_dict = {field: idx for idx, field in enumerate(format_fields)}

            if 'GT' in format_dict:
                gt_idx = format_dict['GT']
                gt = sample_values[gt_idx]

                if '|' in gt:
                    alleles = gt.split('|')
                    ps_idx = format_dict.get('PS', -1)
                    phase_set = int(sample_values[ps_idx]) if ps_idx >= 0 else 0

                    phasing_result[pos] = {
                        'hap1': int(alleles[0]),
                        'hap2': int(alleles[1]),
                        'phase_set': phase_set,
                        'original_gt': gt
                    }

        return phasing_result

    def _preprocess_reads_data(self):
        self.position_to_reads = defaultdict(list)
        for read_idx, read in enumerate(self.reads_data):
            for pos in read['positions']:
                self.position_to_reads[int(pos)].append(read_idx)

        for pos in self.position_to_reads:
            self.position_to_reads[pos].sort()

        self.read_pairs = defaultdict(list)
        for read_idx, read in enumerate(self.reads_data):
            positions = read['positions']
            for i in range(len(positions) - 1):
                pos1, pos2 = int(positions[i]), int(positions[i + 1])
                if read_idx not in self.read_pairs[(pos1, pos2)]:
                    self.read_pairs[(pos1, pos2)].append(read_idx)

        for key in self.read_pairs:
            self.read_pairs[key].sort()

    def _initialize_position_stats(self):
        for pos in sorted(self.phasing_result.keys()):
            self.position_stats[pos] = {
                'support_0': 0,
                'support_1': 0,
                'quality_0': [],
                'quality_1': [],
                'reads': [],
                'conflicts': 0
            }

    def calculate_read_support_optimized(self):
        for pos in sorted(self.position_to_reads.keys()):
            read_indices = self.position_to_reads[pos]
            if pos not in self.phasing_result:
                continue

            stats = self.position_stats[pos]

            for read_idx in sorted(read_indices):
                read = self.reads_data[read_idx]
                pos_idx = np.where(read['positions'] == pos)[0]

                if len(pos_idx) > 0:
                    idx = pos_idx[0]
                    allele = read['alleles'][idx]
                    quality = read['qualities'][idx]

                    if allele == 0:
                        stats['support_0'] += 1
                        stats['quality_0'].append(quality)
                    else:
                        stats['support_1'] += 1
                        stats['quality_1'].append(quality)

                    if read['fragment_id'] not in stats['reads']:
                        stats['reads'].append(read['fragment_id'])

    @staticmethod
    @jit(nopython=True)
    def _compute_phase_support(allele1, allele2, phase1_hap1, phase2_hap1, phase2_hap2):
        if phase1_hap1 == allele1:
            expected_allele2 = phase2_hap1
        else:
            expected_allele2 = phase2_hap2

        return allele2 == expected_allele2

    def detect_phase_switches_optimized(self) -> List[Dict]:
        phase_switches = []

        blocks = defaultdict(list)
        for pos in sorted(self.phasing_result.keys()):
            phase_info = self.phasing_result[pos]
            blocks[phase_info['phase_set']].append(pos)

        for block_id in sorted(blocks.keys()):
            positions = sorted(blocks[block_id])

            for i in range(len(positions) - 1):
                pos1, pos2 = positions[i], positions[i + 1]

                same_phase_support = 0
                switch_phase_support = 0

                connecting_reads = self.read_pairs.get((pos1, pos2), [])

                for read_idx in sorted(connecting_reads):
                    read = self.reads_data[read_idx]

                    idx1 = np.where(read['positions'] == pos1)[0]
                    idx2 = np.where(read['positions'] == pos2)[0]

                    if len(idx1) > 0 and len(idx2) > 0:
                        allele1 = read['alleles'][idx1[0]]
                        allele2 = read['alleles'][idx2[0]]

                        phase1 = self.phasing_result[pos1]
                        phase2 = self.phasing_result[pos2]

                        if self._compute_phase_support(
                                allele1, allele2,
                                phase1['hap1'], phase2['hap1'], phase2['hap2']
                        ):
                            same_phase_support += 1
                        else:
                            switch_phase_support += 1

                if switch_phase_support > same_phase_support * 1.5:
                    total_support = same_phase_support + switch_phase_support
                    if total_support > 0:
                        phase_switches.append({
                            'position': pos2,
                            'same_support': same_phase_support,
                            'switch_support': switch_phase_support,
                            'confidence': switch_phase_support / (total_support + 0.01)
                        })

        return phase_switches

    def correct_phase_switches(self, phase_switches: List[Dict]) -> List[int]:
        sorted_switches = sorted(phase_switches,
                                 key=lambda x: (x['position'], -x['confidence']))

        high_confidence_switches = [s for s in sorted_switches if s['confidence'] > 0.7]
        corrected_positions = []

        for switch in high_confidence_switches:
            pos = switch['position']
            if pos in self.phasing_result:
                phase_info = self.phasing_result[pos]
                phase_info['hap1'], phase_info['hap2'] = phase_info['hap2'], phase_info['hap1']
                corrected_positions.append(pos)

        return sorted(corrected_positions)

    def calculate_phasing_confidence_vectorized(self) -> Dict[int, float]:
        confidence_scores = OrderedDict()

        positions = sorted(list(self.phasing_result.keys()))
        confidences = np.zeros(len(positions))

        for i, pos in enumerate(positions):
            if pos not in self.position_stats:
                confidences[i] = 0.5
                continue

            stats = self.position_stats[pos]
            total_support = stats['support_0'] + stats['support_1']

            if total_support == 0:
                confidences[i] = 0.5
                continue

            qual_0 = np.array(sorted(stats['quality_0'])) if stats['quality_0'] else np.array([0])
            qual_1 = np.array(sorted(stats['quality_1'])) if stats['quality_1'] else np.array([0])

            avg_qual_0 = np.mean(qual_0)
            avg_qual_1 = np.mean(qual_1)

            support_ratio = max(stats['support_0'], stats['support_1']) / total_support
            quality_factor = (avg_qual_0 + avg_qual_1) / 80

            confidences[i] = min(0.7 * support_ratio + 0.3 * quality_factor, 1.0)

        for i, pos in enumerate(positions):
            confidence_scores[pos] = confidences[i]

        return confidence_scores

    def merge_phase_blocks_optimized(self) -> List[Tuple[int, int]]:
        blocks = defaultdict(list)
        for pos in sorted(self.phasing_result.keys()):
            phase_info = self.phasing_result[pos]
            blocks[phase_info['phase_set']].append(pos)

        sorted_blocks = sorted(blocks.items(), key=lambda x: (min(x[1]), x[0]))
        merged_blocks = []

        block_connections = OrderedDict()
        for i in range(len(sorted_blocks) - 1):
            block1_id, block1_positions = sorted_blocks[i]
            block2_id, block2_positions = sorted_blocks[i + 1]

            block1_set = set(block1_positions)
            block2_set = set(block2_positions)

            connecting_reads = []
            for read_idx, read in enumerate(self.reads_data):
                positions_set = set(read['positions'].tolist())
                if positions_set & block1_set and positions_set & block2_set:
                    connecting_reads.append(read)

                if len(connecting_reads) >= 10:
                    break

            block_connections[(block1_id, block2_id)] = connecting_reads

        for (block1_id, block2_id), connecting_reads in block_connections.items():
            if len(connecting_reads) >= 3:
                consistent_count = len(connecting_reads)

                if consistent_count >= 3:
                    merged_blocks.append((block1_id, block2_id))

                    block2_positions = sorted([pos for pos, info in self.phasing_result.items()
                                               if info['phase_set'] == block2_id])
                    for pos in block2_positions:
                        self.phasing_result[pos]['phase_set'] = block1_id

        return merged_blocks

    def filter_low_confidence_positions(self, confidence_scores: Dict[int, float],
                                        threshold: float = 0.3) -> List[int]:
        filtered_positions = []

        for pos in sorted(confidence_scores.keys()):
            if confidence_scores[pos] < threshold:
                filtered_positions.append(pos)

        return filtered_positions

    def write_improved_vcf_optimized(self, output_file: str):
        with open(self.phased_vcf_file, 'r') as f:
            lines = f.readlines()

        header_lines = []
        data_start_idx = 0

        for i, line in enumerate(lines):
            if line.startswith('#'):
                header_lines.append(line.rstrip())
            else:
                data_start_idx = i
                break

        processing_header = '##phasing_post_processing=True'
        if processing_header not in header_lines:
            for i in range(len(header_lines) - 1, -1, -1):
                if header_lines[i].startswith('##'):
                    header_lines.insert(i + 1, processing_header)
                    break

        with open(output_file, 'w') as out_f:
            out_f.write('\n'.join(header_lines) + '\n')

            output_lines = []
            for line in lines[data_start_idx:]:
                fields = line.strip().split('\t')
                pos = int(fields[1])

                if pos in self.phasing_result:
                    format_fields = fields[8].split(':')
                    sample_values = fields[9].split(':')

                    format_dict = {field: idx for idx, field in enumerate(format_fields)}

                    if 'GT' in format_dict:
                        gt_idx = format_dict['GT']
                        phase_info = self.phasing_result[pos]
                        sample_values[gt_idx] = f"{phase_info['hap1']}|{phase_info['hap2']}"

                        if 'PS' in format_dict:
                            ps_idx = format_dict['PS']
                            sample_values[ps_idx] = str(phase_info['phase_set'])

                    fields[9] = ':'.join(sample_values)
                    output_lines.append('\t'.join(fields))
                else:
                    output_lines.append(line.rstrip())

            out_f.write('\n'.join(output_lines) + '\n')

    def generate_statistics_report(self, output_dir: str):
        report_file = os.path.join(output_dir, 'post_processing_report.txt')

        blocks = defaultdict(list)
        for pos in sorted(self.phasing_result.keys()):
            phase_info = self.phasing_result[pos]
            blocks[phase_info['phase_set']].append(pos)

        block_sizes = sorted([len(b) for b in blocks.values()])
        confidence_scores = self.calculate_phasing_confidence_vectorized()
        confidence_array = np.array([confidence_scores[k] for k in sorted(confidence_scores.keys())])

        with open(report_file, 'w') as f:
            f.write("Phasing Post-Processing Report\n")
            f.write("=" * 60 + "\n\n")

            f.write("Basic Statistics:\n")
            f.write(f"Total phased positions: {len(self.phasing_result)}\n")
            f.write(f"Total reads: {len(self.reads_data)}\n")
            f.write(f"Number of phase blocks: {len(blocks)}\n")
            f.write(f"Average block size: {np.mean(block_sizes):.2f}\n")
            f.write(f"Largest block size: {np.max(block_sizes) if block_sizes else 0}\n")

            f.write(f"\nConfidence Statistics:\n")
            f.write(f"Average confidence: {np.mean(confidence_array):.3f}\n")
            f.write(f"Positions with confidence > 0.9: {np.sum(confidence_array > 0.9)}\n")
            f.write(f"Positions with confidence < 0.5: {np.sum(confidence_array < 0.5)}\n")

            f.write("\n" + "=" * 60 + "\n")
            f.write("Post-processing completed successfully.\n")

    def run_post_processing(self) -> Dict:
        print("Starting post-processing...")

        print("  1. Calculating read support...")
        self.calculate_read_support_optimized()

        print("  2. Detecting phase switches...")
        phase_switches = self.detect_phase_switches_optimized()

        print("  3. Correcting phase switches...")
        corrected_positions = self.correct_phase_switches(phase_switches)

        print("  4. Calculating phasing confidence...")
        confidence_scores = self.calculate_phasing_confidence_vectorized()
        avg_confidence = np.mean(list(confidence_scores.values()))

        print("  5. Merging phase blocks...")
        merged_blocks = self.merge_phase_blocks_optimized()

        print("  6. Filtering low confidence positions...")
        filtered_positions = self.filter_low_confidence_positions(confidence_scores)

        print("Post-processing completed!")

        return {
            'phase_switches_detected': len(phase_switches),
            'positions_corrected': len(corrected_positions),
            'average_confidence': float(avg_confidence),
            'blocks_merged': len(merged_blocks),
            'low_confidence_positions': len(filtered_positions)
        }


def apply_phasing_post_processing_optimized(vcf_file, fragment_reads_file, phased_vcf_file,
                                            matrix_data, pos_map, output_dir):
    processor = PhasingPostProcessorOptimized(
        vcf_file,
        fragment_reads_file,
        phased_vcf_file,
        matrix_data,
        pos_map
    )

    stats = processor.run_post_processing()

    improved_vcf_file = os.path.join(output_dir, 'phased_improved.vcf')
    processor.write_improved_vcf_optimized(improved_vcf_file)

    processor.generate_statistics_report(output_dir)

    return stats


def apply_phasing_post_processing(vcf_file, fragment_reads_file, phased_vcf_file,
                                  matrix_data, pos_map, output_dir):
    return apply_phasing_post_processing_optimized(
        vcf_file, fragment_reads_file, phased_vcf_file,
        matrix_data, pos_map, output_dir
    )


max_cut_total_time = 0.0
update_weights_total_time = 0.0
update_haplotype_total_time = 0.0
post_processing_total_time = 0.0


def update_sparse_matrix_weights(G_csr, best_classification):
    """
    根据分类结果更新稀疏矩阵的权重（优化版本）。

    参数:
    - G_csr: CSR格式的稀疏矩阵（会被直接修改）
    - best_classification: 分类结果

    返回:
    - modified_count: 修改的边数
    """
    global update_weights_total_time
    start_time = time.time()

    # 转换为COO格式以便修改
    G_coo = G_csr.tocoo()

    # 获取分类结果
    class_row = best_classification[G_coo.row]
    class_col = best_classification[G_coo.col]

    # 找出跨集合的边
    cross_edges = class_row != class_col

    # 反转跨集合边的权重
    G_coo.data[cross_edges] = -G_coo.data[cross_edges]

    modified_count = np.sum(cross_edges) // 2  # 除以2因为是无向图

    # 转换回CSR格式
    G_modified = G_coo.tocsr()

    update_weights_total_time += time.time() - start_time
    return G_modified, modified_count


def get_smaller_subset_vectorized(classification):
    """
    使用向量化操作获取较小的集合。

    参数:
    - classification: 分类结果数组

    返回:
    - smaller_indices: 较小集合的索引数组
    """
    subset1_mask = classification == 1
    subset1_count = np.sum(subset1_mask)
    subset2_count = len(classification) - subset1_count

    if subset1_count <= subset2_count:
        return np.where(subset1_mask)[0]
    else:
        return np.where(~subset1_mask)[0]


def update_haplotype_for_positions(initial_haplotype, position_counts, positions):
    """
    根据计数结果更新特定位置的单倍型。
    返回phasing信息而不是完整的haplotype字典。
    """
    global update_haplotype_total_time
    start_time = time.time()

    # 创建位置到索引的映射
    pos_to_idx = {pos: idx for idx, pos in enumerate(initial_haplotype['positions'])}

    # 存储phasing结果
    phasing_result = {}

    for pos in positions:
        if pos in pos_to_idx:
            idx = pos_to_idx[pos]

            # 获取原始序列值
            seq1_val = initial_haplotype['sequence1'][idx]
            seq2_val = initial_haplotype['sequence2'][idx]

            # 如果该位置的计数是奇数，交换seq1和seq2
            if position_counts.get(pos, 0) % 2 == 1:
                phasing_result[pos] = (seq2_val, seq1_val)
            else:
                phasing_result[pos] = (seq1_val, seq2_val)

    update_haplotype_total_time += time.time() - start_time
    return phasing_result


def process_blocks(components_data, initial_haplotype, output_dir, vcf_file,
                   fragment_reads_file=None, matrix_data=None, pos_map=None,
                   enable_post_processing=True, *, solver_options):
    """
    处理连通分量，使用优化的数据结构，并生成phased VCF。
    增加后处理功能以提高准确率。

    参数:
    - components_data: 组件数据列表，每项包含 (nodes, edges) 元组
    - initial_haplotype: 初始单倍型数据
    - output_dir: 输出目录
    - vcf_file: 原始VCF文件路径
    - fragment_reads_file: extractHAIRS文件路径（用于后处理）
    - matrix_data: 稀疏矩阵数据（用于后处理）
    - pos_map: 位置映射（用于后处理）
    - enable_post_processing: 是否启用后处理（默认True）
    """
    from .solver import solve_partition

    global max_cut_total_time, post_processing_total_time

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # GPU设备设置
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device} 进行最大割计算")

    # 初始化总计数字典
    total_position_counts = defaultdict(int)

    # 存储所有block的phasing结果
    all_phasing_results = []

    # 处理每个连通分量
    for block_idx, (nodes, edges) in enumerate(components_data):
        print(f"\n处理连通分量 {block_idx + 1}/{len(components_data)}")

        # 获取当前block的所有位置（节点）
        block_positions = list(nodes)
        # 获取当前block的节点数量
        node_count = len(block_positions)
        print(f"  当前连通分量包含 {node_count} 个节点")

        # 该block的phase set ID（使用block中最小的位置）
        phase_set = min(block_positions)

        # 初始化当前block的计数
        block_counts = defaultdict(int)

        # 检查是否是孤立节点
        if len(block_positions) == 1 and not edges:
            print(f"  连通分量 {block_idx + 1} 是孤立节点，跳过BSB处理")
        else:
            # 初始转换为稀疏矩阵
            G_csr, node_map = edges_to_sparse_matrix(edges, block_positions)
            reverse_node_map = {idx: node for node, idx in node_map.items()}

            converged = False
            iteration = 0
            max_iterations = 10  # 设置最大迭代次数为10

            # 计数器：跟踪连续负割值的次数
            consecutive_negative_cuts = 0

            n_iter = 500 if node_count < 5000 else 1000
            sample_size = solver_options['batch_size']

            # 修改循环条件，增加最大迭代次数限制
            while not converged and iteration < max_iterations:
                iteration += 1
                print(f"  迭代 {iteration}/{max_iterations}")

                # 运行GPU版本的最大割算法
                start_time = time.time()

                # 将scipy稀疏矩阵转换为PyTorch稀疏张量并移至GPU
                if G_csr.nnz == 0:
                    print(f"  连通分量 {block_idx + 1} 没有有效的边，跳过处理")
                    converged = True
                    continue

                max_cut_value, best_classification, _ = solve_partition(
                    G_csr, n_iter, sample_size, device, solver_options,
                    block_index=block_idx + 1, outer_round=iteration,
                    node_order=block_positions)

                # 统计1和-1的数量
                count_1 = np.sum(best_classification == 1)
                count_neg1 = np.sum(best_classification == -1)

                max_cut_total_time += time.time() - start_time

                print(f"    最大割值: {max_cut_value}")
                print(f"    分类结果计数: 1={count_1}, -1={count_neg1}")

                if count_1 == 0 or count_neg1 == 0:
                    print(f"  节点分类已收敛, 连通分量 {block_idx + 1} 已收敛")
                    converged = True
                elif max_cut_value < 0:
                    # 割值<0，增加连续计数
                    consecutive_negative_cuts += 1
                    print(f"  割值<0, 连续负割值次数: {consecutive_negative_cuts}/3")

                    # 连续三次负割值则判定收敛
                    if consecutive_negative_cuts >= 3:
                        print(f"  连续三次割值<0，判定为收敛")
                        converged = True
                else:
                    # 割值>=0，重置连续负割值计数器
                    if consecutive_negative_cuts > 0:
                        print(f"  割值>=0，重置连续负割值计数器")
                        consecutive_negative_cuts = 0

                    # 在CPU上更新稀疏矩阵权重
                    G_csr, modified_count = update_sparse_matrix_weights(G_csr, best_classification)
                    print(f"    已反转 {modified_count} 条跨集合边的权重")

                    # 获取较小集合的索引
                    smaller_indices = get_smaller_subset_vectorized(best_classification)

                    # 更新计数
                    for idx in smaller_indices:
                        node = reverse_node_map[idx]
                        block_counts[node] += 1

                    print(f"    较小集合包含 {len(smaller_indices)} 个节点")

            # 检查是否因为达到最大迭代次数而退出循环
            if iteration >= max_iterations and not converged:
                print(f"  已达到最大迭代次数 {max_iterations}，停止迭代")

        # 更新总计数
        for pos, count in block_counts.items():
            total_position_counts[pos] += count

        # 基于当前的累积计数获取当前block的phasing信息
        block_phasing = update_haplotype_for_positions(
            initial_haplotype,
            total_position_counts,
            block_positions
        )

        # 保存phasing结果
        all_phasing_results.append({
            'block_idx': block_idx,
            'phase_set': phase_set,
            'positions': block_positions,
            'phasing': block_phasing
        })

        print(f"  Block {block_idx + 1} phasing完成，phase set: {phase_set}")

    print("\n所有连通分量处理完成。")

    # 生成初始phased VCF文件
    initial_output_vcf_path = os.path.join(output_dir, 'phased_initial.vcf')
    save_phased_vcf(vcf_file, all_phasing_results, initial_output_vcf_path)
    print(f"\n初始Phased VCF文件已保存到: {initial_output_vcf_path}")

    # 应用HapCUT2后处理（如果启用）
    if enable_post_processing and fragment_reads_file and matrix_data and pos_map:
        print("\n" + "=" * 60)
        print("应用HapCUT2后处理以提高准确率...")
        print("=" * 60)

        post_start_time = time.time()

        try:
            # 调用后处理函数
            post_stats = apply_phasing_post_processing(
                vcf_file,
                fragment_reads_file,
                initial_output_vcf_path,
                matrix_data,
                pos_map,
                output_dir
            )

            post_processing_total_time = time.time() - post_start_time

            # 将最终改进的VCF文件复制为主输出文件
            improved_vcf_path = os.path.join(output_dir, 'phased_improved.vcf')
            final_vcf_path = os.path.join(output_dir, 'phased.vcf')

            if os.path.exists(improved_vcf_path):
                import shutil
                shutil.copy2(improved_vcf_path, final_vcf_path)
                print(f"\n最终Phased VCF文件已保存到: {final_vcf_path}")

                # 打印后处理统计
                print("\n后处理统计:")
                print(f"  - 检测到的相位切换: {post_stats['phase_switches_detected']}")
                print(f"  - 修正的位点数: {post_stats['positions_corrected']}")
                print(f"  - 平均置信度: {post_stats['average_confidence']:.3f}")
                print(f"  - 合并的blocks: {post_stats['blocks_merged']}")
                print(f"  - 低置信度位点: {post_stats['low_confidence_positions']}")

        except Exception as e:
            print(f"\n警告: 后处理过程出错: {str(e)}")
            print("使用初始phasing结果作为最终输出")

            # 如果后处理失败，使用初始结果
            import shutil
            final_vcf_path = os.path.join(output_dir, 'phased.vcf')
            shutil.copy2(initial_output_vcf_path, final_vcf_path)
    else:
        # 如果不进行后处理，直接使用初始结果
        import shutil
        final_vcf_path = os.path.join(output_dir, 'phased.vcf')
        shutil.copy2(initial_output_vcf_path, final_vcf_path)
        print(f"\nPhased VCF文件已保存到: {final_vcf_path}")

    # 打印各部分耗时
    print("\n===== 性能统计 =====")
    print(f"求解最大割总耗时: {max_cut_total_time:.4f} 秒")
    print(f"更新图权重总耗时: {update_weights_total_time:.4f} 秒")
    print(f"更新单倍型总耗时: {update_haplotype_total_time:.4f} 秒")
    if post_processing_total_time > 0:
        print(f"HapCUT2后处理总耗时: {post_processing_total_time:.4f} 秒")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--tau-rule", type=Path)
    parser.add_argument("vcf", type=Path)
    parser.add_argument("fragments", type=Path)
    args = parser.parse_args()
    output = args.vcf.resolve().parent
    phased = output / "phasing_output"
    if phased.exists():
        parser.error(f"Phasing output already exists: {phased}")
    if args.backend == "gpu":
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
    from .solver import resolve_options

    warnings.filterwarnings('ignore')
    np.random.seed(42)
    options = resolve_options(batch_size=args.batch_size, seed=args.seed,
                              journal=output / "solver.jsonl", tau_rule=args.tau_rule)
    process_blocks(components, initial, str(phased), str(args.vcf),
                   fragment_reads_file=str(args.fragments), matrix_data=matrix,
                   pos_map=positions, solver_options=options)
    durations["Process blocks"] = time.perf_counter() - start
    (output / "stage_times.json").write_text(json.dumps(durations, indent=2) + "\n", encoding="utf-8")
    with (output / "run_time.txt").open("w", encoding="utf-8") as stream:
        stream.write("Solver: PLbSB (iterative)\n")
        for stage, seconds in durations.items():
            stream.write(f"{stage}: {seconds:.6f} s\n")


if __name__ == "__main__":
    main()
