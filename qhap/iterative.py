"""Iterative graph partitioning and fragment-based correction, adapted from QHap."""
from collections import defaultdict
import os
import time

import numpy as np
import torch

from .iterative_solver import solve_partition
from .phasing_io import edges_to_sparse_matrix, save_phased_vcf
from .phasing_post_processing import apply_phasing_post_processing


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
