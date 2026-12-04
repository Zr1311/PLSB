"""QHap graph conversion and VCF helpers, unchanged from the original fast implementation."""
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix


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


