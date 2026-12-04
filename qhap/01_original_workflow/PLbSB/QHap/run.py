#!/usr/bin/env python3
"""Run this QHap implementation from VCF and fragments, or extract from BAM first."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
METHOD = 'PLbSB'
WORKFLOW = 'original'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vcf', type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--fragments', type=Path)
    inputs.add_argument('--bam', type=Path, nargs='+')
    parser.add_argument('--ref', type=Path)
    parser.add_argument('--region')
    parser.add_argument('--threads', type=int, default=8, help='Fragment extraction workers.')
    parser.add_argument('--output', type=Path, help='A new output directory.')
    parser.add_argument('--seed', type=int, default=666)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--tau-rule', type=Path, default=ROOT/'SNP-based/tau_rule.json')
    parser.add_argument('--truth', type=Path, help='Optional evaluation input, read only after phasing.')
    parser.add_argument('--chrom', default='chr22')
    parser.add_argument('--backend', choices=['auto', 'cpu', 'gpu'], default='auto')
    parser.add_argument('--prepare-only', action='store_true', help='Single-pass workflow: build graphs without solving.')
    parser.add_argument('--check', action='store_true', help='Check this standalone source tree and supplied input paths.')
    args = parser.parse_args()
    if args.seed < 0 or args.batch_size < 1 or args.threads < 1:
        parser.error('seed must be nonnegative; batch size and threads must be positive')
    if WORKFLOW == 'original' and args.prepare_only:
        parser.error('--prepare-only is available for the single-pass workflow')
    if WORKFLOW == 'original' and args.backend != 'auto':
        parser.error('The original workflow selects CUDA when available; use --backend auto')
    required = ['extractHAIRS.py', 'metrics/evaluate.py', 'requirements.txt',
                'SNP-based/index_quantum_maxcut_phasing_n_return.py',
                'SNP-based/get_init_matrix.py', 'SNP-based/init_haplotype.py',
                'SNP-based/get_matrix.py', 'SNP-based/get_Snps_Map_n_block.py',
                'SNP-based/BSB_get_haplotype_fast.py',
                'SNP-based/coupling_product.py', 'SNP-based/ordered_spmm.py']
    if WORKFLOW == 'original':
        required += ['SNP-based/tabu_SB_gpu.py', 'SNP-based/plsb_backend.py',
                     'SNP-based/phasing_post_processing.py', 'SNP-based/merge_phasing_files.py']
        if METHOD == 'PLbSB':
            required += ['SNP-based/phase_leading_SB.py', 'SNP-based/tau_rule.py', 'SNP-based/tau_rule.json']
    else:
        required += ['SNP-based/phasing_io.py', 'SNP-based/prefix_refinement.py',
                     'SNP-based/' + ('SB.py' if METHOD == 'bSB' else 'PLSB.py')]
    for relative in required:
        if not (ROOT/relative).is_file():
            parser.error('Missing local source: ' + relative)
    for path in [args.vcf, args.fragments, args.ref, args.truth, *(args.bam or [])]:
        if path is not None and not path.is_file():
            parser.error('Input does not exist: ' + str(path))
    if args.check:
        print(json.dumps(dict(status='passed', method=METHOD, workflow=WORKFLOW,
                              local_source_files=len(required), independent_source_tree=True)))
        return
    if args.vcf is None or (args.fragments is None and not args.bam) or args.output is None:
        parser.error('--vcf, --fragments (or --bam), and --output are required')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED=str(args.seed),
               CUBLAS_WORKSPACE_CONFIG=':4096:8')
    commands, timing = [], {}

    def execute(stage, command):
        commands.append(dict(stage=stage, command=command))
        (output/'commands.json').write_text(json.dumps(commands, indent=2)+'\n', encoding='utf-8')
        started = time.perf_counter()
        with (output/(stage+'.log')).open('wb') as log:
            subprocess.run(command, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        timing[stage+'_wall_seconds'] = time.perf_counter()-started

    vcf = output/'input.vcf'
    if args.vcf.suffix == '.gz':
        with gzip.open(args.vcf, 'rb') as source, vcf.open('wb') as dest:
            shutil.copyfileobj(source, dest)
    else:
        shutil.copy2(args.vcf, vcf)
    fragments = args.fragments.resolve() if args.fragments is not None else output/'fragments.txt'
    if args.bam:
        command = [sys.executable, '-B', str(ROOT/'extractHAIRS.py'), '--bam',
                   *[str(path.resolve()) for path in args.bam], '--vcf', str(vcf),
                   '--out', str(fragments), '--threads', str(args.threads)]
        if args.ref is not None:
            command += ['--ref', str(args.ref.resolve())]
        if args.region:
            command += ['--region', args.region]
        execute('extraction', command)
    command = [sys.executable, '-B', str(ROOT/'SNP-based/index_quantum_maxcut_phasing_n_return.py'),
               '--fast', '--seed', str(args.seed), '--batch-size', str(args.batch_size)]
    if WORKFLOW == 'original':
        command += ['--fast-solver', METHOD.lower(), '--solver-journal', str(output/'solver.jsonl')]
        if METHOD == 'PLbSB':
            command += ['--tau-rule', str(args.tau_rule.resolve())]
    else:
        command += ['--backend', args.backend]
        if args.prepare_only:
            command += ['--prepare-only']
    command += [str(vcf), str(fragments)]
    execute('phasing', command)
    record = dict(method=METHOD, workflow=WORKFLOW, seed=args.seed, batch_size=args.batch_size,
                  input_vcf=str(args.vcf.resolve()), fragments=str(fragments),
                  reproducible=True, graph_builder='complete-fragment-canonical',
                  gpu_sparse_product='fixed-row-reduction-float32', **timing)
    if args.prepare_only:
        record['status'] = 'prepared'
    elif WORKFLOW == 'original':
        journal = [json.loads(line) for line in (output/'solver.jsonl').read_text().splitlines()]
        record.update(solver_calls=len(journal), solver_seconds=sum(row['solve_seconds'] for row in journal))
    else:
        complete = json.loads((output/'phasing_output/complete.json').read_text())
        record.update({key: complete[key] for key in ('solver_seconds', 'pilot_seconds', 'refinement_seconds', 'total_prefix_moves')})
    if args.truth is not None and not args.prepare_only:
        execute('evaluation', [sys.executable, '-B', str(ROOT/'metrics/evaluate.py'),
                '--phased', str(output/'phasing_output/phased.vcf'), '--truth', str(args.truth.resolve()),
                '--chrom', args.chrom, '--output', str(output/'evaluation.json')])
        evaluation = json.loads((output/'evaluation.json').read_text())
        he, se = evaluation['hamming_error'], evaluation['switch_error_n_minus_one']
        record.update(HE_errors=he['errors'], SE_errors=se['errors'], HE_percent=he['percent'], SE_percent=se['percent'])
    record.update(timing)
    if 'extraction_wall_seconds' in timing:
        record['end_to_end_wall_seconds'] = timing['extraction_wall_seconds'] + timing['phasing_wall_seconds']
    (output/'result.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(record))


if __name__ == '__main__':
    main()
