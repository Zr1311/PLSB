"""Run the complete QHap pipeline; explicit BAM input overrides saved fragments."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parents[2] / 'data' / 'chr22'


def has_option(arguments, option):
    return any(value == option or value.startswith(option+'=') for value in arguments)


if __name__ == '__main__':
    arguments = sys.argv[1:]
    defaults = []
    if not has_option(arguments, '--vcf'):
        defaults += ['--vcf', str(INPUT/'chr22.input.vcf')]
    if not any(has_option(arguments, name) for name in ['--bam', '--fragments']):
        defaults += ['--bam', str(INPUT/'chr22.bam')]
    if not has_option(arguments, '--truth') and not has_option(arguments, '--vcf'):
        defaults += ['--truth', str(INPUT/'chr22.phased_snps.vcf.gz')]
    command = [sys.executable, '-B', str(ROOT/'QHap/run.py'), *defaults, *arguments]
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    subprocess.run(command, env=env, check=True)
