"""Run all four published SNP-based QHap pipelines from the included BAM."""
import argparse,subprocess,sys,json,hashlib
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, help='New output directory for the four workflows.')
    p.add_argument('--seed',type=int,default=666)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--check',action='store_true')
    a=p.parse_args();root=Path(__file__).resolve().parent
    if a.repeats < 1:p.error('--repeats must be positive')
    if not a.check:
        if a.output is None:
            p.error('--output is required for a run')
        a.output = a.output.resolve()
        a.output.mkdir(parents=True, exist_ok=False)
    for workflow in ['01_original_workflow','02_native_singlepass']:
        for method in ['bSB','PLbSB']:
            for repeat in range(1,1+(1 if a.check else a.repeats)):
                command=[sys.executable,'-B',str(root/workflow/method/'run.py'),'--seed',str(a.seed),'--batch-size','128','--threads',str(a.threads)]
                if a.check:command+=['--check']
                else:command+=['--output',str((a.output/workflow/method/f'repeat_{repeat}').resolve())]
                subprocess.run(command,check=True)

    if a.check:return
    # Build a result index after real executions; graph files are outputs only.
    index=dict(status='complete',seed=a.seed,audits=[],methods=[],
               graph_source='02_native_singlepass/bSB/repeat_1/phasing_output/graphs',
               timing='Mean over independent raw-BAM runs at the same seed.',
               end_to_end='Extraction plus complete phasing; evaluation excluded.')
    for workflow in ['01_original_workflow','02_native_singlepass']:
        for method in ['bSB','PLbSB']:
            runs=[f'{workflow}/{method}/repeat_{i}' for i in range(1,a.repeats+1)]
            hashes=[]
            for relative in runs:
                with (a.output/relative/'phasing_output/phased.vcf').open('rb') as stream:
                    hashes.append(hashlib.file_digest(stream,'sha256').hexdigest())
            if len(set(hashes))!=1:
                raise RuntimeError(f'Repeat VCFs differ: {workflow}/{method}')
            item=dict(method=method,comparison='a_original_workflow' if workflow.startswith('01') else 'b_singlepass_prefix_refinement',
                      code_dir=str(root/workflow/method),runs=runs,vcf_sha256=hashes[0])
            if workflow.startswith('02'):
                evaluation=a.output/'initial_evaluations'/f'{method}.json'
                evaluation.parent.mkdir(exist_ok=True)
                subprocess.run([sys.executable,'-B',str(root/workflow/method/'QHap/metrics/evaluate.py'),
                                '--phased',str(a.output/runs[0]/'phasing_output/phased_initial.vcf'),
                                '--truth',str(root.parent/'data/chr22/chr22.phased_snps.vcf.gz'),
                                '--truth-gt-mode','gt','--chrom','chr22','--output',str(evaluation)],check=True)
                item['initial_evaluation']=str(evaluation.relative_to(a.output))
            index['methods'].append(item)
    (a.output/'published_runs.json').write_text(json.dumps(index,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
