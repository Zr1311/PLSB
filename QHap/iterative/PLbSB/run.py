#!/usr/bin/env python3
"""Run SNP-based QHap-fast from an aligned BAM and a heterozygous SNP VCF."""

import argparse
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

METHOD_DIR = Path(__file__).resolve().parent
QHAP = METHOD_DIR.parents[1]
DATA = QHAP.parent / "data" / "chr22"
WORKFLOWS = ("iterative", "singlepass")
SOLVERS = ("bSB", "PLbSB")
COMPARISONS = {"iterative": ("01_original_workflow", "a_original_workflow"),
               "singlepass": ("02_native_singlepass", "b_singlepass_prefix_refinement")}


def run_one(args, workflow, solver, output):
    source = QHAP / workflow / solver
    output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED=str(args.seed),
               CUBLAS_WORKSPACE_CONFIG=":4096:8")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(QHAP.parent), env.get("PYTHONPATH"))))
    if args.backend == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""

    commands = []
    timings = {}

    def run_stage(stage, argv):
        command = [sys.executable, "-B", *map(str, argv)]
        commands.append({"stage": stage, "command": command})
        (output / "commands.json").write_text(json.dumps(commands, indent=2) + "\n", encoding="utf-8")
        log = output / (stage + ".log")
        start = time.perf_counter()
        with log.open("wb") as stream:
            proc = subprocess.run(command, cwd=output, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise SystemExit(f"{stage} failed (exit {proc.returncode}). See {log}")
        timings[stage + "_wall_seconds"] = time.perf_counter() - start

    vcf = output / "input.vcf"
    if args.vcf.suffix == ".gz":
        with gzip.open(args.vcf, "rb") as source, vcf.open("wb") as target:
            shutil.copyfileobj(source, target)
    else:
        shutil.copy2(args.vcf, vcf)

    fragments = args.fragments
    if fragments is None:
        fragments = output / "fragments.txt"
        extract = [source / "extractHAIRS.py", "--bam", *args.bam, "--vcf", vcf,
                   "--out", fragments, "--threads", args.threads]
        if args.ref:
            extract += ["--ref", args.ref]
        if args.region:
            extract += ["--region", args.region]
        run_stage("extraction", extract)

    phase = ["-m", f"QHap.{workflow}.{solver}.phase", "--seed", args.seed,
             "--batch-size", args.batch_size, "--backend", args.backend]
    if args.prepare_only:
        phase.append("--prepare-only")
    if args.tau_rule:
        phase += ["--tau-rule", args.tau_rule]
    run_stage("phasing", [*phase, vcf, fragments])

    record = dict(method=solver, workflow="original" if workflow == "iterative" else "singlepass",
                  seed=args.seed, batch_size=args.batch_size, input_vcf=str(args.vcf), fragments=str(fragments),
                  graph_builder="complete-fragment-canonical", gpu_sparse_product="fixed-row-reduction-float32")
    if workflow == "iterative":
        solves = [json.loads(line) for line in (output / "solver.jsonl").read_text().splitlines()]
        record.update(solver_calls=len(solves), solver_seconds=sum(r["solve_seconds"] for r in solves))
    elif not args.prepare_only:
        result = json.loads((output / "phasing_output/complete.json").read_text())
        record.update({k: result[k] for k in ("solver_seconds", "pilot_seconds", "refinement_seconds",
                                               "total_prefix_moves")})
    if args.truth and not args.prepare_only:
        evaluation = output / "evaluation.json"
        run_stage("evaluation", [source / "evaluate.py", "--phased", output / "phasing_output/phased.vcf",
                                 "--truth", args.truth, "--chrom", args.chrom, "--truth-gt-mode", "gt",
                                 "--output", evaluation])
        metrics = json.loads(evaluation.read_text())
        he, se = metrics["hamming_error"], metrics["switch_error_n_minus_one"]
        record.update(HE_errors=he["errors"], HE_percent=he["percent"],
                      SE_errors=se["errors"], SE_percent=se["percent"])
    record.update(timings)
    if "extraction_wall_seconds" in timings:
        record["end_to_end_wall_seconds"] = timings["extraction_wall_seconds"] + timings["phasing_wall_seconds"]
    (output / "result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{workflow} / {solver}: {output}", flush=True)


def main():
    workflow, solver = METHOD_DIR.parent.name, METHOD_DIR.name
    parser = argparse.ArgumentParser(description=f"Run the {workflow} SNP-based QHap workflow with {solver}.")
    comparison = parser.add_argument_group("running more than one method")
    comparison.add_argument("--all", action="store_true", help="Run all four workflow/solver combinations.")
    comparison.add_argument("--workflow", choices=WORKFLOWS, help="Select a workflow for comparison.")
    comparison.add_argument("--solver", choices=SOLVERS, help="Select a solver for comparison.")
    parser.add_argument("--output", type=Path, help="New directory for this run or set of runs.")
    parser.add_argument("--vcf", type=Path, help="Input VCF (.vcf or .vcf.gz).")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--bam", type=Path, nargs="+", help="One or more indexed input BAM files.")
    inputs.add_argument("--fragments", type=Path, help="Read an existing QHap fragment file.")
    parser.add_argument("--truth", type=Path, help="Optional phased truth VCF for scoring.")
    parser.add_argument("--ref", type=Path, help="Reference FASTA for fragment extraction.")
    parser.add_argument("--region", help="Optional BAM extraction region.")
    parser.add_argument("--chrom", default="chr22", help="Chromosome to evaluate.")
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8, help="BAM extraction workers.")
    parser.add_argument("--backend", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--repeats", type=int, help="Executions per combination (one for a single pair, two for a comparison).")
    parser.add_argument("--prepare-only", action="store_true", help="Build component graphs in single-pass mode.")
    parser.add_argument("--tau-rule", type=Path, help="Optional fixed lead-time configuration for iterative PLbSB.")
    parser.add_argument("--check", action="store_true", help="Check that the selected inputs exist and exit.")
    args = parser.parse_args()
    if args.all and (args.workflow or args.solver):
        parser.error("Use --all or select a workflow or solver")
    if not (args.all or args.workflow or args.solver):
        args.workflow, args.solver = workflow, solver
    if not args.check and args.output is None:
        parser.error("--output is required")
    if args.prepare_only and args.workflow != "singlepass":
        parser.error("--prepare-only requires --workflow singlepass")
    if args.tau_rule and (args.workflow, args.solver) != ("iterative", "PLbSB"):
        parser.error("--tau-rule requires --workflow iterative --solver PLbSB")
    if args.fragments and (args.ref or args.region):
        parser.error("--ref and --region apply only to BAM extraction")
    if args.repeats is None:
        args.repeats = 1 if args.workflow and args.solver else 2
    if args.seed < 0 or min(args.repeats, args.batch_size, args.threads) < 1:
        parser.error("Use a nonnegative seed and positive repeats, batch size and thread count")
    if not any((args.vcf, args.bam, args.fragments, args.truth)):
        args.truth = DATA / "chr22.phased_snps.vcf.gz"
    args.vcf = args.vcf or DATA / "chr22.input.vcf"
    if not args.fragments:
        args.bam = [p.resolve() for p in (args.bam or [DATA / "chr22.bam"])]
    for key in ("vcf", "fragments", "truth", "ref", "tau_rule"):
        path = getattr(args, key)
        if path:
            setattr(args, key, path.resolve())
    for path in (args.vcf, args.fragments, args.truth, args.ref, args.tau_rule, *(args.bam or [])):
        if path and not path.is_file():
            parser.error(f"Missing input: {path}")
    if args.check:
        print("Inputs found.")
        return

    output = args.output.resolve()
    pairs = list(itertools.product([args.workflow] if args.workflow else WORKFLOWS,
                                   [args.solver] if args.solver else SOLVERS))
    if len(pairs) == 1 and args.repeats == 1:
        run_one(args, *pairs[0], output)
        return

    output.mkdir(parents=True, exist_ok=False)
    index = dict(status="complete", seed=args.seed, audits=[], methods=[],
                 timing="Wall time per execution at the supplied seed.",
                 end_to_end="Extraction plus complete phasing; evaluation excluded.")
    for workflow, solver in pairs:
        folder, comparison = COMPARISONS[workflow]
        runs = []
        hashes = set()
        for repeat in range(1, args.repeats + 1):
            path = output / folder / solver / f"repeat_{repeat}"
            run_one(args, workflow, solver, path)
            runs.append(path.relative_to(output).as_posix())
            if not args.prepare_only:
                with (path / "phasing_output/phased.vcf").open("rb") as stream:
                    hashes.add(hashlib.file_digest(stream, "sha256").hexdigest())
        if len(hashes) > 1:
            raise RuntimeError(f"Repeat VCFs differ for {workflow} / {solver}")
        entry = dict(workflow=workflow, method=solver, comparison=comparison, code_dir=str(QHAP / workflow / solver),
                     runs=runs, vcf_sha256=next(iter(hashes), None))
        if workflow == "singlepass":
            index.setdefault("graph_source", runs[0] + "/phasing_output/graphs")
            if args.truth and not args.prepare_only:
                initial = output / runs[0] / "phasing_output/phased_initial.vcf"
                evaluation = output / "initial_evaluations" / f"{solver}.json"
                subprocess.run([sys.executable, "-B", str(QHAP / workflow / solver / "evaluate.py"), "--phased", str(initial),
                                "--truth", str(args.truth), "--chrom", args.chrom, "--truth-gt-mode", "gt",
                                "--output", str(evaluation)], check=True)
                entry["initial_evaluation"] = evaluation.relative_to(output).as_posix()
        index["methods"].append(entry)
    (output / "published_runs.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
