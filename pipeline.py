import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ranx import Qrels, Run, evaluate

from dataset_slice import DEFAULT_DATASET_ID, ROOT, load_slice
from run_utils import parse_run_lines, read_run, write_run


DEFAULT_DOCUMENTS = 50
DEFAULT_BATCH_SIZE = 8
METRICS = ["ndcg@10", "mrr@10", "recall@100"]
STAGES = ("BM25", "MedCPT", "RRF", "Cross-encoder")


def run_stage(label, command, environment):
    print(f"\n== {label} ==", flush=True)
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def validate_run(run, query_ids, document_ids, expected_depth, stage):
    if set(run) != query_ids:
        raise ValueError(f"{stage} run query IDs do not match the dataset slice")
    for qid, rows in run.items():
        if len(rows) != expected_depth:
            raise ValueError(
                f"{stage} returned {len(rows)} results for {qid}; "
                f"expected {expected_depth}"
            )
        if [row["rank"] for row in rows] != list(range(1, expected_depth + 1)):
            raise ValueError(f"{stage} has invalid ranks for query {qid}")
        if any(row["doc_id"] not in document_ids for row in rows):
            raise ValueError(f"{stage} returned a document outside the slice")


def score_run(run, qrels):
    run_data = {
        qid: {row["doc_id"]: row["score"] for row in rows}
        for qid, rows in run.items()
    }
    scores = evaluate(
        Qrels.from_dict(qrels),
        Run.from_dict(run_data),
        METRICS,
        threads=1,
        make_comparable=True,
    )
    return {metric: float(score) for metric, score in scores.items()}


def render_report(
    dataset_id, manifest, runs, metrics, elapsed_seconds, rrf_k, stages=STAGES
):
    lines = [
        "PubLens small-corpus retrieval pipeline",
        "",
        "===== Metrics summary =====",
        "| Pipeline | nDCG@10 | MRR@10 | Recall@100 |",
        "| --- | ---: | ---: | ---: |",
    ]
    metric_names = (
        ("nDCG@10", "ndcg@10"),
        ("MRR@10", "mrr@10"),
        ("Recall@100", "recall@100"),
    )
    for stage in stages:
        values = [
            f"{metrics[stage][key]:.5f}"
            for _, key in metric_names
        ]
        lines.append(f"| {stage} | {' | '.join(values)} |")

    lines.extend(
        [
            "",
            "===== Run details =====",
        f"Dataset: {dataset_id}",
        f"Documents: {manifest['documents']}",
        f"Queries: {manifest['queries']}",
        f"Relevant documents: {manifest['relevant_documents']}",
        f"Background documents: {manifest['background_documents']}",
        f"Qrel judgments: {manifest['qrel_judgments']}",
        f"RRF k: {rrf_k}",
        f"Pipeline elapsed seconds: {elapsed_seconds:.2f}",
        "",
        "Metrics use the selected-query qrels and ranx.",
        "These small-slice metrics are smoke-test results, not full BEIR results.",
        ]
    )
    for stage in stages:
        lines.extend(
            [
                "",
                f"===== {stage} =====",
                "TREC run rows:",
                *runs[stage],
            ]
        )
    return "\n".join(lines) + "\n"


def read_report_run(report_path, stage):
    try:
        lines = Path(report_path).read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError(f"Unable to read input report {report_path}: {error}") from error
    marker = f"===== {stage} ====="
    try:
        start = lines.index(marker) + 1
    except ValueError as error:
        raise ValueError(
            f"Input report {report_path} does not contain a {stage} run"
        ) from error

    try:
        rows_start = lines.index("TREC run rows:", start) + 1
    except ValueError as error:
        raise ValueError(
            f"Input report {report_path} has no TREC rows for {stage}"
        ) from error

    rows_end = next(
        (
            index
            for index in range(rows_start, len(lines))
            if lines[index].startswith("=====")
        ),
        len(lines),
    )
    run = parse_run_lines(
        lines[rows_start:rows_end],
        source=f"{report_path} ({stage})",
    )
    if not run:
        raise ValueError(f"Input report {report_path} has an empty {stage} run")
    return run


def default_output_path(document_count, selected_stage):
    if selected_stage == "all":
        return ROOT / "runs" / f"nfcorpus-{document_count}-pipeline.txt"
    stage_slug = {
        "BM25": "bm25",
        "MedCPT": "medcpt",
        "RRF": "rrf",
        "Cross-encoder": "cross-encoder",
    }[selected_stage]
    return ROOT / "runs" / (
        f"nfcorpus-{document_count}-{stage_slug}-only.txt"
    )


def execute_pipeline(
    document_count,
    output_path,
    dataset_id=DEFAULT_DATASET_ID,
    device=None,
    batch_size=DEFAULT_BATCH_SIZE,
    rrf_k=60,
    rebuild_index=False,
    stages=STAGES,
    input_report=None,
):
    if not stages or any(stage not in STAGES for stage in stages):
        raise ValueError("Select one or more valid pipeline stages")
    if document_count < 2:
        raise ValueError("The document count must be at least 2")
    if batch_size < 1:
        raise ValueError("The batch size must be positive")
    if rrf_k < 1:
        raise ValueError("RRF k must be positive")

    started_at = time.perf_counter()
    environment = os.environ.copy()
    environment.setdefault("OMP_NUM_THREADS", "2")
    environment.setdefault("MKL_NUM_THREADS", "2")
    environment.setdefault("OPENBLAS_NUM_THREADS", "2")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="publens-pipeline-") as temporary:
        temporary_dir = Path(temporary)
        slice_dir = temporary_dir / "slice"
        run_dir = temporary_dir / "runs"
        run_dir.mkdir()
        python = sys.executable

        run_stage(
            "Build gold-preserving dataset slice",
            [
                python,
                str(ROOT / "dataset_slice.py"),
                "--dataset",
                dataset_id,
                "--output",
                str(slice_dir),
                "--documents",
                str(document_count),
            ],
            environment,
        )
        _, queries, qrels, manifest = load_slice(slice_dir)
        actual_document_count = manifest["documents"]
        query_ids = set(queries)
        document_ids = {
            str(json.loads(line)["doc_id"])
            for line in (slice_dir / "documents.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        }
        expected_depth = min(1000, actual_document_count)

        bm25_path = run_dir / f"nfcorpus-{actual_document_count}-bm25s.trec"
        medcpt_path = (
            run_dir / f"nfcorpus-medcpt-{actual_document_count}docs.trec"
        )
        rrf_path = run_dir / f"nfcorpus-{actual_document_count}-rrf.trec"
        cross_encoder_path = (
            run_dir
            / f"nfcorpus-{actual_document_count}-rrf-cross-encoder.trec"
        )

        run_data = {}
        if "BM25" in stages:
            bm25_command = [
                python,
                str(ROOT / "bm25.py"),
                "--dataset-slice",
                str(slice_dir),
                "--run-dir",
                str(run_dir),
            ]
            if rebuild_index:
                bm25_command.append("--rebuild-index")
            run_stage("BM25 retrieval", bm25_command, environment)
            run_data["BM25"] = read_run(bm25_path)

        if "MedCPT" in stages:
            medcpt_command = [
                python,
                str(ROOT / "medcpt.py"),
                "--dataset-slice",
                str(slice_dir),
                "--run-dir",
                str(run_dir),
                "--batch-size",
                str(batch_size),
            ]
            if device:
                medcpt_command.extend(["--device", device])
            if rebuild_index:
                medcpt_command.append("--rebuild-index")
            run_stage("MedCPT dense retrieval", medcpt_command, environment)
            run_data["MedCPT"] = read_run(medcpt_path)

        if "RRF" in stages:
            if "BM25" not in run_data or "MedCPT" not in run_data:
                if input_report is None:
                    raise ValueError(
                        "RRF-only requires --input-report containing BM25 and "
                        "MedCPT runs, or run with --all"
                    )
                run_data["BM25"] = read_report_run(input_report, "BM25")
                run_data["MedCPT"] = read_report_run(input_report, "MedCPT")
            write_run(bm25_path, run_data["BM25"], tag="bm25s")
            write_run(medcpt_path, run_data["MedCPT"], tag="medcpt")
            rrf_command = [
                python,
                str(ROOT / "rrf.py"),
                "--bm25-run",
                str(bm25_path),
                "--medcpt-run",
                str(medcpt_path),
                "--output",
                str(rrf_path),
                "--rrf-k",
                str(rrf_k),
                "--top-k",
                str(actual_document_count),
            ]
            run_stage("Reciprocal rank fusion", rrf_command, environment)
            run_data["RRF"] = read_run(rrf_path)

        if "Cross-encoder" in stages:
            if "RRF" not in run_data:
                if input_report is None:
                    raise ValueError(
                        "Cross-ranking-only requires --input-report containing "
                        "an RRF run, or run with --all"
                    )
                run_data["RRF"] = read_report_run(input_report, "RRF")
            write_run(rrf_path, run_data["RRF"], tag="rrf")
            cross_encoder_command = [
                python,
                str(ROOT / "cross_encoder.py"),
                "--input-run",
                str(rrf_path),
                "--output",
                str(cross_encoder_path),
                "--dataset-slice",
                str(slice_dir),
                "--top-k",
                str(actual_document_count),
                "--batch-size",
                str(batch_size),
            ]
            if device:
                cross_encoder_command.extend(["--device", device])
            run_stage(
                "MedCPT cross-encoder reranking",
                cross_encoder_command,
                environment,
            )
            run_data["Cross-encoder"] = read_run(cross_encoder_path)

        run_paths = {
            "BM25": bm25_path,
            "MedCPT": medcpt_path,
            "RRF": rrf_path,
            "Cross-encoder": cross_encoder_path,
        }
        runs = {}
        metrics = {}
        for stage in stages:
            stage_run = run_data[stage]
            validate_run(
                stage_run,
                query_ids,
                document_ids,
                expected_depth,
                stage,
            )
            run_path = run_paths[stage]
            runs[stage] = run_path.read_text(encoding="utf-8").splitlines()
            metrics[stage] = score_run(stage_run, qrels)

    report = render_report(
        dataset_id,
        manifest,
        runs,
        metrics,
        time.perf_counter() - started_at,
        rrf_k,
        stages,
    )
    temporary_output = output_path.with_name(output_path.name + ".tmp")
    temporary_output.write_text(report, encoding="utf-8", newline="\n")
    temporary_output.replace(output_path)
    print(f"\nComplete run saved to {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run dataset sampling, BM25, MedCPT, RRF, and cross-encoder "
            "reranking sequentially; save one consolidated text report."
        )
    )
    parser.add_argument(
        "--documents",
        type=int,
        default=DEFAULT_DOCUMENTS,
        help="Exact corpus size for the test slice (default: 50)",
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET_ID)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", help="Torch device, such as cpu or cuda")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--rebuild-index", action="store_true")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--bm25-only",
        dest="selected_stage",
        action="store_const",
        const="BM25",
        help="Run only BM25; the other stages are skipped",
    )
    selection.add_argument(
        "--medcpt-only",
        dest="selected_stage",
        action="store_const",
        const="MedCPT",
        help="Run only MedCPT dense retrieval",
    )
    selection.add_argument(
        "--rrf-only",
        dest="selected_stage",
        action="store_const",
        const="RRF",
        help="Run RRF only, using BM25 and MedCPT runs from --input-report",
    )
    selection.add_argument(
        "--cross-ranking-only",
        dest="selected_stage",
        action="store_const",
        const="Cross-encoder",
        help="Run cross-encoder only, using an RRF run from --input-report",
    )
    selection.add_argument(
        "--all",
        dest="selected_stage",
        action="store_const",
        const="all",
        help="Run all four stages sequentially (default)",
    )
    parser.set_defaults(selected_stage="all")
    parser.add_argument(
        "--input-report",
        type=Path,
        help=(
            "Prior consolidated report used as source runs by --rrf-only or "
            "--cross-ranking-only"
        ),
    )
    args = parser.parse_args()

    output_path = args.output or default_output_path(
        args.documents, args.selected_stage
    )
    input_report = args.input_report or (
        ROOT / "runs" / f"nfcorpus-{args.documents}-pipeline.txt"
    )
    stages = STAGES if args.selected_stage == "all" else (args.selected_stage,)
    try:
        execute_pipeline(
            args.documents,
            output_path,
            dataset_id=args.dataset,
            device=args.device,
            batch_size=args.batch_size,
            rrf_k=args.rrf_k,
            rebuild_index=args.rebuild_index,
            stages=stages,
            input_report=input_report,
        )
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
