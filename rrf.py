import argparse
from pathlib import Path

from run_utils import read_run, write_run


ROOT = Path(__file__).resolve().parent
DEFAULT_BM25_RUN = ROOT / "runs" / "nfcorpus-100-bm25s.trec"
DEFAULT_MEDCPT_RUN = ROOT / "runs" / "nfcorpus-medcpt-100docs.trec"
DEFAULT_OUTPUT = ROOT / "runs" / "nfcorpus-100-rrf.trec"
DEFAULT_RRF_K = 60
DEFAULT_TOP_K = 100


def fuse_runs(bm25_run, medcpt_run, rrf_k, top_k):
    if rrf_k < 1:
        raise ValueError("RRF k must be positive")
    if top_k < 1:
        raise ValueError("The output depth must be positive")

    fused = {}
    for run in (bm25_run, medcpt_run):
        for qid, rows in run.items():
            scores = fused.setdefault(qid, {})
            for row in rows:
                doc_id = row["doc_id"]
                scores[doc_id] = scores.get(doc_id, 0.0) + (
                    1.0 / (rrf_k + row["rank"])
                )

    output = {}
    for qid, scores in fused.items():
        rows = [
            {"doc_id": doc_id, "score": score}
            for doc_id, score in scores.items()
        ]
        output[qid] = sorted(
            rows,
            key=lambda row: (-row["score"], row["doc_id"]),
        )[:top_k]
    return output


def main():
    parser = argparse.ArgumentParser(
        description="Fuse BM25 and MedCPT TREC runs with reciprocal rank fusion."
    )
    parser.add_argument("--bm25-run", type=Path, default=DEFAULT_BM25_RUN)
    parser.add_argument("--medcpt-run", type=Path, default=DEFAULT_MEDCPT_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()
    try:
        result = fuse_runs(
            read_run(args.bm25_run),
            read_run(args.medcpt_run),
            args.rrf_k,
            args.top_k,
        )
    except ValueError as error:
        parser.error(str(error))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_run(args.output, result, tag="rrf")
    print(f"Wrote fused rankings to {args.output}")


if __name__ == "__main__":
    main()
