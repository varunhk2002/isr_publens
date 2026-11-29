import argparse
import math
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dataset_slice import DEFAULT_OUTPUT as DEFAULT_SLICE_DIR, load_slice
from run_utils import read_run, write_run


ROOT = Path(__file__).resolve().parent
MODEL_NAME = "ncbi/MedCPT-Cross-Encoder"
DEFAULT_INPUT = ROOT / "runs" / "nfcorpus-100-rrf.trec"
DEFAULT_OUTPUT = ROOT / "runs" / "nfcorpus-100-rrf-cross-encoder.trec"
DEFAULT_TOP_K = 100
DEFAULT_BATCH_SIZE = 16
MAX_LENGTH = 512


def rerank(run, queries, documents, model, tokenizer, device, top_k, batch_size):
    if top_k < 1:
        raise ValueError("The reranking depth must be positive")
    if batch_size < 1:
        raise ValueError("The batch size must be positive")

    document_by_id = {str(doc["doc_id"]): doc for doc in documents}
    unknown_queries = set(run) - set(queries)
    if unknown_queries:
        raise ValueError(f"Run contains {len(unknown_queries)} unknown query IDs")

    reranked = {}
    model.eval()
    with torch.inference_mode():
        for qid, rows in run.items():
            candidates = rows[:top_k]
            pairs = []
            for row in candidates:
                document = document_by_id.get(row["doc_id"])
                if document is None:
                    raise ValueError(
                        f"Run document {row['doc_id']} is missing from the slice"
                    )
                passage = f"{document['title']} {document['text']}".strip()
                pairs.append((queries[qid], passage))

            scores = []
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start : start + batch_size]
                tokens = tokenizer(
                    [query for query, _ in batch],
                    [passage for _, passage in batch],
                    truncation=True,
                    padding=True,
                    max_length=MAX_LENGTH,
                    return_tensors="pt",
                ).to(device)
                logits = model(**tokens).logits
                if logits.ndim != 2 or logits.shape[1] not in (1, 2):
                    raise ValueError(
                        "MedCPT cross-encoder must return one or two logits"
                    )
                relevance_scores = (
                    logits[:, 0] if logits.shape[1] == 1 else logits[:, 1]
                )
                scores.extend(relevance_scores.float().cpu().tolist())

            if not all(math.isfinite(score) for score in scores):
                raise ValueError(f"Cross-encoder produced non-finite scores for {qid}")
            reranked[qid] = sorted(
                [
                    {"doc_id": row["doc_id"], "score": score}
                    for row, score in zip(candidates, scores)
                ],
                key=lambda row: (-row["score"], row["doc_id"]),
            )
    return reranked


def main():
    parser = argparse.ArgumentParser(
        description="Rerank an RRF run with the MedCPT cross-encoder."
    )
    parser.add_argument("--input-run", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dataset-slice", type=Path, default=DEFAULT_SLICE_DIR)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device, such as cuda or cpu",
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")

    documents, queries, _, _ = load_slice(args.dataset_slice)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device)
    try:
        result = rerank(
            read_run(args.input_run),
            queries,
            documents,
            model,
            tokenizer,
            device,
            args.top_k,
            args.batch_size,
        )
    except ValueError as error:
        parser.error(str(error))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_run(args.output, result, tag="medcpt-cross-encoder")
    print(f"Wrote cross-encoder rankings to {args.output}")


if __name__ == "__main__":
    main()
