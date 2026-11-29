import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import bm25s
import ir_datasets
import numpy as np
import Stemmer

from dataset_slice import corpus_fingerprint, load_slice


ROOT = Path(__file__).resolve().parent
INDEX_ROOT = ROOT / "bm25_indexes"
RUN_ROOT = ROOT / "runs"
TOP_K = 1000
TOKEN_PATTERN = r"(?u)\b\w+\b"
INDEX_VERSION = 2

DATASETS = {
    "trec-covid": ("beir/trec-covid", 171_332, 50),
    "nfcorpus": ("beir/nfcorpus/test", 3_633, 323),
    "scifact": ("beir/scifact/test", 5_183, 300),
}

PUBLISHED_NDCG_AT_10 = {
    "trec-covid": 0.6565,
    "nfcorpus": 0.3250,
    "scifact": 0.6652,
}
PUBLISHED_NDCG_REFERENCE = (
    "Thakur et al., BEIR (2021), Table 2, BM25, "
    "https://arxiv.org/abs/2104.08663"
)


def load_or_build_index(
    name,
    dataset,
    expected_docs,
    rebuild,
    dataset_id=None,
    corpus_id=None,
):
    index_dir = INDEX_ROOT / name
    manifest_path = index_dir / "manifest.json"
    doc_ids_path = index_dir / "docids.json"
    expected_manifest = {
        "version": INDEX_VERSION,
        "dataset": dataset_id or DATASETS[name][0],
        "documents": expected_docs,
        "bm25": {
            "method": "lucene",
            "k1": 1.2,
            "b": 0.75,
            "fields": ["title", "text"],
            "tie_breaker": 0.5,
        },
        "analyzer": {
            "name": "english",
            "token_pattern": TOKEN_PATTERN,
            "stopwords": "english",
            "stemmer": "english",
        },
    }
    if corpus_id is not None:
        expected_manifest["corpus_id"] = corpus_id

    if not rebuild and manifest_path.exists() and doc_ids_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest == expected_manifest:
            doc_ids = json.loads(doc_ids_path.read_text(encoding="utf-8"))
            if len(doc_ids) != expected_docs:
                raise ValueError(f"Cached index for {name} has an invalid document ID list")
            indexes = {
                field: bm25s.BM25.load(
                    index_dir / field, mmap=True, show_progress=False
                )
                for field in ("title", "text")
            }
            return indexes, doc_ids

    index_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest_path.unlink()

    doc_ids = []
    documents = {"title": [], "text": []}
    for doc in dataset.docs_iter():
        doc_ids.append(str(doc.doc_id))
        title = getattr(doc, "title", "") or ""
        text = getattr(doc, "text", "") or ""
        documents["title"].append(title)
        documents["text"].append(text)

    if len(doc_ids) != expected_docs or len(set(doc_ids)) != expected_docs:
        raise ValueError(
            f"{name} corpus mismatch: expected {expected_docs} unique documents, "
            f"found {len(doc_ids)} records and {len(set(doc_ids))} unique IDs"
        )

    stemmer = Stemmer.Stemmer("english")
    indexes = {}
    for field in ("title", "text"):
        document_tokens = bm25s.tokenize(
            documents[field],
            stopwords="english",
            stemmer=stemmer,
            token_pattern=TOKEN_PATTERN,
            return_ids=False,
            show_progress=True,
        )
        indexes[field] = bm25s.BM25(k1=1.2, b=0.75, method="lucene")
        indexes[field].index(document_tokens, show_progress=True)
        del document_tokens
        indexes[field].save(index_dir / field, show_progress=True)
        del documents[field]

    doc_ids_path.write_text(json.dumps(doc_ids), encoding="utf-8")
    manifest_path.write_text(json.dumps(expected_manifest, indent=2), encoding="utf-8")
    return indexes, doc_ids


def load_topics_and_qrels(dataset, expected_queries):
    queries = {str(query.query_id): query.text for query in dataset.queries_iter()}
    if len(queries) != expected_queries:
        raise ValueError(
            f"Expected {expected_queries} queries, found {len(queries)}"
        )

    qrels = {}
    for judgment in dataset.qrels_iter():
        qid = str(judgment.query_id)
        qrels.setdefault(qid, {})[str(judgment.doc_id)] = int(judgment.relevance)
    if set(queries) != set(qrels):
        raise ValueError("Query IDs and qrels IDs do not match")
    return queries, qrels


def evaluate(rankings, qrels):
    mrr_total = 0.0
    ndcg_total = 0.0
    recall_total = 0.0

    for qid, ranked_doc_ids in rankings.items():
        relevant = {
            doc_id: grade
            for doc_id, grade in qrels[qid].items()
            if grade > 0
        }

        for rank, doc_id in enumerate(ranked_doc_ids[:10], start=1):
            if doc_id in relevant:
                mrr_total += 1.0 / rank
                break

        dcg = sum(
            (2**relevant.get(doc_id, 0) - 1) / math.log2(rank + 1)
            for rank, doc_id in enumerate(ranked_doc_ids[:10], start=1)
        )
        ideal_grades = sorted(relevant.values(), reverse=True)[:10]
        idcg = sum(
            (2**grade - 1) / math.log2(rank + 1)
            for rank, grade in enumerate(ideal_grades, start=1)
        )
        if idcg:
            ndcg_total += dcg / idcg

        retrieved_relevant = sum(
            doc_id in relevant for doc_id in ranked_doc_ids[:100]
        )
        recall_total += retrieved_relevant / len(relevant) if relevant else 0.0

    query_count = len(qrels)
    return {
        "MRR@10": mrr_total / query_count,
        "nDCG@10": ndcg_total / query_count,
        "Recall@100": recall_total / query_count,
    }


def run_dataset(
    name,
    dataset_id,
    expected_docs,
    expected_queries,
    rebuild,
    run_root=RUN_ROOT,
):
    print(f"\n== {name} ==")
    dataset = ir_datasets.load(dataset_id)
    if dataset.docs_count() != expected_docs:
        raise ValueError(
            f"{name} has {dataset.docs_count()} documents; expected {expected_docs}"
        )

    indexes, doc_ids = load_or_build_index(
        name, dataset, expected_docs, rebuild
    )
    queries, qrels = load_topics_and_qrels(dataset, expected_queries)
    query_ids = list(queries)
    stemmer = Stemmer.Stemmer("english")
    query_tokens = bm25s.tokenize(
        [queries[qid] for qid in query_ids],
        stopwords="english",
        stemmer=stemmer,
        token_pattern=TOKEN_PATTERN,
        return_ids=False,
        show_progress=False,
    )

    run_path = run_root / f"{name}-bm25s.trec"
    run_root.mkdir(parents=True, exist_ok=True)
    rankings = {}
    with run_path.open("w", encoding="utf-8", newline="\n") as run_file:
        for row, qid in enumerate(query_ids):
            title_scores = indexes["title"].get_scores(query_tokens[row])
            text_scores = indexes["text"].get_scores(query_tokens[row])
            combined_scores = np.maximum(title_scores, text_scores) + (
                0.5 * np.minimum(title_scores, text_scores)
            )
            retrieval_depth = min(TOP_K, len(doc_ids))
            candidate_indices = np.argpartition(
                combined_scores, -retrieval_depth
            )[-retrieval_depth:]
            candidate_indices = candidate_indices[
                np.argsort(combined_scores[candidate_indices], kind="stable")[::-1]
            ]
            doc_row = [doc_ids[index] for index in candidate_indices]
            score_row = combined_scores[candidate_indices]
            rankings[qid] = doc_row
            for rank, (doc_id, score) in enumerate(
                zip(doc_row, score_row), start=1
            ):
                run_file.write(
                    f"{qid} Q0 {doc_id} {rank} {float(score):.8f} bm25s\n"
                )

    metrics = evaluate(rankings, qrels)
    result = {
        "dataset": dataset_id,
        "documents": expected_docs,
        "queries": expected_queries,
        "retrieved_per_query": TOP_K,
        "bm25": {
            "method": "lucene",
            "k1": 1.2,
            "b": 0.75,
            "fields": ["title", "text"],
            "tie_breaker": 0.5,
        },
        "metrics": metrics,
        "published_beir_nDCG@10": PUBLISHED_NDCG_AT_10[name],
        "published_reference": PUBLISHED_NDCG_REFERENCE,
        "nDCG@10_delta_from_published": (
            metrics["nDCG@10"] - PUBLISHED_NDCG_AT_10[name]
        ),
        "run_file": run_path.name,
    }
    results_path = run_root / f"{name}-metrics.json"
    results_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"MRR@10={metrics['MRR@10']:.5f}  "
        f"nDCG@10={metrics['nDCG@10']:.5f} "
        f"(published BEIR: {PUBLISHED_NDCG_AT_10[name]:.4f})  "
        f"Recall@100={metrics['Recall@100']:.5f}"
    )
    print(f"Run file: {run_path}")


def run_slice(slice_dir, rebuild, run_root=RUN_ROOT):
    documents, queries, qrels, manifest = load_slice(slice_dir)
    name = f"nfcorpus-{manifest['documents']}"
    dataset_id = f"{manifest['dataset']}#gold-slice"

    class SliceDataset:
        def docs_iter(self):
            for document in documents:
                yield SimpleNamespace(
                    doc_id=document["doc_id"],
                    title=document["title"],
                    text=document["text"],
                )

    indexes, doc_ids = load_or_build_index(
        name,
        SliceDataset(),
        len(documents),
        rebuild,
        dataset_id=dataset_id,
        corpus_id=corpus_fingerprint(documents),
    )
    query_ids = list(queries)
    stemmer = Stemmer.Stemmer("english")
    query_tokens = bm25s.tokenize(
        [queries[qid] for qid in query_ids],
        stopwords="english",
        stemmer=stemmer,
        token_pattern=TOKEN_PATTERN,
        return_ids=False,
        show_progress=False,
    )

    run_path = run_root / f"{name}-bm25s.trec"
    run_root.mkdir(parents=True, exist_ok=True)
    rankings = {}
    with run_path.open("w", encoding="utf-8", newline="\n") as run_file:
        for row, qid in enumerate(query_ids):
            title_scores = indexes["title"].get_scores(query_tokens[row])
            text_scores = indexes["text"].get_scores(query_tokens[row])
            combined_scores = np.maximum(title_scores, text_scores) + (
                0.5 * np.minimum(title_scores, text_scores)
            )
            retrieval_depth = min(TOP_K, len(doc_ids))
            candidate_indices = np.argpartition(
                combined_scores, -retrieval_depth
            )[-retrieval_depth:]
            candidate_indices = candidate_indices[
                np.argsort(combined_scores[candidate_indices], kind="stable")[::-1]
            ]
            ranked_ids = [doc_ids[index] for index in candidate_indices]
            rankings[qid] = ranked_ids
            for rank, (doc_id, index) in enumerate(
                zip(ranked_ids, candidate_indices), start=1
            ):
                run_file.write(
                    f"{qid} Q0 {doc_id} {rank} "
                    f"{float(combined_scores[index]):.8f} bm25s\n"
                )

    metrics = evaluate(rankings, qrels)
    result = {
        "dataset": manifest["dataset"],
        "documents": len(doc_ids),
        "queries": len(query_ids),
        "retrieved_per_query": min(TOP_K, len(doc_ids)),
        "gold_slice": str(Path(slice_dir)),
        "metrics": metrics,
        "run_file": run_path.name,
    }
    results_path = run_root / f"{name}-bm25s-metrics.json"
    results_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"BM25 results for {name}: {metrics}")
    print(f"Run file: {run_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Build/reuse bm25s indexes and evaluate on BEIR biomedical tests."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=list(DATASETS),
        help="Datasets to run (default: all three)",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Rebuild cached bm25s indexes before retrieval",
    )
    parser.add_argument(
        "--dataset-slice",
        type=Path,
        help="Run BM25 on a slice created by dataset_slice.py",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=RUN_ROOT,
        help="Directory for TREC runs and metrics",
    )
    args = parser.parse_args()

    if args.dataset_slice:
        if args.datasets != list(DATASETS):
            parser.error("--dataset-slice cannot be combined with --datasets")
        run_slice(args.dataset_slice, args.rebuild_index, args.run_dir)
        return

    for name in args.datasets:
        dataset_id, expected_docs, expected_queries = DATASETS[name]
        run_dataset(
            name,
            dataset_id,
            expected_docs,
            expected_queries,
            args.rebuild_index,
            args.run_dir,
        )


if __name__ == "__main__":
    main()
