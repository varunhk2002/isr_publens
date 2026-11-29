import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import faiss
import ir_datasets
import numpy as np
import torch
from ranx import Qrels, Run, evaluate
from transformers import AutoModel, AutoTokenizer

from dataset_slice import corpus_fingerprint, load_slice


ROOT = Path(__file__).resolve().parent
INDEX_DIR = ROOT / "medcpt_indexes" / "nfcorpus"
RUN_DIR = ROOT / "runs"
DATASET_ID = "beir/nfcorpus/test"
ARTICLE_MODEL_NAME = "ncbi/MedCPT-Article-Encoder"
QUERY_MODEL_NAME = "ncbi/MedCPT-Query-Encoder"
EMBEDDING_DIMENSION = 768
EXPECTED_DOCUMENTS = 3_633
EXPECTED_QUERIES = 323
TOP_K = 1_000
ARTICLE_MAX_LENGTH = 512
QUERY_MAX_LENGTH = 64
METRICS = ["ndcg@10", "mrr@10", "recall@100"]


class SliceDataset:
    def __init__(self, documents):
        self.documents = documents

    def docs_iter(self):
        for doc in self.documents:
            yield SimpleNamespace(
                doc_id=doc["doc_id"],
                title=doc["title"],
                text=doc["text"],
            )


def load_or_build_index(
    dataset,
    batch_size,
    device,
    rebuild,
    max_documents,
    expected_documents=EXPECTED_DOCUMENTS,
    dataset_id=DATASET_ID,
    index_dir=INDEX_DIR,
    corpus_id=None,
):
    index_path = index_dir / "nfcorpus.faiss"
    doc_ids_path = index_dir / "docids.json"
    manifest_path = index_dir / "manifest.json"
    indexed_document_count = max_documents or expected_documents
    manifest = {
        "dataset": dataset_id,
        "documents": indexed_document_count,
        "article_model": ARTICLE_MODEL_NAME,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "max_length": ARTICLE_MAX_LENGTH,
        "normalized": True,
        "faiss_index": "IndexFlatIP",
    }
    if corpus_id is not None:
        manifest["corpus_id"] = corpus_id

    if not rebuild and all(
        path.exists() for path in (index_path, doc_ids_path, manifest_path)
    ):
        saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved_manifest == manifest:
            doc_ids = json.loads(doc_ids_path.read_text(encoding="utf-8"))
            index = faiss.read_index(str(index_path))
            if (
                len(doc_ids) != indexed_document_count
                or index.ntotal != indexed_document_count
                or index.d != EMBEDDING_DIMENSION
            ):
                raise ValueError("Cached NFCorpus FAISS index has invalid dimensions")
            return index, doc_ids

    index_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest_path.unlink()

    doc_ids = []
    titles = []
    abstracts = []
    for doc in dataset.docs_iter():
        doc_ids.append(str(doc.doc_id))
        titles.append(getattr(doc, "title", "") or "")
        abstracts.append(getattr(doc, "text", "") or "")
        if max_documents is not None and len(doc_ids) >= max_documents:
            break

    if (
        len(doc_ids) != indexed_document_count
        or len(set(doc_ids)) != indexed_document_count
    ):
        raise ValueError(
            f"Expected {indexed_document_count} unique NFCorpus documents; "
            f"found {len(doc_ids)} records and {len(set(doc_ids))} unique IDs"
        )

    tokenizer = AutoTokenizer.from_pretrained(ARTICLE_MODEL_NAME)
    model = AutoModel.from_pretrained(ARTICLE_MODEL_NAME).to(device)
    model.eval()
    document_embeddings = []

    with torch.inference_mode():
        for start in range(0, len(doc_ids), batch_size):
            batch_titles = titles[start : start + batch_size]
            batch_abstracts = abstracts[start : start + batch_size]
            tokens = tokenizer(
                batch_titles,
                batch_abstracts,
                truncation=True,
                padding=True,
                return_tensors="pt",
                max_length=ARTICLE_MAX_LENGTH,
            ).to(device)
            embeddings = model(**tokens).last_hidden_state[:, 0, :]
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            document_embeddings.append(embeddings.cpu().numpy())

    del model, tokenizer, titles, abstracts
    vectors = np.ascontiguousarray(
        np.concatenate(document_embeddings, axis=0), dtype=np.float32
    )
    del document_embeddings

    if vectors.shape != (indexed_document_count, EMBEDDING_DIMENSION):
        raise ValueError(f"Unexpected document embedding shape: {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError("Document embeddings contain non-finite values")

    index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
    index.add(vectors)
    if index.ntotal != indexed_document_count:
        raise ValueError(f"FAISS index contains {index.ntotal} documents")

    faiss.write_index(index, str(index_path))
    doc_ids_path.write_text(json.dumps(doc_ids), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return index, doc_ids


def main():
    parser = argparse.ArgumentParser(
        description="Validate MedCPT dense retrieval on BEIR NFCorpus."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Encoder batch size (default: 16)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device, such as cuda or cpu",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Re-encode documents and rebuild the FAISS index",
    )
    parser.add_argument(
        "--max-documents",
        type=int,
        help=(
            "Index only the first N NFCorpus documents for a smoke test; "
            "metrics from a limited corpus are not comparable to BEIR"
        ),
    )
    parser.add_argument(
        "--dataset-slice",
        type=Path,
        help="Run MedCPT on a slice created by dataset_slice.py",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=RUN_DIR,
        help="Directory for TREC runs and metrics",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.max_documents is not None and not (
        1 <= args.max_documents <= EXPECTED_DOCUMENTS
    ):
        parser.error(f"--max-documents must be between 1 and {EXPECTED_DOCUMENTS}")
    if args.dataset_slice and args.max_documents is not None:
        parser.error("--dataset-slice cannot be combined with --max-documents")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    if args.dataset_slice:
        slice_documents, queries, source_qrels, slice_manifest = load_slice(
            args.dataset_slice
        )
        dataset = SliceDataset(slice_documents)
        expected_documents = len(slice_documents)
        dataset_id = f"{slice_manifest['dataset']}#gold-slice"
        index_dir = ROOT / "medcpt_indexes" / f"nfcorpus-{expected_documents}"
        corpus_id = corpus_fingerprint(slice_documents)
    else:
        dataset = ir_datasets.load(DATASET_ID)
        if dataset.docs_count() != EXPECTED_DOCUMENTS:
            raise ValueError(
                f"Expected {EXPECTED_DOCUMENTS} NFCorpus documents; "
                f"found {dataset.docs_count()}"
            )
        expected_documents = EXPECTED_DOCUMENTS
        dataset_id = DATASET_ID
        index_dir = INDEX_DIR
        corpus_id = None

    index, doc_ids = load_or_build_index(
        dataset,
        args.batch_size,
        device,
        args.rebuild_index,
        args.max_documents,
        expected_documents=expected_documents,
        dataset_id=dataset_id,
        index_dir=index_dir,
        corpus_id=corpus_id,
    )

    if not args.dataset_slice:
        queries = {}
        for query in dataset.queries_iter():
            queries[str(query.query_id)] = query.text
        if len(queries) != EXPECTED_QUERIES:
            raise ValueError(
                f"Expected {EXPECTED_QUERIES} NFCorpus queries; found {len(queries)}"
            )

    indexed_doc_ids = set(doc_ids)
    if args.dataset_slice:
        qrels_data = {
            qid: {
                doc_id: int(grade)
                for doc_id, grade in judgments.items()
                if doc_id in indexed_doc_ids
            }
            for qid, judgments in source_qrels.items()
        }
    else:
        qrels_data = {}
        for judgment in dataset.qrels_iter():
            if judgment.relevance > 0 and str(judgment.doc_id) in indexed_doc_ids:
                qid = str(judgment.query_id)
                qrels_data.setdefault(qid, {})[str(judgment.doc_id)] = int(
                    judgment.relevance
                )
    if not qrels_data:
        raise ValueError(
            "No positively judged documents are in the indexed subset; "
            "increase --max-documents to evaluate metrics"
        )

    query_ids = list(queries)
    query_texts = [queries[qid] for qid in query_ids]
    tokenizer = AutoTokenizer.from_pretrained(QUERY_MODEL_NAME)
    model = AutoModel.from_pretrained(QUERY_MODEL_NAME).to(device)
    model.eval()
    query_embeddings = []

    with torch.inference_mode():
        for start in range(0, len(query_texts), args.batch_size):
            tokens = tokenizer(
                query_texts[start : start + args.batch_size],
                truncation=True,
                padding=True,
                return_tensors="pt",
                max_length=QUERY_MAX_LENGTH,
            ).to(device)
            embeddings = model(**tokens).last_hidden_state[:, 0, :]
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            query_embeddings.append(embeddings.cpu().numpy())

    query_vectors = np.ascontiguousarray(
        np.concatenate(query_embeddings, axis=0), dtype=np.float32
    )
    if query_vectors.shape != (len(query_ids), EMBEDDING_DIMENSION):
        raise ValueError(f"Unexpected query embedding shape: {query_vectors.shape}")
    if not np.isfinite(query_vectors).all():
        raise ValueError("Query embeddings contain non-finite values")

    retrieval_depth = min(TOP_K, index.ntotal)
    scores, document_indices = index.search(query_vectors, retrieval_depth)
    run_data = {}
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    run_suffix = (
        f"-{index.ntotal}docs"
        if args.dataset_slice or index.ntotal < EXPECTED_DOCUMENTS
        else ""
    )
    run_path = run_dir / f"nfcorpus-medcpt{run_suffix}.trec"
    with run_path.open("w", encoding="utf-8", newline="\n") as run_file:
        for row, qid in enumerate(query_ids):
            run_data[qid] = {
                doc_ids[int(document_index)]: float(score)
                for score, document_index in zip(
                    scores[row], document_indices[row]
                )
                if document_index >= 0
            }
            for rank, (doc_id, score) in enumerate(
                run_data[qid].items(), start=1
            ):
                run_file.write(
                    f"{qid} Q0 {doc_id} {rank} {score:.8f} medcpt\n"
                )

    qrels = Qrels.from_dict(qrels_data)
    run = Run.from_dict(run_data, name="medcpt")
    metric_scores = evaluate(
        qrels, run, METRICS, threads=1, make_comparable=True
    )

    summary = {
        "dataset": DATASET_ID,
        "corpus_documents": EXPECTED_DOCUMENTS,
        "indexed_documents": index.ntotal,
        "queries": len(query_ids),
        "queries_with_relevant_indexed_documents": len(qrels_data),
        "retrieved_per_query": retrieval_depth,
        "article_model": ARTICLE_MODEL_NAME,
        "query_model": QUERY_MODEL_NAME,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "normalization": "L2-normalized document and query vectors",
        "faiss_index": "IndexFlatIP",
        "limited_corpus_smoke_test": index.ntotal < EXPECTED_DOCUMENTS,
        "dataset_slice": str(args.dataset_slice) if args.dataset_slice else None,
        "metrics": {
            metric: float(score) for metric, score in metric_scores.items()
        },
        "run_file": run_path.name,
    }
    metrics_path = run_dir / f"nfcorpus-medcpt{run_suffix}-metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("NFCorpus MedCPT results:")
    print(
        f"  indexed documents: {index.ntotal}/{EXPECTED_DOCUMENTS}; "
        f"queries with judged results: {len(qrels_data)}/{len(query_ids)}"
    )
    for metric, score in summary["metrics"].items():
        print(f"  {metric}: {score:.5f}")
    print(f"Run file: {run_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()