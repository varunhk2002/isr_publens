import argparse
import hashlib
import json
from pathlib import Path

import ir_datasets


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ID = "beir/nfcorpus/test"
DEFAULT_OUTPUT = ROOT / "data" / "nfcorpus-50"
DEFAULT_DOCUMENTS = 50
DEFAULT_QUERIES = 12


def corpus_fingerprint(documents):
    digest = hashlib.sha256()
    for document in documents:
        serialized = json.dumps(
            document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        digest.update(serialized.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def build_slice(dataset_id, output_dir, document_count, query_count):
    if not 10 <= query_count <= 15:
        raise ValueError("The query count must be between 10 and 15")
    if document_count < 1:
        raise ValueError("The document count must be positive")
    max_relevant_documents = document_count - max(1, document_count * 15 // 100)
    if max_relevant_documents < 1:
        raise ValueError("The document count must leave room for gold and background")

    dataset = ir_datasets.load(dataset_id)
    queries = {
        str(query.query_id): query.text
        for query in dataset.queries_iter()
    }
    all_qrels = {}
    relevant_by_query = {}
    for judgment in dataset.qrels_iter():
        qid = str(judgment.query_id)
        doc_id = str(judgment.doc_id)
        grade = int(judgment.relevance)
        all_qrels.setdefault(qid, {})[doc_id] = grade
        if grade > 0:
            relevant_by_query.setdefault(qid, set()).add(doc_id)

    if not set(all_qrels).issubset(queries):
        raise ValueError("The source qrels contain query IDs missing from topics")

    selected_qids = []
    relevant_doc_ids = set()
    for qid in sorted(queries):
        candidate_relevant = relevant_by_query.get(qid, set())
        if not candidate_relevant:
            continue
        if len(relevant_doc_ids | candidate_relevant) > max_relevant_documents:
            continue
        selected_qids.append(qid)
        relevant_doc_ids.update(candidate_relevant)
        if len(selected_qids) == query_count:
            break

    if len(selected_qids) < 10:
        raise ValueError(
            f"Could select only {len(selected_qids)} queries with at most "
            f"{document_count} documents; at least 10 are required"
        )

    documents = {}
    for doc in dataset.docs_iter():
        doc_id = str(doc.doc_id)
        documents[doc_id] = {
            "doc_id": doc_id,
            "title": getattr(doc, "title", "") or "",
            "text": getattr(doc, "text", "") or "",
        }

    missing_relevant = relevant_doc_ids - documents.keys()
    if missing_relevant:
        raise ValueError(
            f"The source corpus is missing {len(missing_relevant)} relevant documents"
        )

    selected_doc_ids = set(relevant_doc_ids)
    for doc_id in documents:
        if len(selected_doc_ids) == document_count:
            break
        if doc_id not in selected_doc_ids:
            selected_doc_ids.add(doc_id)

    if len(selected_doc_ids) != document_count:
        raise ValueError(
            f"Could not fill the slice to exactly {document_count} documents"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_queries = {qid: queries[qid] for qid in selected_qids}
    selected_qrels = {qid: all_qrels.get(qid, {}) for qid in selected_qids}
    manifest = {
        "dataset": dataset_id,
        "documents": document_count,
        "queries": len(selected_qids),
        "relevant_documents": len(relevant_doc_ids),
        "background_documents": document_count - len(relevant_doc_ids),
        "query_ids": selected_qids,
        "qrel_judgments": sum(len(judgments) for judgments in selected_qrels.values()),
    }

    with (output_dir / "documents.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as output_file:
        for doc_id in documents:
            if doc_id in selected_doc_ids:
                output_file.write(
                    json.dumps(documents[doc_id], ensure_ascii=False) + "\n"
                )
    (output_dir / "queries.json").write_text(
        json.dumps(selected_queries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "qrels.json").write_text(
        json.dumps(selected_qrels, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        f"Created {output_dir}: {document_count} documents "
        f"({len(relevant_doc_ids)} relevant), {len(selected_qids)} queries, "
        f"{manifest['qrel_judgments']} qrel judgments"
    )


def load_slice(slice_dir):
    slice_dir = Path(slice_dir)
    manifest = json.loads(
        (slice_dir / "manifest.json").read_text(encoding="utf-8")
    )
    with (slice_dir / "documents.jsonl").open(encoding="utf-8") as input_file:
        documents = [json.loads(line) for line in input_file if line.strip()]
    queries = json.loads((slice_dir / "queries.json").read_text(encoding="utf-8"))
    qrels = json.loads((slice_dir / "qrels.json").read_text(encoding="utf-8"))

    doc_ids = [str(document["doc_id"]) for document in documents]
    query_ids = set(queries)
    if len(doc_ids) != manifest["documents"] or len(set(doc_ids)) != len(doc_ids):
        raise ValueError("The slice has an invalid document count or duplicate IDs")
    if len(queries) != manifest["queries"] or set(qrels) != query_ids:
        raise ValueError("The slice has an invalid query or qrels set")
    if query_ids != set(manifest["query_ids"]):
        raise ValueError("The slice queries do not match its manifest")
    qrel_count = sum(len(judgments) for judgments in qrels.values())
    if qrel_count != manifest["qrel_judgments"]:
        raise ValueError("The slice qrels do not match its manifest")
    document_id_set = set(doc_ids)
    relevant_doc_ids = {
        doc_id
        for judgments in qrels.values()
        for doc_id, grade in judgments.items()
        if int(grade) > 0
    }
    if not relevant_doc_ids.issubset(document_id_set):
        raise ValueError(
            "The slice omits positively judged documents"
        )
    if len(relevant_doc_ids) != manifest["relevant_documents"]:
        raise ValueError("The slice gold-document count does not match its manifest")
    if (
        manifest["background_documents"] != len(doc_ids) - len(relevant_doc_ids)
        or manifest["background_documents"] < 1
    ):
        raise ValueError("The slice does not contain its declared background quota")
    return documents, queries, qrels, manifest


def main():
    parser = argparse.ArgumentParser(
        description="Build a reproducible gold-preserving BEIR dataset slice."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET_ID)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--documents", type=int, default=DEFAULT_DOCUMENTS)
    parser.add_argument(
        "--queries",
        type=int,
        default=DEFAULT_QUERIES,
        help=        "Select up to 12 queries; at least 10 must fit (default: 12)",
    )
    args = parser.parse_args()
    try:
        build_slice(args.dataset, args.output, args.documents, args.queries)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
