import math


def parse_run_lines(lines, source="<run>"):
    run = {}
    seen = {}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 6:
            raise ValueError(f"{source}:{line_number}: expected six TREC fields")
        qid, _, doc_id, rank_text, score_text, _ = fields
        try:
            rank = int(rank_text)
            score = float(score_text)
        except ValueError as error:
            raise ValueError(
                f"{source}:{line_number}: invalid rank or score"
            ) from error
        if rank < 1:
            raise ValueError(f"{source}:{line_number}: rank must be positive")
        if not math.isfinite(score):
            raise ValueError(f"{source}:{line_number}: score must be finite")
        rows = run.setdefault(qid, [])
        query_seen = seen.setdefault(qid, set())
        if doc_id in query_seen:
            raise ValueError(f"{source}:{line_number}: duplicate document for query")
        query_seen.add(doc_id)
        rows.append({"doc_id": doc_id, "rank": rank, "score": score})

    for rows in run.values():
        rows.sort(key=lambda row: row["rank"])
    return run


def read_run(path):
    with open(path, encoding="utf-8") as run_file:
        return parse_run_lines(run_file, source=str(path))


def write_run(path, run, tag):
    with open(path, "w", encoding="utf-8", newline="\n") as run_file:
        for qid, rows in run.items():
            ranked_rows = sorted(
                rows,
                key=lambda row: (-row["score"], row["doc_id"]),
            )
            for rank, row in enumerate(ranked_rows, start=1):
                run_file.write(
                    f"{qid} Q0 {row['doc_id']} {rank} "
                    f"{row['score']:.8f} {tag}\n"
                )
