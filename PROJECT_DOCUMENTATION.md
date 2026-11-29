# PubLens Project Documentation

This is the technical guide to the files and currently implemented retrieval
pipeline in this workspace. The project [README.md](./README.md) remains the
master project scope and plan; [implementation_plan.md](./implementation_plan.md)
is the detailed WS2 workstream plan and status. This guide complements those
documents by describing the present code, data flow, generated artifacts, and
how to run the retrieval stages.

## Project at a glance

The current executable path is an NFCorpus development pipeline:

```text
BEIR NFCorpus
  -> select up to 12 target queries (at least 10 must fit) and preserve
     their gold documents/qrels
  -> fill the selected corpus to N documents with background documents
  -> BM25 (bm25s)
  -> MedCPT dense retrieval (Article Encoder + FAISS)
  -> Reciprocal Rank Fusion (RRF, k=60)
  -> MedCPT Cross-Encoder reranking
  -> one text report with metrics and TREC rows for every stage executed
```

By default, the pipeline uses 50 documents. It is a small-scale smoke test,
not the full BEIR evaluation or the planned 400K-abstract PubMed system.
The benchmark-specific BM25 runner also supports TREC-COVID, full NFCorpus,
and SciFact. The rest of the runnable retrieval pipeline currently targets
the NFCorpus slice.

## Project structure

The tree below shows maintained source, documentation, and the current
generated artifacts. `__pycache__` and Python bytecode are omitted because
they are disposable runtime files.

```text
ISR_Project/
|-- bm25.py
|-- cross_encoder.py
|-- dataset_slice.py
|-- implementation_plan.md
|-- medcpt.py
|-- pipeline.py
|-- PubLens — Scope & Implementation Plan.pdf
|-- PROJECT_DOCUMENTATION.md
|-- README.md
|-- requirements.txt
|-- rrf.py
|-- run_utils.py
|-- bm25_indexes/
|   |-- nfcorpus/
|   |-- nfcorpus-50/
|   |-- scifact/
|   `-- trec-covid/
|       `-- each dataset index has docids.json, manifest.json, and title/text
|           bm25s index directories (where applicable)
|-- data/
|   `-- currently empty; pipeline creates its slice in a temporary directory
|-- medcpt_indexes/
|   `-- nfcorpus-50/
|       |-- docids.json
|       |-- manifest.json
|       `-- nfcorpus.faiss
|-- runs/
|   |-- nfcorpus-50-pipeline.txt
|   |-- nfcorpus-bm25s.trec
|   |-- nfcorpus-metrics.json
|   |-- scifact-bm25s.trec
|   |-- scifact-metrics.json
|   |-- trec-covid-bm25s.trec
|   `-- trec-covid-metrics.json
`-- tests/
    `-- test_ranking.py
```

### Generated BM25 index layout

Each dataset under `bm25_indexes/` contains a document-ID mapping and a
manifest. For each indexed field, bm25s stores:

```text
<dataset>/
|-- docids.json
|-- manifest.json
|-- title/
|   |-- data.csc.index.npy
|   |-- indices.csc.index.npy
|   |-- indptr.csc.index.npy
|   |-- params.index.json
|   `-- vocab.index.json
`-- text/
    |-- data.csc.index.npy
    |-- indices.csc.index.npy
    |-- indptr.csc.index.npy
    |-- params.index.json
    `-- vocab.index.json
```

The `nfcorpus-50` folder is the reusable BM25 index produced for the default
small-slice pipeline. The other folders are separate benchmark indexes. These
are generated caches, not source files.

## Source files: responsibilities and behavior

### `pipeline.py` — end-to-end entry point

This is the recommended command for a complete small-slice run.

1. Makes a temporary workspace for the selected data slice and intermediate
   TREC runs.
2. Calls `dataset_slice.py` to prepare NFCorpus documents, queries, and qrels.
3. Resolves the selected pipeline mode to its required stage chain:
   BM25-only, MedCPT-only, BM25 → MedCPT → RRF, or all four stages.
4. Calls the separate ranking scripts in sequence for that chain.
5. Reads and validates every executed stage run: query IDs must match the slice,
   result counts/ranks must be correct, and every result document must belong
   to the slice.
6. Scores each stage with `ranx` using nDCG@10, MRR@10, and Recall@100.
7. Writes one consolidated text report through a temporary output file and
   atomic replacement. Intermediate slice and TREC files are removed when
   the temporary workspace exits; reusable model/index caches remain.

CLI:

```powershell
python pipeline.py --documents 50 --device cpu --batch-size 8
python pipeline.py --help
```

Options:

| Option | Default | Purpose |
| --- | --- | --- |
| `--documents N` | `50` | Requested exact number of documents in the test slice. |
| `--dataset ID` | `beir/nfcorpus/test` | Dataset passed to the slice builder. Remaining pipeline names/paths are NFCorpus-specific. |
| `--output PATH` | Mode-specific path under `runs/` | Consolidated report destination; defaults to `nfcorpus-N-pipeline.txt` for `--all`, or a mode-named `*-only.txt` report otherwise. |
| `--device DEVICE` | model/library default | For example, `cpu` or `cuda`; forwarded to MedCPT and the cross-encoder. |
| `--batch-size N` | `8` | Encoder batch size for dense encoding and reranking. |
| `--rrf-k N` | `60` | RRF constant. |
| `--rebuild-index` | off | Rebuild BM25 and MedCPT indexes instead of reusing matching caches. |
| `--bm25-only` | — | Run only BM25 retrieval. |
| `--medcpt-only` | — | Run only MedCPT dense retrieval. |
| `--rrf-only` | — | Run BM25 and MedCPT first, then RRF. |
| `--cross-ranking-only` | — | Run BM25, MedCPT, and RRF first, then cross-encoder reranking. |
| `--all` | default | Run all four stages in order. |

`document_count` must be at least 2, the batch size and RRF `k` must be
positive, and at least 10 queries must fit while preserving gold documents
and leaving background documents. On CPU, cross-encoder scoring can dominate
runtime as the slice grows.

### `dataset_slice.py` — reproducible BEIR subsampling

Loads `beir/nfcorpus/test` through `ir_datasets`. It:

- Reads topics and all qrel judgments.
- Considers query IDs in sorted order and adds queries while the union of
  their positively judged documents fits within the gold-document quota.
- Reserves at least 15% of the requested corpus for distractor/background
  documents (or one document for very small corpora).
- Includes every positive-gold document for the selected queries, then fills
  the remaining document slots in source corpus order.
- Saves the selected documents, topics, complete selected-query qrels, and
  summary manifest.
- Validates document uniqueness, query/qrel correspondence, all positive
  qrels being present, and the declared gold/background counts when a slice
  is loaded again.

Default standalone command:

```powershell
python dataset_slice.py
```

Standalone options are `--dataset`, `--output`, `--documents`, and
`--queries`. The requested query count must be between 10 and 15; if that
many queries do not fit the gold-document quota, it can select fewer, but at
least 10 must fit. The default output is `data/nfcorpus-50`, but
`pipeline.py` places slice files in its temporary work directory.
`corpus_fingerprint()` hashes the canonicalized selected document records;
BM25 and MedCPT use this fingerprint to reject stale indexes for a changed
slice.

Slice files:

| File | Contents |
| --- | --- |
| `documents.jsonl` | One JSON record per document: `doc_id`, `title`, `text`. |
| `queries.json` | Mapping of query ID to query text. |
| `qrels.json` | Mapping of query ID to document ID and relevance grade. Includes selected-query judgments, not just positive judgments. |
| `manifest.json` | Dataset ID, target document/query counts, gold/background counts, query IDs, and qrel judgment count. |

### `bm25.py` — sparse retrieval and BEIR runs

Uses `bm25s` with separate title and text indexes and an English tokenizer,
English stopwords, and English stemming via PyStemmer. BM25 parameters are
`k1=1.2`, `b=0.75`, with Lucene scoring; title/text scores are combined as
the larger field score plus half the smaller field score.

In benchmark mode it handles TREC-COVID, NFCorpus, and SciFact: loads data
with `ir_datasets`, verifies expected corpus/query counts, builds or reuses
indexes, retrieves up to 1,000 documents per query, writes TREC rows, and
calculates MRR@10, nDCG@10, and Recall@100. In slice mode it reads the
slice contract and generates one BM25 run for that slice.

Useful commands:

```powershell
python bm25.py
python bm25.py --datasets nfcorpus
python bm25.py --dataset-slice data\nfcorpus-50
```

`--rebuild-index` forces reindexing. `--run-dir` chooses where standalone
TREC output and metrics JSON are written. The pipeline provides its own
temporary `--run-dir`.

### `medcpt.py` — dense retrieval

Uses:

- `ncbi/MedCPT-Article-Encoder` to encode document title/abstract pairs.
- `ncbi/MedCPT-Query-Encoder` to encode questions.
- First-token representations, L2-normalized 768-dimensional vectors, and
  FAISS `IndexFlatIP` for exact dense retrieval.

The article index stores `nfcorpus.faiss`, `docids.json`, and `manifest.json`.
Its manifest records the dataset and corpus fingerprint, document count,
model, dimensionality, max length, normalization, and FAISS index type. A
matching cached index is reused; `--rebuild-index` forces encoding again.
Retrieved rankings are evaluated with ranx and written in TREC format.

The standalone script supports full NFCorpus, `--max-documents` smoke tests,
or a validated `--dataset-slice`. `--batch-size`, `--device`, and `--run-dir`
control encoding/inference and standalone output locations. In `pipeline.py`,
the slice option is used and the MedCPT query run is stored only temporarily.

### `rrf.py` — reciprocal rank fusion

Reads two TREC runs with `run_utils.read_run`, computes for each query/document
the sum of `1 / (k + rank)` across the BM25 and MedCPT lists, and sorts by
descending fusion score with document ID as a deterministic tie-breaker.
Rank is one-based. Documents present in only one run remain candidates.

The standalone defaults are `k=60` and top 100. `pipeline.py` explicitly
sets the output depth to the selected document count so the fused run covers
the slice before reranking. Options include `--bm25-run`, `--medcpt-run`,
`--output`, `--rrf-k`, and `--top-k`.

### `cross_encoder.py` — MedCPT reranking

Loads `ncbi/MedCPT-Cross-Encoder` using Transformers. For each fused candidate
it tokenizes the query with the concatenated title and abstract, truncates
the pair to 512 tokens, scores in batches, and sorts descending by the
relevance logit. It validates query/document IDs, finite scores, positive
candidate depth, and positive batch size. It writes a new TREC run and leaves
the fused input untouched.

Standalone controls include `--input-run`, `--output`, `--dataset-slice`,
`--model`, `--top-k`, `--batch-size`, and `--device`. Its default standalone
paths refer to the former 100-document test files; since those artifacts
were cleaned up, pass explicit paths or use `pipeline.py`.

### `run_utils.py` — shared TREC helpers

`read_run(path)` parses six-column TREC rows and rejects malformed rows,
invalid/non-positive ranks, non-finite scores, and duplicate documents for a
query. It returns a mapping from query ID to rows containing document ID,
rank, and score, sorted by rank.

`write_run(path, run, tag)` sorts rows by descending score (then document ID),
assigns consecutive one-based ranks, and writes the standard
`qid Q0 docid rank score tag` format.

### `tests/test_ranking.py` — focused correctness tests

Uses a mocked `ir_datasets` collection and fake model/tokenizer components.
Tests gold-preserving slice generation at 50 and 100 documents, qrel
preservation, RRF score accumulation and top-k, cross-encoder ordering and
candidate depth, and the report's four-stage structure.

Run:

```powershell
python -m unittest discover -s tests -v
```

## Documentation and project files

| File | Role |
| --- | --- |
| `README.md` | Master project scope/implementation plan: overall architecture, report goals, target corpus, evaluation protocol, workstream ownership, timeline, risks, and sources. Treat it as the project-level plan. |
| `implementation_plan.md` | WS2 retrieval-engine details: current implementation/status, accepted interfaces, benchmark phases, integration requirements, gates, and handoff checklist. |
| `PubLens — Scope & Implementation Plan.pdf` | Project proposal/scope PDF kept with the workspace. The README identifies the proposal as the report-template source. |
| `requirements.txt` | Minimum package requirements used by the retrieval scripts. The versions are lower bounds rather than a fully locked environment. |
| `PROJECT_DOCUMENTATION.md` | This file: current file map, runnable flow, data/index/run formats, and component behavior. |

The listed Python packages support these responsibilities:

| Requirement | Used for |
| --- | --- |
| `bm25s` | BM25 index creation and retrieval. |
| `ir_datasets` | Loading BEIR documents, queries, and qrels. |
| `PyStemmer` | English-language stemming for BM25 tokenization. |
| `transformers` | Loading MedCPT encoders, tokenizers, and cross-encoder. |
| `torch` | Model inference and tensor handling. |
| `faiss-cpu` | Exact dense vector search in the local CPU-capable index. |
| `ranx` | Ranking metrics for MedCPT and the consolidated pipeline report. |

The README's high-level target mentions Pyserini BM25 and a PubMed corpus;
the checked-in benchmark implementation currently uses bm25s on BEIR and
does not yet implement the production PubMed corpus path. See
`implementation_plan.md` for current WS2 gaps and handoff status.

## Generated files and artifacts

### `bm25_indexes/`

Reusable BM25 indices and metadata. Dataset directories currently include
`nfcorpus`, `nfcorpus-50`, `scifact`, and `trec-covid`. Do not hand-edit
index files; the manifest and document mapping are produced by `bm25.py`.
Use `--rebuild-index` when a rebuild is needed.

### `medcpt_indexes/`

Contains the reusable NFCorpus 50-document FAISS index, its row-to-document
mapping, and manifest. These are generated by `medcpt.py`; they can be
recreated with `pipeline.py --rebuild-index`.

### `runs/`

- `nfcorpus-50-pipeline.txt`: consolidated small-slice report. Each stage
  contains its ranx metrics and TREC rows.
- `nfcorpus-bm25s.trec`, `scifact-bm25s.trec`,
  `trec-covid-bm25s.trec`: full-dataset BM25 benchmark run files.
- `nfcorpus-metrics.json`, `scifact-metrics.json`,
  `trec-covid-metrics.json`: BM25 benchmark settings and metrics.

Standalone BM25/MedCPT runs create additional `.trec` and metrics files in
this folder. The one-command pipeline intentionally keeps its intermediate
run files temporary and persists only its consolidated report.

## Setup and execution

The project README specifies Python 3.12. Install dependencies from the
workspace root:

```powershell
python -m pip install -r requirements.txt
```

Run all four pipelines in sequence with the default 50 documents:

```powershell
python pipeline.py --documents 50 --device cpu --batch-size 8
```

Select a single pipeline:

```powershell
python pipeline.py --documents 50 --bm25-only
python pipeline.py --documents 50 --medcpt-only --device cpu
python pipeline.py --documents 50 --rrf-only
python pipeline.py --documents 50 --cross-ranking-only --device cpu
```

BM25-only and MedCPT-only run just their respective retriever. RRF-only runs
BM25 and MedCPT before fusion. Cross-ranking-only runs BM25,
MedCPT, and RRF before reranking. These modes need no existing report or
intermediate runs. Each report includes metrics and rankings for every stage
executed by that mode. Without `--output`, all-stage runs write
`runs\nfcorpus-50-pipeline.txt`, while single-stage/targeted runs write a
mode-specific `*-only.txt` report.

To explicitly select the default all-stage mode, use `--all`:

```powershell
python pipeline.py --documents 50 --all --device cpu
```

Use CUDA where it is available:

```powershell
python pipeline.py --documents 50 --device cuda --batch-size 16
```

Choose a different number of documents and output path:

```powershell
python pipeline.py --documents 50 --rrf-only `
  --output runs\nfcorpus-50-rrf-only.txt
```

The run downloads MedCPT model files from Hugging Face if they are not
already cached locally; internet access may be required on the first run.
PyTorch CUDA availability depends on the installed PyTorch build and local
GPU drivers.

## Current validation and limitations

- The one-command 50-document run completed and generated
  `runs/nfcorpus-50-pipeline.txt`.
- That report records a 50-document slice, 43 relevant documents, 7
  background documents, and 67 selected-query qrel judgments.
- The saved report records 10 evaluated queries. A fresh slice build targets
  12 queries by default and can select a different count (minimum 10) if the
  gold-document quota requires it; query count is therefore recorded per run,
  not assumed constant.
- Its recorded nDCG@10 / MRR@10 / Recall@100 values are BM25:
  `0.48704 / 0.46667 / 1.00000`; MedCPT:
  `0.57463 / 0.62667 / 1.00000`; RRF:
  `0.55479 / 0.51444 / 1.00000`; cross-encoder:
  `0.53563 / 0.58667 / 1.00000`.
- Report metrics are smoke-test measurements; they are not comparable to
  full NFCorpus results because the corpus and query set are subsampled.
- The standalone BEIR BM25 runs exist for three benchmark collections.
  Their current implementation uses bm25s; the master README's intended
  Pyserini benchmark path is not implemented here.
- Full 3,633-document MedCPT evaluation, the planned large PubMed indexing,
  a shared `search()` API, temporal cutoffs, ablations, and component latency
  analysis remain future WS2 work.
- RRF and cross-encoder remain separate source modules and can be run
  independently, while `pipeline.py` orchestrates all stages.

The current focused test suite has five tests. Re-run it after changes with
the unittest command above.
