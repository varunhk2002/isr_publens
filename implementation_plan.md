# PubLens Workstream 2: Retrieval Engine Implementation Plan

This document is the detailed execution plan for Workstream 2 (WS2). It is
formatted as a Markdown README so it can also serve as the retrieval-engine
handoff and status guide.

## 1. Purpose and Scope

PubLens retrieves biomedical literature for a question and supplies ranked
abstracts to the overview and evidence-verification workstreams. WS2 owns the
retrieval side of that workflow:

1. Index the frozen article corpus supplied by WS1.
2. Retrieve candidates with sparse BM25 and dense MedCPT.
3. Fuse candidate rankings with Reciprocal Rank Fusion (RRF).
4. Rerank fused candidates with the MedCPT cross-encoder.
5. Expose a stable `search()` API to WS3 and WS4.
6. Produce run files, ablations, and latency measurements for evaluation.

WS2 does not own corpus construction, PubMed Best Match, overview generation,
or NLI verification. It consumes WS1's frozen data and supplies retrieval runs
and ranked article records to the other workstreams.

### Core retrieval flow

```text
Question
  -> BM25 (bm25s) top 1,000 candidates
  -> MedCPT query encoder + exact FAISS top 1,000 candidates
  -> RRF (k = 60), retain top 100
  -> MedCPT cross-encoder reranks up to 100 candidates
  -> search() returns ranked article records
  -> WS3 receives top 8 abstracts for an overview
```

### Decisions and constraints

- Use **bm25s** for sparse retrieval. It is the selected implementation; it
  does not require Pyserini or Java.
- Use MedCPT's 768-dimensional article and query encoders.
- Use normalized float32 vectors with FAISS `IndexFlatIP` for exact
  inner-product retrieval. Normalization makes inner product equivalent to
  cosine similarity.
- Use RRF with `k = 60`, merging up to 1,000 candidates from each retriever.
- Use the MedCPT cross-encoder to rerank the top 100 fused candidates.
- The target production corpus is approximately 400,000 PubMed abstracts.
- The current development machine has CPU-only PyTorch and limited free RAM.
  Small CPU smoke tests are appropriate locally; full-scale MedCPT encoding
  should run on an available GPU (for example, HPRC, Colab, or Kaggle).
- Preserve the agreed WS1/WS2/WS3 data contract. Do not silently substitute
  BEIR IDs for PubMed PMIDs or omit required metadata.

## 2. Current Status Snapshot

This status records the files and outputs currently present in the workspace.

| Area | Status | Evidence / remaining work |
| --- | --- | --- |
| BM25 implementation | Implemented with bm25s | `bm25.py` builds and reuses local title/text indexes. |
| BEIR BM25 runs | Generated for all three collections | TREC runs and metric JSON files are under `runs/`. |
| BM25 comparison | Partially validated | TREC-COVID nDCG@10: 0.65734 vs. 0.6565 published; NFCorpus: 0.32973 vs. 0.3250; SciFact: 0.68765 vs. 0.6652. This implementation uses bm25s, while the master plan specifies Pyserini; document this implementation deviation and investigate the SciFact difference before claiming reproduction. |
| MedCPT trial | 50-document gold slice and one-command runner executed | NFCorpus slice: 10 queries, 43 relevant documents, 7 background documents, and 67 qrel judgments. All slice queries retain their gold documents and qrels. |
| Full MedCPT NFCorpus run | Not complete | The MedCPT encoder has run only on small slices, not all 3,633 NFCorpus documents. The full-corpus MedCPT index/run and benchmark metrics remain outstanding. |
| WS1 PubMed corpus integration | Blocked on input | `corpus.jsonl` v1, `queries.tsv`, and BioASQ qrels are not present in the workspace. |
| PubMed corpus BM25/FAISS indexes | Not started | Requires WS1's frozen corpus. |
| RRF and cross-encoder | Implemented as independent ranking stages and wired into `pipeline.py` | One command runs BM25, MedCPT, RRF, then cross-encoder reranking sequentially. RRF and reranker candidate depths match the selected slice size. |
| Consolidated run artifact | Implemented and generated | `runs/nfcorpus-50-pipeline.txt` contains the slice configuration, per-stage metrics, and all four TREC-format ranking outputs; intermediate runs and slice files are temporary. CPU execution took about 7.5 minutes for this run. |
| Shared `search()` API | Not implemented | Benchmark scripts exist, but no common metadata-returning API is available yet. |
| Ablations and latency | Not started | Measure after the pipeline stages and evaluation inputs are available. |

### Existing benchmark outputs

- `runs/trec-covid-bm25s.trec` and `runs/trec-covid-metrics.json`
- `runs/nfcorpus-bm25s.trec` and `runs/nfcorpus-metrics.json`
- `runs/scifact-bm25s.trec` and `runs/scifact-metrics.json`
- `runs/nfcorpus-50-pipeline.txt` (10-query, 50-document end-to-end smoke
  run; contains BM25, MedCPT, RRF, and cross-encoder TREC rows and metrics)

The 50-document run's nDCG@10 / MRR@10 / Recall@100 were:

| Stage | nDCG@10 | MRR@10 | Recall@100 |
| --- | ---: | ---: | ---: |
| BM25 | 0.48704 | 0.46667 | 1.00000 |
| MedCPT | 0.57463 | 0.62667 | 1.00000 |
| RRF | 0.55479 | 0.51444 | 1.00000 |
| Cross-encoder | 0.53563 | 0.58667 | 1.00000 |

Small-slice outputs are smoke-test results, not full-corpus BEIR benchmark
results. The individual BM25, MedCPT, RRF, and cross-encoder scripts remain
available for isolated stage runs.

## 3. Inputs and Frozen Interfaces

### WS1 inputs

WS2 needs the following versioned artifacts from WS1:

| File | Required fields / format | Purpose |
| --- | --- | --- |
| `corpus.jsonl` | One JSON object per article with `pmid`, `title`, `abstract`, `year`, `mesh`, and `source` | Frozen searchable corpus. `source` is one of `gold`, `neighbor`, `background`, or `demo`. |
| `queries.tsv` | `qid`, `text`, `cutoff_year`, and `split` | Evaluation and demo questions with temporal limits. |
| `qrels.txt` | TREC-style `qid 0 pmid relevance` rows | Relevance judgments for metric calculations. |

Before indexing, validate that:

- Every corpus row is valid JSON and includes the required keys.
- PMIDs are unique and treated as strings.
- Titles and abstracts are strings; records without abstracts follow WS1's
  documented policy.
- `year` can be normalized to an integer or explicitly represented as
  unknown. Unknown-year behavior under a cutoff must be documented.
- `mesh` is represented consistently (for example, a list of strings).
- `source` contains only the agreed values.
- Query IDs are unique, query text is non-empty, and the declared splits are
  recognized.
- Every qrel references a known query ID. Report judgments whose PMID is
  absent from the frozen corpus.
- The corpus version and a content hash are recorded in index metadata so
  run files can be traced to the exact input.

Do not alter WS1's frozen corpus in WS2. If a data issue is found, report it
to WS1 and wait for an explicitly versioned replacement.

### WS2-to-WS3/WS4 `search()` contract

```python
search(query: str, cutoff_year: int | None = None, k: int = 100) -> list[dict]
```

Each returned hit has this shape:

```python
{
    "pmid": "12345678",
    "title": "Article title",
    "abstract": "Article abstract",
    "year": 2022,
    "mesh": ["Example heading"],
    "score": 0.1234,
}
```

Contract details:

- Results are sorted by descending final retrieval score and have unique PMIDs.
- Return no more than `k` hits. An empty result is a valid result if nothing
  matches the query or cutoff.
- `cutoff_year=None` means no publication-year restriction.
- If a cutoff is supplied, articles later than the cutoff must not be returned.
  Define and test how records with unknown years are treated; default to
  excluding unknown-year records when a cutoff is active.
- Preserve the article metadata from `corpus.jsonl`; do not make WS3 reload
  or reconstruct it from index positions.
- Raise clear errors for malformed queries, invalid `k`, missing index files,
  incompatible index manifests, or unavailable model files. Do not silently
  fall back to another retrieval configuration.
- Load model and index resources once per process where possible, rather than
  reloading them for each query.

## 4. Phase 1: Environment and BEIR Component Validation (Gate 0)

### Step 1.1: Environment

- [x] Install `bm25s`, `ir_datasets`, FAISS, Transformers, PyTorch, and `ranx`.
- [x] Verify the local MedCPT model-loading and FAISS libraries.
- [ ] Record the reproducible Python environment and supported package versions.
- [ ] Secure a GPU environment for full MedCPT encoding and record how to run
  the job there.
- [ ] Verify NCBI API access if WS2 needs it; corpus retrieval itself remains
  WS1's responsibility.

### Step 1.2: BM25 BEIR runs

Collections and expected sizes:

| Collection | Documents | Queries | Dataset ID |
| --- | ---: | ---: | --- |
| TREC-COVID | 171,332 | 50 | `beir/trec-covid` |
| NFCorpus | 3,633 | 323 | `beir/nfcorpus/test` |
| SciFact | 5,183 | 300 | `beir/scifact/test` |

For each collection:

1. Load documents, queries, and qrels using `ir_datasets`.
2. Build/reuse a local bm25s index with separate title and text fields.
3. Record the BM25 scoring parameters, tokenization, stopword, stemming, and
   field-combination settings in the index manifest and result summary.
4. Retrieve up to 1,000 candidates for every query.
5. Write TREC run rows as `qid Q0 docid rank score tag`.
6. Evaluate `MRR@10`, `nDCG@10`, and `Recall@100` using the benchmark qrels.
7. Compare with published BM25 values. Document differences in dataset split,
   analyzer, field handling, score implementation, or metric convention rather
   than claiming equivalence without evidence.

Acceptance criteria:

- The expected number of queries appears in each run.
- Each query has 1,000 ranked rows when the collection has at least 1,000
  documents.
- Ranks are consecutive, scores parse as finite numbers, and document IDs are
  from the corresponding collection.
- Metric calculations are tested against a small known ranking.
- Configuration and measured metrics are saved alongside the run.
- Differences from published values are understood and reported.

### Step 1.3: MedCPT NFCorpus trial

The one-command smoke test defaults to a 50-document gold-preserving slice:

```powershell
python pipeline.py --documents 50 --device cpu
```

The pipeline runs BM25, MedCPT, RRF, and cross-encoder reranking in sequence,
then writes one consolidated text report. The query selector uses as many as
12 queries (at least 10), retaining all their qrels and positively judged
documents while reserving background documents. Run `python pipeline.py
--help` to select another corpus size or report path. This validates execution
on a deliberately limited corpus only. The full NFCorpus validation remains
outstanding; complete it when a suitable runtime is available:

```powershell
python medcpt.py --device cuda --batch-size 16 --rebuild-index
```

The full run must:

- Encode all 3,633 title/abstract pairs with
  `ncbi/MedCPT-Article-Encoder`, using the first-token representation and
  768-dimensional output.
- Encode all 323 questions with `ncbi/MedCPT-Query-Encoder`.
- L2-normalize document and query vectors, then search a FAISS
  `IndexFlatIP(768)`.
- Retrieve 1,000 documents per query and write a TREC run.
- Verify index size, vector dimensions, finite values, run row counts, and
  successful ranx metrics (`nDCG@10`, `MRR@10`, `Recall@100`).
- Record device, batch size, model IDs, index configuration, and metrics.

**Gate 0 exit:** BM25 BEIR runs are reproducible and implementation
differences from published values are documented; the dense path has passed
the full NFCorpus trial, or a clear GPU/resource blocker is recorded with the
small-slice pipeline as interim evidence.

## 5. Phase 2: WS1 Corpus Indexing and Hybrid Retrieval (Gate 1)

### Step 2.1: Integrate the frozen WS1 corpus

Start only after WS1 provides `corpus.jsonl` v1 and its metadata. Add a corpus
reader/validator and index-manifest format before building full indexes.

Index manifest should include:

- Corpus version and content hash.
- Number of records and unique PMIDs.
- bm25s and FAISS versions/configuration.
- MedCPT article model identifier/revision.
- Embedding dimension, normalization, and text truncation length.
- Index build timestamp and document-ID mapping location.

### Step 2.2: Build the sparse index

- Index title and abstract fields separately using bm25s.
- Use the agreed analyzer and keep its settings in the manifest.
- Preserve stable mapping from each index row/document ID to the original
  corpus record and PMID.
- Test searching a few known terms, empty/short queries, and no-hit cases.
- Save indexes so they can be loaded without rereading and re-tokenizing the
  corpus.

### Step 2.3: Build the dense index

- Encode each `[title, abstract]` pair with the MedCPT Article Encoder.
- Batch inputs and move model/vector data according to available memory.
- Persist embeddings in a resumable/checkpointed format where practical, so an
  interrupted 400K run does not require starting from zero.
- Normalize embeddings and add them to exact `faiss.IndexFlatIP(768)`.
- Save the FAISS index and stable row-to-PMID mapping.
- Verify `index.ntotal`, embedding shape, corpus hash, finite values, and
  successful load/search after saving.
- Plan for the approximately 1.2 GB raw float32 vector matrix for 400K x 768,
  plus model and runtime memory overhead.

If full encoding is too slow or exceeds local memory, run the indexing job on
the secured GPU system. Do not replace exact FAISS with approximate search
without recording and approving the change.

### Step 2.4: Implement candidate retrieval and RRF

For each query:

1. Apply the publication cutoff consistently to both candidate sources.
2. Retrieve up to 1,000 BM25 results and 1,000 MedCPT results.
3. Fuse document rankings using:

   ```text
   RRF(doc) = sum over retrievers of 1 / (k + rank(doc))
   ```

   Use `k = 60` and 1-based ranks.
4. Deduplicate by PMID, sort by descending RRF score, and keep the top 100
   candidates for reranking.
5. Handle candidates found by only one retriever and ties deterministically.
6. Track component timings and candidate overlap for diagnostics.

Test RRF independently with hand-constructed lists, including duplicate
documents, one-sided candidates, and ties.

### Step 2.5: Implement cross-encoder reranking

- Load the MedCPT Cross-Encoder model identified by the approved model card.
- Score `[question, title, abstract]` pairs for the fused top 100.
- Respect the model's 512-token pair limit and tokenizer truncation behavior.
- Batch pairs to fit GPU memory; use CPU only for small tests if necessary.
- Preserve the original candidate metadata and replace only the ranking score
  and order.
- Test output length, finite scores, deterministic ranking for a fixed model
  and input, and behavior on fewer than 100 candidates.

**Gate 1 exit:** Both indexes load from the frozen corpus; all four required
run configurations are generated; every run is attributable to a corpus
version and query split; artifacts are delivered to WS1.

## 6. Phase 3: Search API, Temporal Filters, Ablations (Gate 2)

### Step 3.1: Freeze and expose `search()`

Implement the agreed `search(query, cutoff_year=None, k=100)` interface over
the retrieval pipeline. Support at least:

- `mode="bm25"` for sparse-only results.
- `mode="dense"` for MedCPT-only results.
- `mode="hybrid"` for RRF results.
- `rerank=True` to apply the cross-encoder to the hybrid top 100.

Keep defaults simple and coordinate any public signature change with WS3/WS4.
The downstream default should return the final top 100; WS3 can request the
top 8 for overview context.

### Step 3.2: Enforce publication cutoffs

- Filter out documents whose publication year is later than `cutoff_year`.
- Apply the same rule to BM25, dense retrieval, fusion, and reranking; a
  post-filter that leaves too few candidates must trigger deeper retrieval
  or a documented short result, not introduce newer documents.
- Exclude unknown-year articles when a cutoff is active unless WS1 and WS2
  agree on another explicit policy.
- Add tests for documents before, on, after, and missing the cutoff year.
- Confirm PubMed Best Match and PubLens compare only PMIDs in the same allowed
  corpus subset for each BioASQ question.

### Step 3.3: Produce evaluation runs

Generate one TREC-format run per configuration:

1. BM25 only.
2. MedCPT dense only.
3. BM25 + MedCPT RRF.
4. RRF + MedCPT cross-encoder reranking.

Use the evaluation questions and qrels supplied by WS1. Include the
configuration, corpus version, and run tag in metadata. Deliver run files to
WS1 for `ranx` metrics and paired significance tests.

### Step 3.4: Ablations and performance profile

Measure the full pipeline and component ablations on the same query split:

- BM25 only.
- MedCPT dense only.
- Hybrid RRF without cross-encoder.
- Hybrid RRF with cross-encoder.
- Where meaningful, remove one retriever from the hybrid pipeline.

Report nDCG@10, MAP, Recall@100, and MRR@10 as specified by the shared
evaluation protocol. Record per-query and aggregate latency separately for:

- BM25 search.
- Query encoding.
- FAISS search.
- RRF fusion.
- Cross-encoder scoring.
- End-to-end `search()`.

Record device, batch size, warm-up behavior, corpus size, and timing method.
Use the same hardware and query set when comparing configurations.

**Gate 2 exit:** WS3/WS4 can call the frozen API, cutoff tests pass, evaluation
runs and ablations are reproducible, and component/end-to-end latency is
reported.

## 7. Phase 4: Optional Post-Freeze Experiments

Do these only after core retrieval and handoffs are stable:

1. Sweep cross-encoder candidate depths (20, 50, 100, 200).
2. Tune RRF `k` on dev data (for example, 10 through 100); do not tune on test.
3. Test MeSH query expansion for BM25.
4. Compare alternative rerankers such as LambdaMART or a listwise LLM.
5. Scale beyond 400K using approved/precomputed MedCPT embeddings.

For every experiment, record its question, dev-only tuning method, configuration,
run file, metrics, and latency. Do not replace the frozen core baseline.

## 8. WS2 Handoff Checklist

### Deliver to WS1

- [ ] Four TREC run files per evaluation dataset/split as required.
- [ ] Corpus and query identifiers preserved exactly.
- [ ] Run configuration and corpus version recorded.
- [ ] Metrics can be reproduced with WS1's shared `ranx` harness.
- [ ] Coverage, dropped candidates, and run-generation errors reported.

### Deliver to WS3 and WS4

- [ ] Stable `search(query, cutoff_year=None, k=100)` API.
- [ ] Ranked hits contain `pmid`, `title`, `abstract`, `year`, `mesh`, and
  `score`.
- [ ] A documented top-8 call example works for overview context.
- [ ] Index/model loading is reusable and failures are explicit.
- [ ] Cutoff and empty-result behavior are tested and documented.
- [ ] CPU smoke-test instructions and GPU production instructions are
  documented separately.

### Deliver to the project report

- [ ] BEIR component metrics with implementation/configuration notes.
- [ ] BioASQ run files and comparisons supplied to WS1.
- [ ] Ablation metrics and paired significance results from WS1.
- [ ] Latency by component and end to end.
- [ ] Known limitations and deviations from this plan.

## 9. Immediate Next Actions

The current blocking input is WS1's corpus and evaluation files. GPU access is
not required to prepare the integration code or validate the API contract.

1. Request `corpus.jsonl` v1, `queries.tsv`, and `qrels.txt` (or a small
   schema-valid fixture) from WS1.
2. Add corpus validation, stable PMID-to-index mapping, and index manifests.
3. Refactor the benchmark-specific BM25 and MedCPT code into reusable
   components without breaking the existing BEIR scripts.
4. Implement `search()` and its CPU tests using a small fixture and mock
   embedding/index components.
5. Once WS1 delivers the frozen corpus, integrate its data contract and queue
   the full dense encoding job for a GPU.

Do not start a full 400K dense encoding run until the corpus is frozen, the
row-to-PMID mapping and resumability plan are in place, and the GPU runtime is
confirmed.
