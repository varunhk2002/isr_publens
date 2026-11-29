import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from cross_encoder import rerank
from dataset_slice import build_slice, load_slice
from pipeline import (
    STAGES,
    default_output_path,
    main,
    read_report_run,
    render_report,
)
from rrf import fuse_runs


class FakeTokens(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, queries, passages, **kwargs):
        scores_by_passage = {"Title 0 Text 0": 0.1, "Title 1 Text 1": 0.9}
        return FakeTokens(
            scores=torch.tensor([scores_by_passage[passage] for passage in passages])
        )


class FakeCrossEncoder:
    def eval(self):
        return self

    def __call__(self, scores):
        return SimpleNamespace(
            logits=torch.stack((torch.zeros_like(scores), scores), dim=1)
        )


class FakeDataset:
    def __init__(self):
        self.documents = [
            SimpleNamespace(doc_id=f"doc-{index}", title=f"Title {index}", text=f"Text {index}")
            for index in range(120)
        ]
        self.queries = [
            SimpleNamespace(query_id=f"q-{index:02}", text=f"Question {index}")
            for index in range(15)
        ]
        self.qrels = []
        for index in range(15):
            self.qrels.append(
                SimpleNamespace(
                    query_id=f"q-{index:02}",
                    doc_id=f"doc-{index}",
                    relevance=2,
                )
            )
            self.qrels.append(
                SimpleNamespace(
                    query_id=f"q-{index:02}",
                    doc_id="doc-119",
                    relevance=0,
                )
            )

    def queries_iter(self):
        return iter(self.queries)

    def qrels_iter(self):
        return iter(self.qrels)

    def docs_iter(self):
        return iter(self.documents)


class DatasetSliceTests(unittest.TestCase):
    def test_builds_exact_gold_preserving_slice(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "slice"
            with patch("dataset_slice.ir_datasets.load", return_value=FakeDataset()):
                build_slice("fake/dataset", output_dir, 100, 12)

            documents, queries, qrels, manifest = load_slice(output_dir)
            self.assertEqual(len(documents), 100)
            self.assertEqual(len(queries), 12)
            self.assertEqual(manifest["relevant_documents"], 12)
            self.assertEqual(manifest["background_documents"], 88)
            self.assertTrue(
                all(
                    f"doc-{index}" in {doc["doc_id"] for doc in documents}
                    for index in range(12)
                )
            )
            self.assertEqual(qrels["q-00"]["doc-119"], 0)
            self.assertEqual(json.loads((output_dir / "qrels.json").read_text()), qrels)

    def test_builds_fifty_document_slice_with_full_selected_query_qrels(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "slice"
            with patch("dataset_slice.ir_datasets.load", return_value=FakeDataset()):
                build_slice("fake/dataset", output_dir, 50, 12)

            documents, queries, qrels, manifest = load_slice(output_dir)
            self.assertEqual(len(documents), 50)
            self.assertEqual(len(queries), 12)
            self.assertEqual(manifest["relevant_documents"], 12)
            self.assertEqual(manifest["background_documents"], 38)
            self.assertEqual(manifest["qrel_judgments"], 24)
            self.assertTrue(
                all(
                    f"doc-{index}" in {doc["doc_id"] for doc in documents}
                    for index in range(12)
                )
            )
            self.assertEqual(qrels["q-00"]["doc-119"], 0)


class ReciprocalRankFusionTests(unittest.TestCase):
    def test_combines_scores_and_limits_output_depth(self):
        fused = fuse_runs(
            {
                "q1": [
                    {"doc_id": "d1", "rank": 1},
                    {"doc_id": "d2", "rank": 2},
                ]
            },
            {
                "q1": [
                    {"doc_id": "d2", "rank": 1},
                    {"doc_id": "d3", "rank": 2},
                ]
            },
            rrf_k=60,
            top_k=2,
        )

        self.assertEqual([row["doc_id"] for row in fused["q1"]], ["d2", "d1"])
        self.assertAlmostEqual(fused["q1"][0]["score"], 1 / 61 + 1 / 62)
        self.assertAlmostEqual(fused["q1"][1]["score"], 1 / 61)


class CrossEncoderTests(unittest.TestCase):
    def test_reranks_only_the_configured_candidate_depth(self):
        run = {
            "q1": [
                {"doc_id": "d0", "rank": 1, "score": 0.03},
                {"doc_id": "d1", "rank": 2, "score": 0.02},
                {"doc_id": "d2", "rank": 3, "score": 0.01},
            ]
        }
        documents = [
            {"doc_id": "d0", "title": "Title 0", "text": "Text 0"},
            {"doc_id": "d1", "title": "Title 1", "text": "Text 1"},
            {"doc_id": "d2", "title": "Title 2", "text": "Text 2"},
        ]
        result = rerank(
            run,
            {"q1": "Question"},
            documents,
            FakeCrossEncoder(),
            FakeTokenizer(),
            torch.device("cpu"),
            top_k=2,
            batch_size=2,
        )

        self.assertEqual(
            [row["doc_id"] for row in result["q1"]],
            ["d1", "d0"],
        )


class PipelineReportTests(unittest.TestCase):
    def test_report_contains_all_stages_metrics_and_run_rows(self):
        runs = {
            stage: [f"q1 Q0 d1 1 0.5 {stage.lower()}"]
            for stage in STAGES
        }
        metrics = {
            stage: {"ndcg@10": 1.0, "mrr@10": 1.0, "recall@100": 1.0}
            for stage in STAGES
        }
        report = render_report(
            "beir/nfcorpus/test",
            {
                "documents": 50,
                "queries": 10,
                "relevant_documents": 42,
                "background_documents": 8,
                "qrel_judgments": 100,
            },
            runs,
            metrics,
            elapsed_seconds=1.0,
            rrf_k=60,
        )

        for stage in STAGES:
            self.assertIn(f"===== {stage} =====", report)
            self.assertIn(runs[stage][0], report)
        metrics_position = report.index("===== Metrics summary =====")
        details_position = report.index("===== Run details =====")
        first_run_position = report.index("TREC run rows:")
        self.assertLess(metrics_position, details_position)
        self.assertLess(details_position, first_run_position)
        self.assertIn("| BM25 | 1.00000 | 1.00000 | 1.00000 |", report)
        self.assertNotIn('"ndcg@10"', report)
        self.assertIn("Background documents: 8", report)

    def test_reads_stage_run_from_report_and_ignores_section_spacing(self):
        runs = {
            "BM25": ["q1 Q0 d1 1 0.5 bm25"],
            "MedCPT": ["q1 Q0 d2 1 0.4 medcpt"],
            "RRF": ["q1 Q0 d1 1 0.9 rrf"],
            "Cross-encoder": ["q1 Q0 d2 1 0.8 cross-encoder"],
        }
        metrics = {
            stage: {"ndcg@10": 1.0, "mrr@10": 1.0, "recall@100": 1.0}
            for stage in STAGES
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            report_path = Path(temporary_directory) / "pipeline.txt"
            report_path.write_text(
                render_report(
                    "beir/nfcorpus/test",
                    {
                        "documents": 50,
                        "queries": 10,
                        "relevant_documents": 42,
                        "background_documents": 8,
                        "qrel_judgments": 100,
                    },
                    runs,
                    metrics,
                    elapsed_seconds=1.0,
                    rrf_k=60,
                ),
                encoding="utf-8",
            )

            parsed = read_report_run(report_path, "RRF")

        self.assertEqual(
            parsed,
            {"q1": [{"doc_id": "d1", "rank": 1, "score": 0.9}]},
        )

    def test_single_stage_report_contains_only_selected_pipeline(self):
        report = render_report(
            "beir/nfcorpus/test",
            {
                "documents": 50,
                "queries": 10,
                "relevant_documents": 42,
                "background_documents": 8,
                "qrel_judgments": 100,
            },
            {"BM25": ["q1 Q0 d1 1 0.5 bm25"]},
            {"BM25": {"ndcg@10": 1.0, "mrr@10": 1.0, "recall@100": 1.0}},
            elapsed_seconds=1.0,
            rrf_k=60,
            stages=("BM25",),
        )

        self.assertIn("| BM25 | 1.00000 | 1.00000 | 1.00000 |", report)
        self.assertIn("===== BM25 =====", report)
        self.assertNotIn("===== MedCPT =====", report)
        self.assertNotIn("===== RRF =====", report)
        self.assertNotIn("===== Cross-encoder =====", report)

    def test_stage_only_output_does_not_replace_full_pipeline_report(self):
        self.assertEqual(
            default_output_path(50, "all").name,
            "nfcorpus-50-pipeline.txt",
        )
        self.assertEqual(
            default_output_path(50, "BM25").name,
            "nfcorpus-50-bm25-only.txt",
        )

    def test_cli_flags_dispatch_only_the_selected_stage(self):
        flags_and_stages = (
            ("--bm25-only", ("BM25",)),
            ("--medcpt-only", ("MedCPT",)),
            ("--rrf-only", ("RRF",)),
            ("--cross-ranking-only", ("Cross-encoder",)),
            ("--all", STAGES),
        )
        for flag, stages in flags_and_stages:
            with self.subTest(flag=flag):
                with patch("sys.argv", ["pipeline.py", "--documents", "50", flag]):
                    with patch("pipeline.execute_pipeline") as execute:
                        main()
                self.assertEqual(execute.call_args.kwargs["stages"], stages)


if __name__ == "__main__":
    unittest.main()
