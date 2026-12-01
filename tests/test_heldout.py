import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import httpx
import numpy as np

from scripts import evaluate_heldout
from scripts.heldout_common import (answer_row, error_label, load_questions, mcnemar_exact, retrieval_row,
                                    system_metrics, wilson)
from scripts.heldout_report import render
from src.documents_loader import DocumentChunk
from src.generation import ABSTENTION, LocalGenerator
from src.vector_store import SearchMatch, VectorStore

SOURCE = "lecture.pdf"
ANSWERABLE = {"id": "h01", "category": "answerable", "question": "Which regression methods are listed?",
              "answerable": True, "relevant_pages": [{"source": SOURCE, "page": 2}],
              "required_patterns": ["Linear Regression"]}
MULTI = {"id": "h02", "category": "multi_page", "question": "What do pages two and three cover?",
         "answerable": True, "relevant_pages": [{"source": SOURCE, "page": 2}, {"source": SOURCE, "page": 3}],
         "required_patterns": ["Linear Regression", "cleaning"]}
NEAR = {"id": "h03", "category": "near_miss", "question": "What penalty does ridge regression use?",
        "answerable": False, "near_miss_page": {"source": SOURCE, "page": 2}}
MISSING = {"id": "h04", "category": "unanswerable", "question": "When is the exam?", "answerable": False}


def match(page: int, text: str) -> SearchMatch:
    return SearchMatch(DocumentChunk("doc", SOURCE, page, page, text), 1.0)


def write_jsonl(path: Path, cases: list) -> Path:
    path.write_text("\n".join(json.dumps(case) for case in cases) + "\n", encoding="utf-8")
    return path


class StatisticsTests(unittest.TestCase):
    def test_wilson_matches_reference_values(self):
        for (passed, total), (low, high) in {(5, 8): (0.3057, 0.8632), (0, 10): (0.0, 0.2775),
                                              (10, 10): (0.7225, 1.0), (3, 3): (0.4385, 1.0),
                                              (25, 50): (0.3664, 0.6336)}.items():
            interval = wilson(passed, total)
            self.assertAlmostEqual(interval[0], low, places=4)
            self.assertAlmostEqual(interval[1], high, places=4)

    def test_wilson_edge_cases(self):
        self.assertIsNone(wilson(0, 0))
        with self.assertRaises(ValueError):
            wilson(4, 3)

    def test_exact_mcnemar(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(0, 5), 0.0625)
        self.assertAlmostEqual(mcnemar_exact(2, 8), 0.109375)
        self.assertEqual(mcnemar_exact(3, 3), 1.0)


class QuestionValidationTests(unittest.TestCase):
    def test_valid_file_loads_all_categories(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_jsonl(Path(directory) / "q.jsonl", [ANSWERABLE, MULTI, NEAR, MISSING])
            self.assertEqual([case["id"] for case in load_questions(path, {SOURCE})], ["h01", "h02", "h03", "h04"])

    def test_invalid_cases_rejected(self):
        invalid = [
            {**ANSWERABLE, "id": "EXAMPLE_1"},
            {**ANSWERABLE, "question": "What is …?"},
            {**ANSWERABLE, "question": "TODO"},
            {**ANSWERABLE, "answerable": False},
            {**ANSWERABLE, "category": "easy"},
            {**ANSWERABLE, "required_patterns": []},
            {**ANSWERABLE, "required_patterns": ["("]},
            {**ANSWERABLE, "relevant_pages": [{"source": "other.pdf", "page": 2}]},
            {**ANSWERABLE, "relevant_pages": [{"source": SOURCE, "page": 0}]},
            {**ANSWERABLE, "relevant_page": []},
            {**MULTI, "relevant_pages": [{"source": SOURCE, "page": 2}]},
            {**MULTI, "relevant_pages": [{"source": SOURCE, "page": 2}, {"source": SOURCE, "page": 2}]},
            {k: v for k, v in NEAR.items() if k != "near_miss_page"},
            {**NEAR, "required_patterns": ["x"]},
            {**MISSING, "near_miss_page": {"source": SOURCE, "page": 1}},
            {**MISSING, "relevant_pages": [{"source": SOURCE, "page": 1}]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            for case in invalid:
                path = write_jsonl(Path(directory) / "q.jsonl", [case])
                with self.subTest(case=case), self.assertRaises(ValueError):
                    load_questions(path, {SOURCE})
            path = write_jsonl(Path(directory) / "q.jsonl", [ANSWERABLE, ANSWERABLE])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_questions(path, {SOURCE})
            (Path(directory) / "bad.jsonl").write_text("{not json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                load_questions(Path(directory) / "bad.jsonl")

    def test_template_cannot_be_run_as_questions(self):
        template = Path("evaluation/heldout/questions.template.jsonl")
        with self.assertRaisesRegex(ValueError, "template example"):
            load_questions(template)


class ScoringTests(unittest.TestCase):
    matches = [match(2, "Linear Regression"), match(5, "Unrelated")]

    def test_multi_page_retrieval_any_versus_all(self):
        row = retrieval_row(MULTI, self.matches)
        self.assertTrue(row["hit_any"])
        self.assertFalse(row["hit_all"])
        self.assertEqual(row["reciprocal_rank"], 1.0)
        self.assertTrue(retrieval_row(NEAR, self.matches)["near_miss_page_retrieved"])
        self.assertNotIn("text", json.dumps(row))

    def test_error_labels_follow_documented_order(self):
        hit = retrieval_row(ANSWERABLE, self.matches)
        miss = retrieval_row(ANSWERABLE, [match(9, "x")])
        passing = answer_row(ANSWERABLE, '"Linear Regression" [1]', self.matches, "evidence", {"outcome": "answered"})
        wrong = answer_row(ANSWERABLE, '"Unrelated" [2]', self.matches, "evidence", {"outcome": "answered"})
        refused = answer_row(ANSWERABLE, ABSTENTION, self.matches, "evidence", {"outcome": "review_rejected"})
        quote = answer_row(ANSWERABLE, ABSTENTION, self.matches, "evidence", {"outcome": "quote_check_failed"})
        self.assertIsNone(error_label(ANSWERABLE, "evidence", hit, passing, None))
        self.assertEqual(error_label(ANSWERABLE, "evidence", hit, None, "boom"), "operational_error")
        self.assertEqual(error_label(ANSWERABLE, "evidence", miss, refused, None), "retrieval_miss")
        self.assertEqual(error_label(ANSWERABLE, "evidence", hit, quote, None), "quote_check_failed")
        self.assertEqual(error_label(ANSWERABLE, "evidence", hit, refused, None), "right_page_wrongly_abstained")
        self.assertEqual(error_label(ANSWERABLE, "evidence", hit, wrong, None), "right_page_wrong_judgement")
        answered = answer_row(NEAR, '"Linear Regression" [1]', self.matches, "evidence", {"outcome": "answered"})
        self.assertEqual(error_label(NEAR, "evidence", {}, answered, None), "should_have_abstained")
        self.assertEqual(error_label(ANSWERABLE, "retrieval", miss, None, None), "retrieval_miss")
        self.assertIsNone(error_label(MISSING, "retrieval", {}, None, None))

    def test_alternative_pages_need_one_hit_but_multi_page_needs_all(self):
        alternatives = {**ANSWERABLE, "relevant_pages": [{"source": SOURCE, "page": 2},
                                                         {"source": SOURCE, "page": 3}]}
        partial = retrieval_row(alternatives, self.matches)
        self.assertFalse(partial["hit_all"])
        self.assertIsNone(error_label(alternatives, "retrieval", partial, None, None))
        wrong = answer_row(alternatives, '"Unrelated" [2]', self.matches, "evidence", {"outcome": "answered"})
        self.assertEqual(error_label(alternatives, "evidence", partial, wrong, None), "right_page_wrong_judgement")
        multi = retrieval_row(MULTI, self.matches)
        self.assertEqual(error_label(MULTI, "retrieval", multi, None, None), "retrieval_miss")

    def test_errors_stay_in_denominators(self):
        cases = [ANSWERABLE, MISSING]
        rows = [{"id": "h01", "category": "answerable", "retrieval": {}, "error": "server down",
                 "error_label": "operational_error"},
                {"id": "h04", "category": "unanswerable", "retrieval": {}, "error": None, "error_label": None,
                 "answer": answer_row(MISSING, ABSTENTION, [], "evidence", {"outcome": "review_rejected"})}]
        metrics = system_metrics(cases, rows, "evidence")
        self.assertEqual(metrics["pass_answerable"], (0, 1))
        self.assertEqual(metrics["retrieval_hit_any"], (0, 1))
        self.assertEqual(metrics["abstain_unanswerable"], (1, 1))
        self.assertEqual(metrics["pass_all"], (1, 2))
        self.assertEqual(metrics["operational_errors"], (1, 2))
        self.assertEqual(metrics["review_rejected"], (1, 1))


def server(selection: list[int], approve: bool):
    calls = []

    def handler(request):
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1]})
        calls.append(request)
        schema = json.loads(request.content)["response_format"]["schema"]["properties"]
        content = {"directly_answers_question": approve} if "directly_answers_question" in schema \
            else {"excerpt_ids": selection}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(content)},
                                                      "finish_reason": "stop"}]})
    return httpx.Client(transport=httpx.MockTransport(handler)), calls


class GeneratorTraceTests(unittest.TestCase):
    sources = [("lecture.pdf, page 2", "Linear Regression")]

    def test_trace_records_review_rejection_and_answers(self):
        client, calls = server([1], approve=False)
        with client:
            generator = LocalGenerator(client=client)
            self.assertEqual(generator.generate("q", self.sources), ABSTENTION)
        self.assertEqual(generator.last_trace["outcome"], "review_rejected")
        self.assertEqual(len(calls), 2)

    def test_no_review_ablation_skips_second_call(self):
        client, calls = server([1], approve=False)
        with client:
            generator = LocalGenerator(client=client, review=False)
            self.assertEqual(generator.generate("q", self.sources), '"Linear Regression" [1]')
        self.assertEqual(generator.last_trace["outcome"], "answered")
        self.assertEqual(len(calls), 1)

    def test_empty_selection_trace(self):
        client, _ = server([], approve=True)
        with client:
            generator = LocalGenerator(client=client)
            self.assertEqual(generator.generate("q", self.sources), ABSTENTION)
        self.assertEqual(generator.last_trace["outcome"], "empty_selection")

    def test_default_still_reviews(self):
        self.assertTrue(LocalGenerator().review)

    def test_cache_prompt_sent_only_when_set(self):
        for setting, expected in ((None, "absent"), (False, False)):
            client, calls = server([1], approve=True)
            with client:
                LocalGenerator(client=client, cache_prompt=setting).generate("q", self.sources)
            for call in calls:
                self.assertEqual(json.loads(call.content).get("cache_prompt", "absent"), expected)


class RunnerGuardTests(unittest.TestCase):
    def test_dirty_paths_parses_porcelain(self):
        self.assertEqual(evaluate_heldout.dirty_paths(" M src/rag.py\n?? new.txt\n"), ["src/rag.py", "new.txt"])
        self.assertEqual(evaluate_heldout.dirty_paths(""), [])

    def test_previous_runs_only_counts_official_runs_for_same_questions(self):
        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory)
            (runs / "a.json").write_text(json.dumps({"official": True, "questions": {"sha256": "x"}}))
            (runs / "b.json").write_text(json.dumps({"official": False, "questions": {"sha256": "x"}}))
            (runs / "c.json").write_text(json.dumps({"official": True, "questions": {"sha256": "y"}}))
            self.assertEqual(evaluate_heldout.previous_runs(runs, "x"), ["a.json"])

    def test_dirty_tree_blocks_official_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.json"
            corpus.write_text(json.dumps({"documents": [{"source": SOURCE, "sha256": "doc", "chunks": 1}]}))
            questions = write_jsonl(root / "q.jsonl", [ANSWERABLE])
            git = Mock(side_effect=lambda *a: "abc\n" if a[0] == "rev-parse" else " M src/rag.py\n")
            with patch.object(evaluate_heldout, "git", git), self.assertRaisesRegex(ValueError, "clean"):
                evaluate_heldout.main(["--questions", str(questions), "--corpus", str(corpus), "run"])

    def test_dry_run_requires_separate_directory(self):
        with self.assertRaisesRegex(ValueError, "separate"):
            evaluate_heldout.main(["run", "--dry-run"])

    def test_existing_official_run_blocks_repeat_without_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.json"
            corpus.write_text(json.dumps({"documents": [{"source": SOURCE, "sha256": "doc", "chunks": 1}]}))
            questions = write_jsonl(root / "q.jsonl", [ANSWERABLE])
            runs = root / "runs"
            runs.mkdir()
            (runs / "old.json").write_text(json.dumps({"official": True, "questions": {
                "sha256": evaluate_heldout.sha256(questions)}}))
            git = Mock(side_effect=lambda *a: {"rev-parse": "abc\n", "status": "", "ls-files": "q.jsonl\n"}[a[0]])
            with patch.object(evaluate_heldout, "git", git), self.assertRaisesRegex(ValueError, "once"):
                evaluate_heldout.main(["--questions", str(questions), "--corpus", str(corpus),
                                       "run", "--runs-dir", str(runs)])

    def test_dry_run_end_to_end_with_mocks_and_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = root / "index.sqlite3"
            store = VectorStore(index)
            try:
                store.add_document([DocumentChunk("doc", SOURCE, 2, 0, "Linear Regression")],
                                   np.array([[1, 0]]), "model-a")
            finally:
                store.close()
            corpus = root / "corpus.json"
            corpus.write_text(json.dumps({"documents": [{"source": SOURCE, "sha256": "doc", "chunks": 1}]}))
            questions = write_jsonl(root / "q.jsonl", [ANSWERABLE, NEAR, MISSING])
            embedder = Mock(identity="model-a")
            embedder.encode.return_value = np.array([[1, 0]])

            def generator(*args, answer_mode="evidence", review=True, cache_prompt=None, **kwargs):
                self.assertIs(cache_prompt, False)
                fake = Mock(last_trace={"outcome": "answered"})
                fake.generate.return_value = ('Linear Regression [1]' if answer_mode == "draft"
                                              else '"Linear Regression" [1]')
                return fake

            with patch.object(evaluate_heldout, "LocalEmbeddings", return_value=embedder), \
                    patch.object(evaluate_heldout, "LocalGenerator", side_effect=generator), \
                    patch.object(evaluate_heldout, "preflight_server", return_value={"data": []}), \
                    patch.object(evaluate_heldout, "git", return_value="abc\n"), patch("builtins.print"):
                code = evaluate_heldout.main([
                    "--questions", str(questions), "--corpus", str(corpus), "--index", str(index),
                    "--embedding-model", str(root / "m"), "--generation-model-dir", str(root / "g"),
                    "run", "--dry-run", "--runs-dir", str(root / "runs"), "--private-dir", str(root / "private"),
                    "--server-key-file", str(root / "key")])
            self.assertEqual(code, 0)
            summary_path = next((root / "runs").glob("*.json"))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertFalse(summary["official"])
            self.assertNotIn("Linear Regression", json.dumps(summary["results"]))
            evidence = summary["results"]["evidence"]["metrics"]
            self.assertEqual(evidence["pass_answerable"], [1, 1])
            self.assertEqual(evidence["abstain_near_miss"], [0, 1])
            labels = {row["id"]: row["error_label"] for row in summary["results"]["evidence"]["cases"]}
            self.assertEqual(labels, {"h01": None, "h03": "should_have_abstained", "h04": "should_have_abstained"})
            report = render(summary)
            self.assertIn("UNOFFICIAL DRY RUN", report)
            self.assertIn("1/1 (100%) [21, 100]", report)
            self.assertIn("never abstains (by construction)", report)
            summary["results"]["evidence"]["metrics"]["pass_all"] = [3, 3]
            with self.assertRaisesRegex(ValueError, "differ"):
                render(summary)


if __name__ == "__main__":
    unittest.main()
