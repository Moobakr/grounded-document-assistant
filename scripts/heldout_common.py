"""Shared held-out evaluation logic: question validation, per-case scoring, error labels, statistics.

Nothing here is tuned on held-out data. Scoring reuses the development evaluator's checks.
"""

import json
from math import comb, sqrt
from pathlib import Path
import re

from scripts.evaluate import relevant, score_answer
from src.generation import ABSTENTION

CATEGORIES = ("answerable", "multi_page", "near_miss", "unanswerable")
ANSWERABLE_CATEGORIES = ("answerable", "multi_page")
SYSTEMS = ("retrieval", "draft", "evidence_no_review", "evidence")
SYSTEM_LABELS = {
    "retrieval": "Retrieval only",
    "draft": "Free-form draft",
    "evidence_no_review": "Evidence, no review",
    "evidence": "Evidence + review (default)",
}
GENERATING_SYSTEMS = SYSTEMS[1:]
# Ordered: a failed case receives the first label whose condition holds (see PROTOCOL.md).
ERROR_LABELS = ("operational_error", "retrieval_miss", "quote_check_failed",
                "right_page_wrongly_abstained", "right_page_wrong_judgement", "should_have_abstained")
ALLOWED_KEYS = {"id", "category", "question", "answerable", "relevant_pages", "required_patterns",
                "forbidden_patterns", "near_miss_page", "reference_answer", "notes"}
PLACEHOLDER = re.compile(r"…|\.\.\.|\bTODO\b|\bTBD\b|<[^>]*>", re.IGNORECASE)
Z95 = 1.959963984540054


def _page(reference, where: str, corpus_sources: set[str] | None) -> tuple[str, int]:
    if (not isinstance(reference, dict) or set(reference) != {"source", "page"}
            or not isinstance(reference["source"], str) or type(reference["page"]) is not int
            or reference["page"] < 1):
        raise ValueError(f"{where}: a page needs exactly a source filename and a positive PDF page.")
    if corpus_sources is not None and reference["source"] not in corpus_sources:
        raise ValueError(f"{where}: source {reference['source']!r} is not in the frozen corpus.")
    return reference["source"], reference["page"]


def _patterns(case: dict, field: str, where: str) -> list[str]:
    values = case.get(field, [])
    if not isinstance(values, list) or not all(isinstance(value, str) and value.strip() for value in values):
        raise ValueError(f"{where}: {field} must be a list of nonempty regex strings.")
    for value in values:
        try:
            re.compile(value, re.IGNORECASE)
        except re.error as error:
            raise ValueError(f"{where}: invalid regex {value!r}: {error}") from error
    return values


def validate_case(case, where: str, corpus_sources: set[str] | None = None) -> dict:
    if not isinstance(case, dict):
        raise ValueError(f"{where}: each line must be a JSON object.")
    unknown = set(case) - ALLOWED_KEYS
    if unknown:
        raise ValueError(f"{where}: unknown fields {sorted(unknown)} (check spelling).")
    if not isinstance(case.get("id"), str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", case["id"]):
        raise ValueError(f"{where}: id must be letters, digits, '_', '-' or '.'.")
    if case["id"].lower().startswith("example"):
        raise ValueError(f"{where}: template example {case['id']!r} must be replaced by a real case.")
    category = case.get("category")
    if category not in CATEGORIES:
        raise ValueError(f"{where}: category must be one of {', '.join(CATEGORIES)}.")
    question = case.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"{where}: question must be nonempty text.")
    if PLACEHOLDER.search(question):
        raise ValueError(f"{where}: question still contains a placeholder.")
    if type(case.get("answerable")) is not bool or case["answerable"] != (category in ANSWERABLE_CATEGORIES):
        raise ValueError(f"{where}: answerable must be true for answerable/multi_page and false otherwise.")
    for field in ("reference_answer", "notes"):
        if field in case and not isinstance(case[field], str):
            raise ValueError(f"{where}: {field} must be text.")
    required = _patterns(case, "required_patterns", where)
    _patterns(case, "forbidden_patterns", where)
    if case["answerable"]:
        pages = case.get("relevant_pages")
        if not isinstance(pages, list) or not pages:
            raise ValueError(f"{where}: answerable cases need relevant_pages.")
        distinct = {_page(page, where, corpus_sources) for page in pages}
        if len(distinct) != len(pages):
            raise ValueError(f"{where}: relevant_pages contains a duplicate page.")
        if not required:
            raise ValueError(f"{where}: answerable cases need required_patterns.")
        if category == "multi_page" and len(distinct) < 2:
            raise ValueError(f"{where}: multi_page cases need at least two distinct relevant pages.")
        if "near_miss_page" in case:
            raise ValueError(f"{where}: near_miss_page is only for near_miss cases.")
    else:
        if "relevant_pages" in case or required:
            raise ValueError(f"{where}: unanswerable/near_miss cases must not have relevant_pages "
                             "or required_patterns.")
        if category == "near_miss":
            if "near_miss_page" not in case:
                raise ValueError(f"{where}: near_miss cases need near_miss_page (the tempting page).")
            _page(case["near_miss_page"], where, corpus_sources)
        elif "near_miss_page" in case:
            raise ValueError(f"{where}: near_miss_page is only for near_miss cases.")
    return case


def load_questions(path: Path, corpus_sources: set[str] | None = None) -> list[dict]:
    cases, seen = [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path.name} line {number}"
        try:
            case = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{where}: invalid JSON ({error.msg}).") from error
        validate_case(case, where, corpus_sources)
        if case["id"] in seen:
            raise ValueError(f"{where}: duplicate id {case['id']!r}.")
        seen.add(case["id"])
        cases.append(case)
    if not cases:
        raise ValueError(f"{path} contains no cases.")
    return cases


def retrieval_row(case: dict, matches: list) -> dict:
    """Page-level retrieval facts for one case; no corpus text is stored here."""
    row = {"retrieved_pages": [[match.chunk.source, match.chunk.page] for match in matches]}
    if case["answerable"]:
        ranks = [rank for rank, match in enumerate(matches, 1) if relevant(case, match)]
        labelled = {(page["source"], page["page"]) for page in case["relevant_pages"]}
        found = {(match.chunk.source, match.chunk.page) for match in matches} & labelled
        row.update(hit_any=bool(ranks), hit_all=found == labelled,
                   reciprocal_rank=1 / ranks[0] if ranks else 0.0,
                   labelled_pages_found=len(found), labelled_pages=len(labelled))
    elif case["category"] == "near_miss":
        tempting = case["near_miss_page"]
        row["near_miss_page_retrieved"] = any(
            match.chunk.source == tempting["source"] and match.chunk.page == tempting["page"] for match in matches)
    return row


def answer_row(case: dict, text: str, matches: list, system: str, trace: dict | None) -> dict:
    mode = "draft" if system == "draft" else "evidence"
    checks = score_answer(case, text, matches, mode)
    return {"abstained": text == ABSTENTION, "pass": checks["answer_check_pass"],
            "outcome": (trace or {}).get("outcome"), "checks": checks}


def retrieved_enough(case: dict, retrieval: dict) -> bool:
    """Single-page cases list alternative pages (any suffices); multi-page cases need every page."""
    return retrieval["hit_all"] if case["category"] == "multi_page" else retrieval["hit_any"]


def error_label(case: dict, system: str, retrieval: dict, answer: dict | None, error: str | None):
    """Return None for a passing case, otherwise the first applicable label in ERROR_LABELS order."""
    if error is not None:
        return "operational_error"
    if system == "retrieval":
        if case["answerable"] and not retrieved_enough(case, retrieval):
            return "retrieval_miss"
        return None
    if answer["pass"]:
        return None
    if not case["answerable"]:
        return "should_have_abstained"
    if not retrieved_enough(case, retrieval):
        return "retrieval_miss"
    if answer["outcome"] == "quote_check_failed":
        return "quote_check_failed"
    if answer["abstained"]:
        return "right_page_wrongly_abstained"
    return "right_page_wrong_judgement"


def wilson(passed: int, total: int, z: float = Z95):
    """Wilson score interval for a binomial proportion; None when there are no trials."""
    if total == 0:
        return None
    if not 0 <= passed <= total:
        raise ValueError("passed must be between 0 and total.")
    p = passed / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    discordant = only_first + only_second
    if discordant == 0:
        return 1.0
    tail = sum(comb(discordant, i) for i in range(min(only_first, only_second) + 1)) / 2 ** discordant
    return min(1.0, 2 * tail)


def count(rows: list[dict], predicate, condition=lambda row: True) -> tuple[int, int]:
    selected = [row for row in rows if condition(row)]
    return sum(bool(predicate(row)) for row in selected), len(selected)


def system_metrics(cases: list[dict], rows: list[dict], system: str) -> dict:
    """Counts (passed, total) for one system. Operational errors stay in every denominator as failures."""
    by_id = {case["id"]: case for case in cases}
    category = lambda name: (lambda row: by_id[row["id"]]["category"] == name)
    answerable = lambda row: by_id[row["id"]]["answerable"]
    retrieval = lambda row: row.get("retrieval") or {}
    metrics = {
        "retrieval_hit_any": count(rows, lambda row: retrieval(row).get("hit_any"), answerable),
        "retrieval_hit_all_multi_page": count(rows, lambda row: retrieval(row).get("hit_all"),
                                              category("multi_page")),
        "near_miss_page_retrieved": count(rows, lambda row: retrieval(row).get("near_miss_page_retrieved"),
                                          category("near_miss")),
        "operational_errors": count(rows, lambda row: row.get("error") is not None),
    }
    answerable_rows = [row for row in rows if answerable(row)]
    metrics["mean_reciprocal_rank"] = (
        round(sum(retrieval(row).get("reciprocal_rank", 0.0) for row in answerable_rows) / len(answerable_rows), 4)
        if answerable_rows else None)
    if system == "retrieval":
        return metrics
    answer = lambda row: row.get("answer") or {}
    metrics.update({
        "pass_answerable": count(rows, lambda row: answer(row).get("pass"), category("answerable")),
        "pass_multi_page": count(rows, lambda row: answer(row).get("pass"), category("multi_page")),
        "abstain_unanswerable": count(rows, lambda row: answer(row).get("abstained"), category("unanswerable")),
        "abstain_near_miss": count(rows, lambda row: answer(row).get("abstained"), category("near_miss")),
        "false_abstention": count(rows, lambda row: answer(row).get("abstained"), answerable),
        "pass_all": count(rows, lambda row: answer(row).get("pass")),
    })
    if system != "draft":
        completed = lambda row: row.get("error") is None
        metrics["quote_check_failed"] = count(rows, lambda row: answer(row).get("outcome") == "quote_check_failed",
                                              completed)
        if system == "evidence":
            metrics["review_rejected"] = count(rows, lambda row: answer(row).get("outcome") == "review_rejected",
                                               completed)
    return metrics
