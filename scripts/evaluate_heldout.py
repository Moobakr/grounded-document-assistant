"""Held-out evaluation: validate questions, build the frozen index, and run all systems once.

  python -m scripts.evaluate_heldout check
  python -m scripts.evaluate_heldout build-index
  python -m scripts.evaluate_heldout run          (local model server must be running)

See evaluation/heldout/PROTOCOL.md. An official run requires a clean, committed git tree and
refuses to repeat a run for the same questions file unless --rerun-reason is given.
"""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import socket
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import httpx

from scripts.heldout_common import (CATEGORIES, GENERATING_SYSTEMS, SYSTEMS, answer_row, error_label,
                                    load_questions, retrieval_row, system_metrics)
from scripts.verify_offline import local_connect
from src.documents_loader import document_hash
from src.embeddings import LocalEmbeddings
from src.generation import LocalGenerator
from src.rag import RAGPipeline
from src.vector_store import VectorStore

HELDOUT = Path("evaluation/heldout")
TOP_K = 3
CHUNK_SIZE, CHUNK_OVERLAP = 180, 30
CODE_FILES = ("src/generation.py", "src/rag.py", "src/vector_store.py", "src/embeddings.py",
              "src/documents_loader.py", "scripts/evaluate.py", "scripts/heldout_common.py",
              "scripts/evaluate_heldout.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_corpus(path: Path) -> dict:
    corpus = json.loads(path.read_text(encoding="utf-8"))
    documents = corpus.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Corpus manifest needs a nonempty documents list.")
    for document in documents:
        if (not isinstance(document, dict) or not isinstance(document.get("source"), str)
                or not isinstance(document.get("sha256"), str) or type(document.get("chunks")) is not int):
            raise ValueError("Each corpus document needs source, sha256 and chunks.")
    return corpus


def git(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], check=True, capture_output=True, text=True).stdout


def dirty_paths(status: str) -> list[str]:
    return [line[3:] for line in status.splitlines() if line.strip()]


def previous_runs(runs_dir: Path, questions_sha: str) -> list[str]:
    found = []
    for path in sorted(runs_dir.glob("*.json")):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if summary.get("official") and summary.get("questions", {}).get("sha256") == questions_sha:
            found.append(path.name)
    return found


def verify_index(store: VectorStore, corpus: dict) -> list[dict]:
    documents = store.documents()
    actual = {(d["id"], d["source"], d["chunks"]) for d in documents}
    expected = {(d["sha256"], d["source"], d["chunks"]) for d in corpus["documents"]}
    if actual != expected:
        raise ValueError("The held-out index does not match the frozen corpus manifest exactly "
                         f"(expected {len(expected)} documents). Rebuild it with build-index.")
    return documents


def command_check(args) -> int:
    corpus = load_corpus(args.corpus)
    cases = load_questions(args.questions, {d["source"] for d in corpus["documents"]})
    counts = Counter(case["category"] for case in cases)
    print(f"{args.questions}: {len(cases)} valid cases")
    for category in CATEGORIES:
        print(f"  {category}: {counts.get(category, 0)}")
    print("This only validates the file format. It does not run the system.")
    return 0


def command_build_index(args) -> int:
    corpus = load_corpus(args.corpus)
    paths = []
    for document in corpus["documents"]:
        path = args.documents / document["source"]
        if not path.is_file() or document_hash(path) != document["sha256"]:
            raise ValueError(f"{path} is missing or its SHA-256 differs from the corpus manifest.")
        paths.append(path)
    embedder = LocalEmbeddings(args.embedding_model, threads=args.threads)
    created = not args.index.exists()
    store = VectorStore(args.index)
    try:
        if store.documents():
            verify_index(store, corpus)
            print(f"{args.index} already matches the corpus manifest.")
            return 0
        rag = RAGPipeline(embedder, store)
        with patch.object(socket.socket, "connect", local_connect):
            for path in paths:
                rag.ingest_document(path, CHUNK_SIZE, CHUNK_OVERLAP)
                print(f"Indexed {path.name}", flush=True)
        verify_index(store, corpus)
        print(f"{args.index} matches the corpus manifest.")
        return 0
    except ValueError:
        store.close()
        if created:  # never delete an index this command did not create
            args.index.unlink(missing_ok=True)
        raise
    finally:
        store.close()


def preflight_server(server: str, api_key: str | None) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with httpx.Client(timeout=30, trust_env=False, follow_redirects=False) as client:
        health = client.get(server.rstrip("/") + "/health", headers=headers)
        if health.status_code != 200:
            raise RuntimeError("Local model server is not healthy. Start it before an official run.")
        models = client.get(server.rstrip("/") + "/v1/models", headers=headers)
        return models.json() if models.status_code == 200 else {"status_code": models.status_code}


def run_cases(cases: list[dict], rag: RAGPipeline, generators: dict) -> tuple[dict, list[dict]]:
    """Retrieve once per case, then give every system the same passages (paired comparison)."""
    rows = {system: [] for system in SYSTEMS if system == "retrieval" or system in generators}
    private = []
    for case in cases:
        base = {"id": case["id"], "category": case["category"]}
        record = {**base, "question": case["question"], "systems": {}}
        try:
            started = perf_counter()
            matches = rag.retrieve(case["question"], TOP_K)
            seconds = round(perf_counter() - started, 3)
            retrieval = retrieval_row(case, matches)
            record["sources"] = [asdict(match) for match in matches]
            retrieval_error = None
        except (ValueError, RuntimeError, OSError) as error:
            matches, retrieval, seconds, retrieval_error = [], {}, None, str(error)
        rows["retrieval"].append({**base, "retrieval": retrieval, "retrieval_seconds": seconds,
                                  "error": retrieval_error,
                                  "error_label": error_label(case, "retrieval", retrieval, None, retrieval_error)})
        for system, generator in generators.items():
            row = {**base, "retrieval": retrieval, "error": retrieval_error}
            if retrieval_error is None:
                try:
                    started = perf_counter()
                    sources = [(f"{m.chunk.source}, page {m.chunk.page}", m.chunk.text) for m in matches]
                    text = generator.generate(case["question"], sources)
                    row["generation_seconds"] = round(perf_counter() - started, 3)
                    row["answer"] = answer_row(case, text, matches, system, getattr(generator, "last_trace", None))
                    record["systems"][system] = {"answer": text, "trace": getattr(generator, "last_trace", None)}
                except (ValueError, RuntimeError, OSError) as error:
                    row["error"] = str(error)
            row["error_label"] = error_label(case, system, retrieval, row.get("answer"), row["error"])
            rows[system].append(row)
        private.append(record)
        print(f"Evaluated {case['id']}", flush=True)
    return rows, private


def command_run(args) -> int:
    corpus = load_corpus(args.corpus)
    cases = load_questions(args.questions, {d["source"] for d in corpus["documents"]})
    questions_sha = sha256(args.questions)
    official = not args.dry_run
    commit = git("rev-parse", "HEAD").strip()
    if official:
        dirty = dirty_paths(git("status", "--porcelain", "--untracked-files=all"))
        if dirty:
            raise ValueError("An official run needs a clean, committed tree so the commit hash describes "
                             "the code and questions. Uncommitted: " + ", ".join(dirty[:10]))
        if git("ls-files", "--", args.questions.as_posix()).strip() == "":
            raise ValueError("Commit the questions file before an official run.")
        earlier = previous_runs(args.runs_dir, questions_sha)
        if earlier and not args.rerun_reason:
            raise ValueError("An official run for this questions file already exists: " + ", ".join(earlier)
                             + ". Held-out runs happen once; pass --rerun-reason to record why a rerun is needed.")
    else:
        earlier = []
    if not args.index.is_file():
        raise ValueError(f"{args.index} does not exist. Run build-index first.")
    systems = [system for system in args.systems if system in GENERATING_SYSTEMS]
    api_key = args.server_key_file.read_text().strip() if args.server_key_file.is_file() else None
    served_model = preflight_server(args.server, api_key) if systems else None
    store = VectorStore(args.index)
    generators = {}
    try:
        documents = verify_index(store, corpus)
        embedder = LocalEmbeddings(args.embedding_model, threads=args.threads)
        for system in systems:
            generators[system] = LocalGenerator(args.server, api_key=api_key,
                                                answer_mode="draft" if system == "draft" else "evidence",
                                                review=system != "evidence_no_review", cache_prompt=False)
        started_at = datetime.now(timezone.utc)
        with patch.object(socket.socket, "connect", local_connect):
            rows, private = run_cases(cases, RAGPipeline(embedder, store), generators)
        manifests = {}
        for name, directory in (("embeddings", args.embedding_model), ("generation", args.generation_model_dir)):
            manifest = directory / "download.json"
            if manifest.is_file():
                manifests[name] = json.loads(manifest.read_text(encoding="utf-8"))
        stamp = started_at.strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{stamp}_{commit[:7]}" + ("" if official else "_dry")
        summary = {
            "run_id": run_id, "official": official, "started_at": started_at.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "git": {"commit": commit, "commit_date": git("show", "-s", "--format=%cI", "HEAD").strip(),
                    "clean_tree": official},
            "rerun_reason": args.rerun_reason, "previous_official_runs": earlier,
            "questions": {"path": args.questions.as_posix(), "sha256": questions_sha, "cases": len(cases),
                          "categories": dict(Counter(case["category"] for case in cases))},
            "corpus": {"manifest_sha256": sha256(args.corpus),
                       "documents": [{"source": d["source"], "sha256": d["id"], "chunks": d["chunks"]}
                                     for d in documents]},
            "configuration": {"top_k": TOP_K, "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
                              "threads": args.threads, "temperature": 0, "seed": 42, "cache_prompt": False,
                              "systems": args.systems},
            "embedding_identity": embedder.identity, "model_manifests": manifests,
            "served_model": served_model,
            "code_sha256": {name: sha256(Path(name)) for name in CODE_FILES},
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            "packages": {n: version(n) for n in ("numpy", "sentence-transformers", "torch",
                                                                 "httpx", "pypdf")}},
            "results": {system: {"metrics": system_metrics(cases, system_rows, system), "cases": system_rows}
                        for system, system_rows in rows.items()},
        }
        args.runs_dir.mkdir(parents=True, exist_ok=True)
        summary_path = args.runs_dir / f"{run_id}.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        args.private_dir.mkdir(parents=True, exist_ok=True)
        private_path = args.private_dir / f"{run_id}.json"
        private_path.write_text(json.dumps({"run_id": run_id, "cases": private}, indent=2, ensure_ascii=False),
                                encoding="utf-8")
        print(f"Summary (no corpus text): {summary_path}")
        print(f"Full report with passages and answers (private): {private_path}")
        print("Generate tables with: python -m scripts.heldout_report " + summary_path.as_posix())
        return int(any(row.get("error") for system_rows in rows.values() for row in system_rows))
    finally:
        store.close()
        for generator in generators.values():
            generator.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=HELDOUT / "questions.jsonl")
    parser.add_argument("--corpus", type=Path, default=HELDOUT / "corpus.json")
    parser.add_argument("--index", type=Path, default=Path("data/heldout-index.sqlite3"))
    parser.add_argument("--embedding-model", type=Path, default=Path("models/embeddings"))
    parser.add_argument("--generation-model-dir", type=Path, default=Path("models/generation"))
    parser.add_argument("--threads", type=int, default=2)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="validate the questions file only")
    build = commands.add_parser("build-index", help="build the held-out index from the frozen corpus")
    build.add_argument("--documents", type=Path, default=Path("documents"))
    run = commands.add_parser("run", help="run all systems once on the held-out questions")
    run.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    run.add_argument("--server", default="http://127.0.0.1:8080")
    run.add_argument("--server-key-file", type=Path, default=Path("data/local-server.key"))
    run.add_argument("--runs-dir", type=Path, default=HELDOUT / "runs")
    run.add_argument("--private-dir", type=Path, default=Path("data/heldout"))
    run.add_argument("--rerun-reason", help="required to repeat an official run; recorded in the summary")
    run.add_argument("--dry-run", action="store_true",
                     help="unofficial smoke run (e.g. on development cases); use separate output directories")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run" and "retrieval" not in args.systems:
        args.systems = ["retrieval", *args.systems]
    if args.command == "run" and args.dry_run and args.runs_dir == HELDOUT / "runs":
        raise ValueError("A dry run must use a separate --runs-dir so it cannot be mistaken for an official run.")
    return {"check": command_check, "build-index": command_build_index, "run": command_run}[args.command](args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(f"Held-out evaluation error: {error}", file=sys.stderr)
        raise SystemExit(1)
