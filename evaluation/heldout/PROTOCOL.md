# Held-out Evaluation Protocol

This protocol was fixed and committed before any held-out question was written or run.
Changing it after a run must be recorded in the git history, together with the reason.

## What Is Held Out

- **Held out:** the questions in `questions.jsonl`. They are written after development
  and are not used for prompt, model, retrieval or threshold changes.
- **Who wrote them:** the questions, page labels and patterns were drafted by an AI coding
  assistant (Claude) from the PDF text, without running retrieval or the model on them, and
  then reviewed and edited by the author. The same assistant helped build the system and saw
  its development-set failures, so the questions are not independent of the developer.
- **Not held out:** the corpus. It is the same five lecture PDFs used during development
  (`corpus.json`, 248 chunks), and the evidence-mode prompts were shaped by failures on
  these lectures. Results are therefore not a measure of performance on unseen documents.

## Fixed Configuration

- MiniLM (`sentence-transformers/all-MiniLM-L6-v2`) embeddings, 180-token chunks, 30-token overlap.
- Exact cosine retrieval, top-k = 3, duplicate passages removed (3x oversampling).
- Qwen2.5-1.5B-Instruct Q4_K_M via llama.cpp, CPU only, temperature 0, seed 42.
- Prompt caching off (`cache_prompt: false`). With llama.cpp's KV-cache reuse, temperature-0
  outputs depended on earlier requests: on the development cases one draft answer changed
  when the request order changed. With caching off, forward and reversed runs of the 11
  development cases gave identical answers (33/33). This was decided on development data,
  before any held-out question was written.
- A separate index, `data/heldout-index.sqlite3`, that must match `corpus.json` exactly.

## Systems

All systems see the same retrieved passages for each question (paired comparison).

| System | Description |
| --- | --- |
| Retrieval only | Top-3 passages; no answer and no abstention |
| Free-form draft | Model writes an answer with source IDs; no quote check, no review |
| Evidence, no review | Model selects excerpt IDs; the code copies the text and checks it |
| Evidence + review | Default: as above, plus a second call that can reject the selection |

The quote check is reported as measured. Because the model returns excerpt IDs and the
code copies the text from the passage, the check cannot fail on this path. An ablation
"without the quote check" would therefore produce identical output and is not run.

## Metrics

All rates are reported as counts with 95% Wilson score intervals. Every case stays in its
denominator; operational errors count as failures.

- Retrieval: any labelled page in the top 3 (answerable + multi-page), all labelled pages
  in the top 3 (multi-page), mean reciprocal rank, and tempting page retrieved (near-miss).
- Answers: an answerable case passes when the system does not abstain, every
  `required_patterns` regex matches, and no `forbidden_patterns` regex matches.
  Near-miss and unanswerable cases pass only on abstention.
- Abstention causes in evidence modes: empty selection, quote check failed, review rejected.
- Paired comparison: exact two-sided McNemar test of the default against each baseline.

## Error Labels

Each failed case gets exactly one label, the first that applies:

1. **Operational error:** retrieval or generation raised an error.
2. **Retrieval miss:** for a single-page answerable case, none of its labelled pages is in the
   top 3 (several labelled pages are alternatives, e.g. duplicated slides); for a multi-page
   case, any of its labelled pages is missing from the top 3.
3. **Quote check failed:** the answer abstained because an excerpt was not in its passage.
4. **Right page, wrongly abstained:** the needed pages were retrieved, but the system abstained.
5. **Right page, wrong judgement:** the needed pages were retrieved, the system answered,
   and the answer failed the pattern checks.
6. **Should have abstained:** a near-miss or unanswerable case that received an answer.

## Run Rules

1. Commit `questions.jsonl` before running. `python -m scripts.evaluate_heldout check` validates
   the format only; it does not run the system.
2. Run once from a clean tree: `python -m scripts.evaluate_heldout run`. The summary records
   the commit hash, the time, the questions SHA-256, corpus hashes, model manifests and the model
   reported by the server.
3. A repeat requires `--rerun-reason`, which is stored in the new summary. Earlier runs are kept.
4. Generate tables with `python -m scripts.heldout_report <summary>`; do not edit numbers by hand.
5. Do not change questions, patterns, prompts or configuration in response to the results.
   Any later fix is evaluated on a new, separately written question set.
