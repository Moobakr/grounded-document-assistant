# Writing the Held-out Questions

Write about 50 questions in `questions.jsonl`, one JSON object per line. Copy the shapes
from `questions.template.jsonl`. Read [PROTOCOL.md](PROTOCOL.md) first.

## Suggested Mix

| Category | Count | `answerable` | Needs |
| --- | --- | --- | --- |
| `answerable` | ~20 | `true` | one or more `relevant_pages`, `required_patterns` |
| `multi_page` | ~10 | `true` | at least two distinct `relevant_pages`, one pattern per page |
| `near_miss` | ~10 | `false` | `near_miss_page`: the page that looks like it answers it |
| `unanswerable` | ~10 | `false` | nothing else |

With 10 cases in a category, a perfect 10/10 still has a 95% Wilson interval of [72%, 100%],
so read per-category numbers as rough.

## Rules

- **Write everything before running anything.** Do not run the assistant, search, or the
  development evaluator on your draft questions. Use the PDFs directly.
- **Avoid the development cases.** Do not reuse or rephrase the 11 questions in
  `evaluation/cases.json`, and prefer pages they do not use. They use Lecture 1 p.2-3,
  Lecture 2 p.2 and 4, Lecture 3 p.2, Lecture 4 p.2, and Lecture 8 p.2-3.
- **Spread across the five lectures**, roughly in proportion to their length.
- **Page numbers** are 1-based PDF pages as your viewer shows them (not printed slide numbers).
- **Freeze, then run.** Validate with `python -m scripts.evaluate_heldout check`, commit,
  then do the single official run. Do not edit questions after seeing results.

## Per Category

**Answerable.** Ask what a student would ask. Paraphrase about half of them, for example
"how do you deal with gaps in a dataset?" rather than the slide's "missing value imputation".
Copying slide wording makes retrieval look better than it is.

**Multi-page.** The full answer needs content from two or more pages, for example a list
continued on the next slide, or a definition on one page and its example on another.
Write one `required_patterns` entry per page so a half answer fails.

**Near-miss.** The topic is in the slides, but the specific fact is not. Useful patterns:
- asks for a number, threshold or formula the slide does not give;
- asks to define a method the slides only mention by name;
- asks for a comparison or ranking the slides never make;
- asks "why" when the slide only says "what";
- asks about the user's own situation using a slide's example.

Set `near_miss_page` to the tempting page and explain in `notes` why it does not answer.

**Unanswerable.** In-domain but absent: a related method never covered, course logistics,
a later topic. Avoid trivial out-of-domain questions; the development set already has those.

## Writing Patterns

Patterns are case-insensitive regular expressions searched in the answer.
- Keep them minimal: the key term the correct answer must contain, not a full sentence.
- Allow PDF extraction quirks and variants: `data ?collection`, `normali[sz]ation`.
- Use `forbidden_patterns` for a specific known wrong answer, such as an item from another
  category that a careless answer would include.
- Remember that evidence mode quotes the slide verbatim, so patterns should match the slide's
  wording as well as your paraphrase.
- Write `reference_answer` for human review later; it is not scored automatically.

If possible, ask someone else to check about 10 cases against the PDFs before you commit.
Record any disagreements in `notes`.
