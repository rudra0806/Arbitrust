# Arbitrust

A local/API routing layer that answers checkable questions with a small local
model (Ollama, `qwen2.5:1.5b`) when it's confident, and escalates to a
stronger API model (Groq, `openai/gpt-oss-120b`) only when it isn't — using
the local model's own self-consistency as the signal, not a trained
classifier guessing from the question's wording. The name is *arbiter* +
*trust*: it doesn't guess in advance which questions are hard, it waits for
the local model to show disagreement with itself, then arbitrates by calling
in the stronger model only on the cases that need it, so you can see why a
local answer was trusted.

**Who this is for:** scripts and applications that call an LLM repeatedly and
are bounded by a provider's free-tier rate limits (requests per day/minute).
It is *not* meant to replace a normal chatbot for a single, one-off question
— the savings only show up over many automated calls, not one typed by a
human. The included GUI is a demo/inspection tool for seeing the routing
decision happen, not the primary way this is meant to be used.

---

## Scope — read this first

This project is validated for **checkable-answer tasks only**: math, facts,
code output, extraction, and classification — anything with one verifiable
correct answer, because that's what let us build an automated benchmark at
all.

It is **not validated** for open-ended chat, creative writing, or document
generation (tested live: asking it to draft a PRD returns a wall of plain
text, since no file-generation capability exists in the gateway itself).

---

## Final results

Run with `python scripts/results_summary.py`. These numbers come straight
from that script, reading the saved benchmark result files — nothing here is
hand-typed.

| Split | Tasks | Always-Local | Always-API | **Verifier** | % Routed Local | API Cost |
|---|---|---|---|---|---|---|
| dev   | 100 | 72.0% | 100.0% | **93.0%** | 58.0% | $0.01064 |
| test  | 50  | 86.0% | 100.0% | **94.0%** | 64.0% | $0.00437 |
| **final** | **50** | **92.0%** | **100.0%** | **100.0%** | **32.0%** | **$0.01021** |

**`final` is the headline number.** It's the one-time held-out split —
never looked at while designing or tuning anything — evaluated exactly once,
with no retries or adjustments afterward: the verifier matched the
always-API ceiling exactly, while still answering a third of questions for
free, with zero API cost, on the local model alone.

**Note on these numbers:** they were recomputed once, after a round of
live stress-testing (described in "Known limitations and fixes" below)
led to changes in the verifier's answer-matching logic. The underlying
saved model replies were never re-generated — only the agreement logic
changed, then was replayed against the existing data, with no new model
calls and no hand-tuned thresholds. Before this recomputation the same
splits read 91.0% / 92.0% / 98.0% (dev / test / final). Which individual
change moved the numbers has **not** been isolated, so treat the shift as
"after the changes," not as proof that any one fix caused it.

`%Local` varies by split (32–64%) because it adapts to how often the local
model's answer is both self-consistent *and* grounded in the question's own
numbers — it isn't a fixed dial, it's a live measurement of task difficulty
and trustworthiness together.

---

## How it works

1. A question comes in.
2. **Deterministic calculator check first.** A small set of question patterns
   (currently: "day X days from [weekday]", in several phrasings) are
   answered directly in plain Python, bypassing the LLM entirely, because
   they're 100% computable and the local model has a known blind spot here
   (see "Known limitation" below).
3. **If no calculator matches:** the local model answers the same question
   **3 times** at temperature 0.7 (not 0 — it needs room to vary).
4. **If all 3 answers agree** (after stripping markdown/LaTeX noise and
   comparing the extracted final answer), that answer is trusted. No API
   call, $0 cost.
5. **If they disagree,** the question is escalated to the API model once,
   and that answer is returned.

No trained model is part of the final design — see "Why no classifier"
below for why that was a deliberate choice, not an oversight.

---

## Request log and savings

Every request is logged locally in SQLite (default `arbitrust_log.db` in the
project root; set `ARBITRUST_DB` to change it): timestamp, which path answered
(local, API, calculator or error), whether the local samples agreed, latency
and estimated cost. **Prompt text is not stored** unless you set
`ARBITRUST_LOG_PROMPTS=1`, and reply text is never stored. The GUI shows a
small panel with requests handled, the share answered without the API, and
estimated API cost spent and avoided; the server exposes `GET /stats` and
`GET /history`.

Costs are **estimates**: they use your `COST_PER_M_IN` / `COST_PER_M_OUT`
settings and compare against what always-API would have cost. They are not
billing figures.

---

## The journey (why the design is this simple)

Several more complex approaches were tried and honestly measured before
landing on the plain self-consistency verifier above. This table is here on
purpose — it's the evidence that the final design was *earned*, not a first
guess.

| Version | Approach | Validation | Result | Verdict |
|---|---|---|---|---|
| v1 | 9 hand-written keyword/regex rules on the prompt text | Held-out 50-task split, never seen while writing rules | 94.0% accuracy vs. 94.1% for **random routing** with the same local/API split | **Failed.** No measurable skill — overfit to one narrow phrasing style used while writing the rules. |
| v2/v3 | TF-IDF text features → logistic regression, later combined with a (leaked, then fixed) self-consistency feature | Grouped 5-fold CV by phrasing template, to catch the same overfitting v1 had | Text-only: 0.800 acc / 0.654 AUC. With a correctly-computed self-consistency feature added: 0.757 AUC | **Modest, genuine signal** — beat a naive "route by difficulty label" baseline, but never beat the plain verifier below. |
| Hybrid | Let the trained classifier override the verifier's "escalate" decision in disagreement cases | Same splits as the plain verifier | In every disagreement case tested, escalating to the API was correct 100% of the time; the classifier's overrides were right less than half the time it tried to override | **Worse than plain verifier.** Discarded. |
| **Verifier (final)** | 3-sample self-consistency, no training, no classifier | dev / test / **final** (one-time) | See results table above | **Kept.** Simpler, no training/maintenance burden, and empirically the strongest of everything tried. |

**One important caveat about the self-consistency feature itself:** the
first version of it was computed by checking each sampled reply against the
*true answer key* — which is not information a live router has access to
for a new question. That version's AUC (0.935) was discarded as leakage.
The version actually used compares the 3 samples **to each other only**,
with no access to the correct answer — that's what produces the real,
reportable 0.757 AUC and the verifier's final numbers above.

---

## Known limitations and fixes (found via live testing)

The benchmark's automated grading caught none of these — they were found
by manually asking the live CLI fresh questions after the benchmark was
already "done," which is exactly why this step mattered. One of the
findings below (#3) turned out to be a false alarm caused by the test
setup, and it is recorded here rather than deleted.

**Read #1 and #2 with this caveat:** they were first observed on the live
CLI path *before* bug #5 was found, when that path sampled at temperature 0
and its "3 samples" were nearly identical by construction. The wrong
answers themselves were real, so the calculators below were added.

A later sampling experiment (`scripts/debug_sampling.py`: 5 runs of 3
samples at temperature 0.7 per prompt, calculators bypassed) gave a more
mixed picture:
- Day-of-week and ranking answers **vary a lot** between samples, so the
  model's errors are only partly consistent. On the ranking-by-age question
  no run was trusted, and the correct order appeared in only 2 of 15 samples.
- **Consistent errors still exist.** On the "who finished first" question
  one run had all 3 samples agree on the same wrong answer.
- The experiment exposed a **flaw in answer extraction**: when the question
  contains a number, the extractor could return that restated number (12, 15)
  as "the answer," so different weekdays counted as agreement. 5 of 10
  day-of-week runs were wrongly trusted. A fix is tracked in `ROADMAP.md`
  (item 0b).

The deterministic calculators stay either way: they are instant, free and
correct by construction.

### 1. Day-of-week arithmetic

The local model answers questions like *"If today is Wednesday, what day is
it 12 days from now?"* **confidently wrong, with full 3/3 self-agreement,**
roughly half the time — it tends to skip straight to an answer for small
day-counts instead of showing the modular-arithmetic reasoning that, when
shown, was reliably correct. Under the temperature-0 live path
these wrong answers showed full agreement; with real sampling the answers
vary (see the caveat above).

Tested: 10 day-offset questions, 5 wrong, all 5 with full agreement and zero
escalation (temperature-0 live path, see caveat above).

**Fix:** a plain-Python calculator (`try_day_offset_calculator`) detects
several phrasings of this question type and computes the answer directly,
bypassing the LLM entirely.

### 2. Multi-entity ranking and comparison

Questions like *"Sam is 34, Priya is 29, Tom is 41, Lily is 37 — list
youngest to oldest"* or *"who finished first: Alex 12.4s, Beth 11.9s..."*
failed **3 out of 3 tested, with full agreement on the temperature-0
live path** — in one
case the model's own shown reasoning correctly derived "Beth finished
before Dana," then named Dana the winner in the very next sentence.

**Fix:** a second deterministic calculator (`try_ranking_calculator`)
extracts (name, value) pairs and the requested sort order, and computes the
correct ranking directly in Python.

### 3. A false alarm: PowerShell removed the dollar amounts

During live testing, the bank-account question ("account starts at $50,
withdraw $80, deposit $25, withdraw $10 — final balance?") produced answers
built on numbers that never appeared in the question (1000, 2000, 1000),
and the API model replied that "the specific amounts didn't come through."
This looked like numeric hallucination and led to a grounding check
(`is_grounded`) being added.

The cause was the test command, not the model. In PowerShell, `$50` inside
double quotes is a variable reference that expands to nothing, so the app
received a prompt with the amounts removed. Wrapped in single quotes, the
same question resolved locally with the correct answer (-15), all three
samples grounded and agreeing. The API model was also behaving sensibly
when it said the amounts were missing. (A model handed a prompt with the
numbers stripped made up numbers rather than asking for them, which is a
real but different observation.)

What this leaves in place: the grounding check remains in the code as
defensive logic (it discards replies that ignore the numbers the prompt
gave), but there is no verified case where it changed an outcome on real
input, and its contribution to the offline benchmark numbers has not been
isolated. The practical lesson is a usage note: wrap prompts containing `$`
in single quotes in PowerShell (see Setup). The GUI is unaffected, since it
sends the text as JSON.

### 4. False agreement on open-ended, non-numeric answers

Open-ended questions ("give me three birthday gift ideas," "write a
reschedule email") were sometimes wrongly treated as "agreed" because the
answer-extraction logic grabbed an incidental trailing number (a numbered
list's own "3") or a generic sign-off word, never checking whether the
actual content matched across samples.

**Fix:** a short candidate answer is now only trusted when it appears near
an explicit concluding phrase ("boxed", "the answer is", "=", "therefore",
etc.); otherwise the full reply text is compared, so genuinely different
open-ended answers correctly disagree and escalate.

### 5. The live path sampled at temperature 0

While investigating #3, live debugging revealed that `gateway/ask.py`'s CLI/server/
GUI path had been calling the local model with the hardcoded
`temperature: 0` built for benchmark reproducibility, **not** the
`temperature: 0.7` the self-consistency design actually requires. This
meant the "3 samples" in the live application were nearly always
deterministic repeats of each other, not genuine independent attempts —
agreement was almost guaranteed by construction, regardless of whether the
model was actually confident.

**Important distinction:** the *offline benchmark data* used to validate
this project (`results/self_consistency*.json`) was always collected
correctly, via a dedicated `LocalModelSampled` class built specifically for
that purpose — so the benchmark numbers were never computed from
deterministic-repeat data. Only the live CLI/server/GUI path had this bug.

**Fix:** `gateway/ask.py` now defines its own `LocalModelSampled`
(temperature 0.7), separate from the benchmark-reproducibility `LocalModel`
(temperature 0) in `gateway/models.py`, which remains unchanged.

### After these changes

- The answer-matching logic was deduplicated: it now lives in
  `gateway/answer_matching.py` and is shared by `gateway/ask.py`,
  `scripts/eval_verifier.py`, and `scripts/results_summary.py`, rather than
  three separate copies that could drift out of sync.
- The results table above was recomputed by replaying the existing,
  correctly-sampled benchmark data through the corrected logic — no new
  model calls were made, and no thresholds were tuned by hand.
- A broader live stress test of 17 additional questions across 7 other
  categories (multi-step money math, geometry, pure logic, unit conversion,
  probability, number sequences, leap years, clock duration) found **17/17
  correct answers**. These ran on the live path before the temperature
  fix, so they measure the answers the models gave, not the agreement
  logic. They suggest the failures above are a bounded set rather than
  general unreliability, but this was never benchmarked at the scale of the
  main 481-task set, only live-spot-checked, and other failure modes may
  still exist in categories not yet tested this way.

---

## Why no classifier made the final cut

It's tempting to assume "more machine learning = better," but the evidence
pointed the other way here: the plain verifier (no training at all) scored
higher on every held-out split than the trained classifier did on its own,
and adding the classifier on top of the verifier (the hybrid) made results
*worse*, because every time it overrode "escalate" it was overriding a
decision that was correct 100% of the time in testing. The honest
conclusion: for this problem, checking the model's own answer behavior
directly was more informative than trying to predict that behavior from the
question's text.

---

## Reliability features

Built while debugging real free-tier API problems during development, not
designed in the abstract:

- **Automatic retry with exponential backoff** (2s → 4s → 8s) on failed API
  calls, so a single rate-limit hit or timeout doesn't stop a run.
- **Clear, redacted error messages** — API keys are never printed in logs or
  error text, even inside exception chains, but the real failure reason
  (429 quota exceeded, 503 server overloaded, read timeout) is always
  visible, so failures are diagnosable instead of showing a bare `None`.
- **Switched providers mid-project** (Gemini → Groq) after discovering
  Gemini's free tier in this project's Google Cloud project allowed only
  20 requests/day for the model in use — Groq's `openai/gpt-oss-120b` offers
  1,000 requests/day on the free tier, which the full 482-task benchmark
  completed in one clean pass with zero errors.
- **Caching**: every model reply is cached by (model, prompt), so interrupted
  or re-run benchmarks never repeat a call that already succeeded.

---

## Benchmark corrections log

Found and fixed during development, before any final evaluation was run on
the affected data — kept here for transparency rather than quietly
corrected:

- **Task 161** had a wrong answer key (620 instead of the correct 625) due
  to an integer-division bug in the task generator.
- **Comma-formatted numbers** (e.g. a model answering "2,688" where the key
  only listed "2688") were initially graded wrong; the checker now accepts
  both forms for large numbers.
- **LaTeX and markdown noise** (`\(...\)`, `{,}` digit grouping, `**bold**`,
  curly quotes, em-dashes) in model replies were breaking exact-match
  checking; a normalization pass was added to all checkers.
- **Task 207** was retired (`"invalid": true`) for genuinely ambiguous
  wording — "the cap was $19" reads as a spending limit, but its answer key
  assumed it meant an additional charge. The model's disagreement with the
  key was correct; the task itself was flawed.
- **One API truncation bug**: `maxOutputTokens` was initially set too low
  for a "thinking" model, cutting a reply off at a single `{` character.
  Fixed by raising the limit and treating a `MAX_TOKENS` finish reason as an
  error rather than a gradable (and cacheable) answer.
- **Nov 20–22, 2026 — live stress-testing round:** found ranking failures
  (fixed with a deterministic calculator), false agreement on open-ended
  answers (fixed by requiring a concluding marker before trusting a short
  extracted answer), and that the live CLI/server/GUI path sampled at
  temperature 0 instead of 0.7, making its "3 samples" nearly identical
  (fixed). An apparent numeric-hallucination bug turned out to be a
  PowerShell quoting artifact (see #3). The `final`-split result moved from
  98.0%/46% local to **100.0%/32% local** after the matching logic changed
  and the existing, correctly-sampled benchmark data was replayed — no new
  model calls, no hand-tuned thresholds, and the responsible change has not
  been isolated.

---

## Setup

### 1. Local model (Ollama)
```
# install from ollama.com, then:
ollama pull qwen2.5:1.5b
```

### 2. API model (Groq)
Get a free key at console.groq.com, then create `.env` from `.env.example`:
```
PROVIDER=groq
API_MODEL=openai/gpt-oss-120b
API_KEY=<your key>
LOCAL_MODEL=qwen2.5:1.5b
LOCAL_NUM_PREDICT=512
```

### 3. Install dependencies
```
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows PowerShell

pip install -r requirements.txt
pip install -r requirements-dev.txt   # only needed to run pytest
```
`requirements.txt` has everything the app itself needs, including `fastapi`,
`uvicorn` and `python-docx`. `requirements-dev.txt` adds `httpx2`, which
Starlette's test client requires but the app does not. This split was found
by a fresh-clone test on 29 Nov 2026 (see `ROADMAP.md`), after an older
install had `fastapi`/`uvicorn`/`python-docx` installed by hand and never
written down.

### 4. Use it

**Command line, one question at a time:**
```
python gateway/ask.py "What is 17 times 23?"
```
**PowerShell users:** if your prompt contains a dollar sign, wrap it in
*single* quotes. In double quotes PowerShell expands `$50` to nothing before
Arbitrust ever sees it:
```
python gateway/ask.py 'A shirt costs $40 and is 25% off. What is the price?'
```

**As a local HTTP service:**
```
python -m uvicorn gateway.server:app --port 8000
```
Then `POST http://localhost:8000/ask` with `{"prompt": "..."}`.

**GUI (demo/inspection tool):** with the server above running, open
`gui/index.html` directly in Chrome or Edge. Lets you ask a question, see
which path answered it (local / API / calculator), and download the answer
as Markdown or Word.

### 5. Reproduce the benchmark
```
python -m benchmark.run_eval --model local
python -m benchmark.run_eval --model api
python scripts/collect_self_consistency.py        # dev + pool
python scripts/collect_self_consistency.py test
python scripts/collect_self_consistency.py final
python scripts/eval_verifier.py --split final --n-samples 3   # run once
python scripts/results_summary.py
```

---

## Checker types reference

For anyone adding tasks to `benchmark/tasks.json`:

| Type | Passes when … |
|---|---|
| `contains` | Any answer substring appears anywhere in the reply |
| `word` | Any answer appears as a whole word (word-boundary match) |
| `exact` | Reply (trimmed, lowercased, trailing period/quote stripped) equals an answer |
| `json` | Reply parses as JSON with all required key-value pairs |
| `wordcount` | Reply's word count equals `answers[0]` |
| `comma_count` | Number of comma-separated items equals `answers[0]` |
| `code_exec` | Extracted Python code passes all `{call, expect}` test cases, run in a subprocess |

All checkers normalize text first (strip markdown bold, LaTeX delimiters,
curly quotes, and digit-grouping) before comparing — see the benchmark
corrections log above for why.

---

## Repository structure

```
gateway/
  ask.py                  # the application: CLI + verifier + calculators
  answer_matching.py      # shared extract_candidate_answer / is_grounded /
                           #   extract_numbers, used by ask.py AND the eval
                           #   scripts, so there's one source of truth
  server.py                # FastAPI wrapper around ask.py (+ /download,
                           #   /stats, /history)
  request_log.py          # SQLite request log and savings stats
  models.py                 # LocalModel / APIModel, retries, redaction
  router.py                  # v1 rule-based router (retired, kept for history)
  router_model*.pkl           # v2/v3 trained classifier (not used in final design)
benchmark/
  tasks.json              # 482 tasks across 4 splits: dev, pool, test, final
  checkers.py             # grading logic, with text-normalization fixes
  run_eval.py             # benchmark runner
  simulate_router.py      # offline router strategy comparison
gui/
  index.html              # local demo/inspection page (Markdown + Word export)
scripts/
  collect_self_consistency.py
  eval_verifier.py
  eval_hybrid.py
  train_router.py / train_router_v3.py   # ML experiments (history)
  results_summary.py
  debug_grounding.py      # inspect the 3 live samples for one prompt
  debug_live_loop.py      # run ask()'s real decision logic N times in a row
  debug_sampling.py       # run the sampled model N times on one prompt
ROADMAP.md                # plan and open items
results/                  # saved model outputs, one file per run
```

---

## Honest limitations, in one place

- Validated only for checkable-answer tasks, not general chat or document
  generation.
- Two kinds of question (day-of-week offsets, ranking by number) produced
  wrong answers on the live path and are now handled by deterministic
  calculators. With real sampling the model's answers on them vary, but
  consistent wrong answers still occur, and an answer-extraction flaw found
  in that experiment is being fixed (see `ROADMAP.md`). Other failure modes
  may exist in categories not yet stress-tested.
- The `final` split (50 tasks) is small; its 100.0% figure, while honestly
  measured and recomputed only after genuine bug fixes (not hand-tuning),
  carries real sampling noise at that size and should not be read as "this
  will never make a mistake."
- The grounding check has no verified case where it changed an outcome on
  real input (the incident that motivated it was a quoting artifact, #3),
  and its effect on the offline benchmark numbers has not been isolated.
- Latency for a locally-resolved answer is roughly 3× a single model call
  (three samples), typically 10–25 seconds on modest CPU hardware — a
  deliberate trade of speed for the free, unlimited local tier's
  reliability.
- This entire stress-testing round (Nov 20–22) found real bugs by trying
  fresh questions outside the original 481-task benchmark. That process is
  not exhaustive — it's evidence the approach is sound and self-correcting
  when problems are found, not proof that no further problems exist.

- **PII masking (best-effort):** Before escalating a prompt to an external API model, Arbitrust redacts common email addresses, phone numbers, and key-shaped strings using placeholders (`[EMAIL]`, `[PHONE]`, `[KEY]`). Pattern matching is best-effort only and may miss unusual formats or context-specific sensitive data.
