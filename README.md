# Self-Improving News Crossword Engine

Two agents: a **creator** that turns one day's news into a 9×9 crossword
(exactly 8 connected words), and a **player** that solves it as three personas
— sports fan, entertainment fan, current affairs fan. Each persona reads
article excerpts on its own topic and headlines for everything else, and
gives up
after a fixed number of misses in a row (3 / 4 / 6).

The creator improves itself automatically over 5 rounds, each on a different
day's news, using only how the player played. No manual edits between rounds.
**Target: every persona solves 5 or 6 of the 8 words** — fewer is too hard,
more is too easy.

## Design

```
              run.py (orchestrator)
                       │
 news.py ──► creator.py ──► grid.py ──► check_puzzle.py
                 ▲                            │
                 │                            ▼
           policy (JSON)                 player.py (×3 personas)
                 ▲                            │
                 └────── improver.py ◄── play logs
```

- **Grid placement is deterministic code, not an LLM** — LLMs are unreliable
  at placing letters. `grid.py` searches spanning orders with backtracking,
  rejects accidental extra word runs, and numbers words in checker format.
- **Learning changes a policy (JSON), never code.** The policy holds topic
  mix, headline-findable answers per topic, clue style per topic, and lessons
  written by the improver. The player is frozen and never sees answers,
  topics, headline flags or sources — isolation is by construction (those
  fields never enter its prompt) and pinned by tests.
- **The improver is deterministic code, not an LLM.** Score = total distance
  of all personas from the 5–6 target (0 is best). It changes at most 2
  settings per round by 1 step, stays inside fixed bounds (mix 2–4 per
  topic totalling 8, headline answers 0..mix, clue easy/medium/hard), and
  rolls back to the best-known settings if a round scores at least 2 worse
  than the best so far. Lessons are generated from the real numbers and fed
  into the next creator prompt. Deterministic = reproducible, free, and the
  improvement claim is auditable.
- **Creator candidates are validated in code**, not trusted: answer shape,
  clue must not contain the answer, answer must appear as a whole word in
  the source article excerpt it was shown, headline-findable only if the
  answer is really in the headline, at most 2 names and 2 words per source
  article. Selection samples the shortest valid combinations first (long
  answers rarely cross in a 9×9 grid). Fallbacks, in order, each logged:
  more candidates → headline count ±1 → topic mix ±1. Every puzzle it
  produces has exactly 8 connected words; if nothing fits even after
  fallbacks it raises instead of emitting a bad puzzle.
- **All model calls go through `src/llm.py`**: Gemini REST, key in a header
  (never the URL), identical prompts cached locally, live calls paced under
  the free-tier rate limit, bounded retries (including fresh-call retry on
  malformed JSON), and `use_cache=False` to force honest fresh replays.
  The model is swappable in one place (`GEMINI_MODEL`).

## Setup

Python 3.10+. No third-party dependencies.

```bash
cp .env.example .env   # then fill in your keys; never commit .env
```

Keys needed in `.env`: `GEMINI_API_KEY` (Gemini free tier) and
`GUARDIAN_API_KEY` (Guardian Open Platform developer key, free). On Windows use `py` instead of `python3` below.

## Run

Improvement rounds (5 different days) plus the final creator on 3 unseen
days, in one command:

```bash
python3 -m src.run --dates 2026-12-26 2026-12-27 2026-12-28 2026-12-29 2026-12-30 \
    --final-dates 2026-12-31 2027-01-01 2027-01-02 --out output-v2
```

Outputs in the `--out` folder: `round-N.json` per round (puzzle + persona
plays), `improvement_log.md` (one entry per round: scores, what changed,
lesson), `state.json` (checkpoint), and `final-N.json` for the final run.
Every puzzle is verified with the provided `check_puzzle.py` before it is
written. Dates must be complete UTC days (a date is complete after 05:30 IST
the next morning); round and final dates must not overlap. Rerunning the
same command resumes from the checkpoint — completed rounds are verified,
never replayed.

Held-out evaluation (initial vs final evolved policy on 3 unseen days,
3 fresh plays per puzzle, nothing tuned on these days):

```bash
python3 -m src.evaluate --dates 2026-12-18 2026-12-19 2026-12-20 \
    --rounds-out output-v2 --out evaluation
```

Player replays force fresh model calls, so spread across plays is real
variance. Checkpoint files record seed, model and the full policy; resuming
with a changed setup is refused instead of silently mixing evidence. The
summary includes every date and play. A quota stop (HTTP 429) partway is
expected under the free tier: rerun the same command after the daily reset
and checkpointed play sets resume where they stopped.

Tests (fake model/news, no network, no quota):

```bash
python3 -m unittest discover -s tests
```

## Play a puzzle

```bash
python3 -m src.viewer output-v2/final-1.json output-v2/final-2.json output-v2/final-3.json
```

Writes `viewer.html` — one standalone page, no server: playable grid,
check/reveal, and how each persona did. Answers sit in the page source;
it is a viewer for finished puzzles, not a cheat-proof game.

## Honest limitations

- **Persona reading is excerpted, not literally full articles.** To keep
  per-call size and latency bounded on the free tier, a persona gets the first 12 own-topic articles as
  3000-character excerpts plus headlines for other topics. The creator
  grounds answers inside the first 800 characters, so gameplay stays fair,
  but a real fan reads more.
- **Budget is ₹0.** Gemini Flash-Lite free tier (~500 calls/day) shapes the
  design: caching, checkpoint/resume across quota windows, deterministic
  improver, and a 3-day (not 5-day) evaluation — so the held-out evidence
  is weaker than a 5-day version would give, and day-to-day news variance
  is large relative to the policy effect.
- **The player is not a person.** One model plays all three personas at a
  fixed temperature; personas differ only in reading material and miss
  limit. It has no real memory, mood, or crossword skill, and its guesses
  are compared exactly, one try per word (no partial credit for
  near-misses a human might self-correct; revealed crossing letters do
  help later words).

## News licensing note

This prototype fetches articles with a Guardian developer key. Article
bodies are cached locally only (gitignored, 24-hour expiry swept on the
next fetch) and are never
committed to this repo; outputs contain clues, answers and source links.
A production version would need a commercial Guardian key or a licensed
news feed. `src/news.py` is isolated behind a small interface so the source
can be swapped without touching the creator, player or improver.
