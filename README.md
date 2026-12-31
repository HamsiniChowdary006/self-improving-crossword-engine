# Self-Improving News Crossword Engine

Two agents: a **creator** that turns one day's news into a 9×9 crossword
(exactly 8 connected words), and a **player** that solves it as three personas
— sports fan, entertainment fan, current affairs fan. Each persona reads full
articles on its own topic and headlines for everything else, and gives up after
a fixed number of misses in a row (3 / 4 / 6).

The creator improves itself automatically over 5 rounds, each on a different
day's news, using only how the player played. No manual edits between rounds.
**Target: every persona solves 5 or 6 of the 8 words.**

## Design

```
              run.py (orchestrator)
                       │
 news.py ──► creator.py ──► grid.py ──► check_puzzle.py
                 ▲                            │
                 │                            ▼
            policy.json                   player.py (×3 personas)
                 ▲                            │
                 └────── improver.py ◄── play logs
```

- Grid placement is deterministic code, not an LLM — LLMs are unreliable at
  placing letters.
- Learning changes `policy.json` (topic mix, headline-findable answers per
  topic, clue style), never code or the player's prompt. The player never
  changes and never sees the answers.
- Planned: all model calls go through `src/llm.py` (caching, retries,
  rate-limit pacing), so the model is swappable in one place.

## Setup

Python 3.10+. No third-party dependencies.

```bash
cp .env.example .env   # then fill in your keys; never commit .env
```

Keys needed: a Gemini API key (free tier) and a Guardian Open Platform
developer key (free).

## Run

_Coming in a later PR: one command runs all 5 improvement rounds, then the
final creator on 3 unseen days._

## News licensing note

This prototype fetches articles with a Guardian developer key. Article bodies
are cached locally only (gitignored, with expiry) and are never committed to
this repo; outputs contain clues, answers and source links. A production
version would need a commercial Guardian key or a licensed news feed.
`src/news.py` (planned) is isolated behind a small interface so the source
can be swapped without touching the creator, player or improver.
