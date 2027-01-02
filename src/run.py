"""Orchestrator: one command runs all 5 improvement rounds, then the
final run on 3 unseen days. No manual edits between rounds — policy
evolution is entirely the improver's.

    py -m src.run --dates 2026-12-24 2026-12-25 2026-12-26 2026-12-27 2026-12-28 --final-dates 2026-12-30 2026-12-31 2027-01-01

Checkpoint/resume: state.json in the output folder records completed
rounds, current/best policy and tried settings after every round. A
crash or quota stop resumes from the next round; completed rounds are
never replayed (their puzzles and log entries already exist). Every
puzzle is verified with the assignment checker before it is written.
"""
import argparse
import copy
import datetime
import json
import pathlib
import re
import sys

import check_puzzle
from src.creator import create_puzzle
from src.improver import improve
from src.llm import LLMClient, load_env
from src.logger import append_round
from src.news import GuardianNews
from src.player import play_puzzle

ROOT = pathlib.Path(__file__).resolve().parent.parent


def run_rounds(llm, news, personas, initial_policy, dates, out_dir, seed=0):
    """5 improvement rounds. Returns the final (evolved) policy."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state = _load_state(out_dir, dates, initial_policy, seed)
    if state.get("pending_log"):
        # Crash after checkpoint, before log append: flush first, but
        # only if the log still holds every earlier round intact.
        _verify_log(out_dir, state["completed_rounds"],
                    pending=state["pending_log"])
        append_round(out_dir / "improvement_log.md", state["pending_log"])
        state["pending_log"] = None
        _write_json(out_dir / "state.json", state)
    for index, news_date in enumerate(dates):
        if index < state["completed_rounds"]:
            continue
        policy = state["policy"]
        calls_before = _calls(llm)
        articles = news.fetch_day(news_date)
        puzzle, meta = create_puzzle(
            llm, policy, articles, news_date, seed=seed + index)
        puzzle["plays"] = play_puzzle(llm, puzzle, articles, personas)
        _verify(puzzle)
        _write_json(out_dir / f"round-{index + 1}.json", puzzle)

        new_policy, report = improve(
            policy, puzzle["plays"],
            best_policy=state["best_policy"],
            best_score=state["best_score"],
            tried_settings=state["tried_settings"], puzzle=puzzle,
        )
        log_entry = {
            "round": index + 1,
            "news_date": news_date,
            "policy_version": policy["version"],
            "plays": puzzle["plays"],
            "score": report["score"],
            "relaxations": meta["relaxations"],
            "changes": report["changes"],
            "lesson": report["lesson"],
            "rolled_back": report["rolled_back"],
        }
        # Best tracks the policy that produced the score, not the next one.
        if state["best_score"] is None or report["score"] < state["best_score"]:
            state["best_policy"] = copy.deepcopy(policy)
            state["best_score"] = report["score"]
        state["tried_settings"].append(_settings(policy))
        state["policy"] = new_policy
        state["completed_rounds"] = index + 1
        # Checkpoint (with the pending log entry) BEFORE appending the
        # log, so a crash can never leave a log describing a puzzle
        # that a resume then overwrites.
        state["pending_log"] = log_entry
        _write_json(out_dir / "state.json", state)
        append_round(out_dir / "improvement_log.md", log_entry)
        state["pending_log"] = None
        _write_json(out_dir / "state.json", state)
        print(f"round {index + 1} {news_date}: "
              + ", ".join(f"{p['persona']} {p['words_solved']}/8"
                          for p in puzzle["plays"])
              + f" | score {report['score']} | "
              + ("; ".join(report["changes"]) or "no change")
              + f" | live calls {_calls(llm) - calls_before}")
    return state["policy"]


def run_final(llm, news, personas, policy, dates, out_dir, seed=100):
    """Final creator on unseen days: submitted puzzles, no improvement."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, news_date in enumerate(dates):
        existing = out_dir / f"final-{index + 1}.json"
        if existing.exists():
            try:
                puzzle = json.loads(existing.read_text(encoding="utf-8"))
            except (ValueError, OSError) as error:
                raise RuntimeError(
                    f"{existing} is corrupt ({error}); "
                    "use a fresh --out folder") from error
            if puzzle.get("news_date") == news_date \
                    and puzzle.get("puzzle_id", "").endswith(
                        f"-v{policy['version']}") \
                    and not check_puzzle.check(puzzle):
                print(f"final {index + 1} {news_date}: already done, skipped")
                continue
            raise RuntimeError(
                f"{existing} exists but does not verify for {news_date}; "
                "use a fresh --out folder")
        calls_before = _calls(llm)
        articles = news.fetch_day(news_date)
        puzzle, meta = create_puzzle(
            llm, policy, articles, news_date, seed=seed + index)
        puzzle["plays"] = play_puzzle(llm, puzzle, articles, personas)
        _verify(puzzle)
        _write_json(out_dir / f"final-{index + 1}.json", puzzle)
        print(f"final {index + 1} {news_date}: "
              + ", ".join(f"{p['persona']} {p['words_solved']}/8"
                          for p in puzzle["plays"])
              + (f" | relaxations {meta['relaxations']}"
                 if meta["relaxations"] else "")
              + f" | live calls {_calls(llm) - calls_before}")


def _settings(policy):
    return {key: copy.deepcopy(policy[key])
            for key in ("topic_mix", "headline_answers", "clue_style")}


def _verify(puzzle):
    errors = check_puzzle.check(puzzle)
    if errors:
        raise RuntimeError(
            f"puzzle {puzzle['puzzle_id']} fails checker: {errors}")


def _calls(llm):
    return getattr(llm, "calls_made", 0)


def _verify_log(out_dir, completed_rounds, pending=None):
    path = out_dir / "improvement_log.md"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    last = completed_rounds - (1 if pending else 0)
    for index in range(last):
        if f"## Round {index + 1} —" not in text:
            raise RuntimeError(
                f"improvement_log.md in {out_dir} is missing round "
                f"{index + 1}; use a fresh --out folder")
    if pending and f"## Round {pending['round']} —" in text \
            and pending["lesson"] not in text:
        raise RuntimeError(
            f"improvement_log.md in {out_dir} has a truncated round "
            f"{pending['round']} entry; use a fresh --out folder")


def _load_state(out_dir, dates, initial_policy, seed):
    path = out_dir / "state.json"
    if not path.exists():
        leftovers = sorted(out_dir.glob("round-*.json")) + (
            [out_dir / "improvement_log.md"]
            if (out_dir / "improvement_log.md").exists() else [])
        if leftovers:
            raise RuntimeError(
                f"{out_dir} has outputs but no checkpoint "
                f"({[p.name for p in leftovers]}); rerunning would "
                "desynchronise the log from the puzzles — "
                "use a fresh --out folder")
        return {
            "dates": list(dates),
            "seed": seed,
            "completed_rounds": 0,
            "policy": copy.deepcopy(initial_policy),
            "best_policy": None,
            "best_score": None,
            "tried_settings": [],
            "pending_log": None,
        }
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        completed = state["completed_rounds"]
        checkpoint_dates = state["dates"]
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise RuntimeError(
            f"checkpoint {path} is corrupt ({error}); "
            "use a fresh --out folder") from error
    if checkpoint_dates != list(dates) or state.get("seed") != seed:
        raise RuntimeError(
            f"checkpoint in {out_dir} is for dates {checkpoint_dates} "
            f"seed {state.get('seed')}, not {list(dates)} seed {seed}; "
            "use a fresh --out folder")
    for index in range(completed):
        round_file = out_dir / f"round-{index + 1}.json"
        try:
            puzzle = json.loads(round_file.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            raise RuntimeError(
                f"{round_file} is missing or corrupt ({error}); "
                "use a fresh --out folder") from error
        if puzzle.get("news_date") != dates[index] \
                or check_puzzle.check(puzzle):
            raise RuntimeError(
                f"{round_file} does not verify for {dates[index]}; "
                "use a fresh --out folder")
    if completed and not state.get("pending_log"):
        _verify_log(out_dir, completed)
    print(f"resuming: {completed} rounds done")
    return state


def _write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def validate_dates(dates, final_dates):
    """All dates checked before any model/news call spends quota."""
    if len(set(dates)) != 5:
        return "--dates must be 5 different days"
    if final_dates:
        if len(set(final_dates)) != 3:
            return "--final-dates must be 3 different days"
        if set(final_dates) & set(dates):
            return "final dates must be unseen: no overlap with rounds"
    utc_today = datetime.datetime.now(datetime.timezone.utc).date()
    for value in list(dates) + list(final_dates or []):
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return f"bad date {value!r}: use YYYY-MM-DD"
        try:
            parsed = datetime.date.fromisoformat(value)
        except ValueError:
            return f"bad date {value!r}: use YYYY-MM-DD"
        if parsed >= utc_today:
            return (f"{value} is not a complete UTC day yet "
                    "(complete after 05:30 IST the next morning)")
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", nargs=5, required=True,
                        help="5 round dates, YYYY-MM-DD, different days")
    parser.add_argument("--final-dates", nargs=3,
                        help="3 unseen final dates, incl. day before "
                             "submission")
    parser.add_argument("--out", default="output")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    error = validate_dates(args.dates, args.final_dates)
    if error:
        parser.error(error)

    load_env(ROOT / ".env")
    personas = json.loads(
        (ROOT / "config" / "personas.json").read_text(encoding="utf-8"))
    initial_policy = json.loads(
        (ROOT / "config" / "policy_initial.json").read_text(encoding="utf-8"))
    llm = LLMClient()
    news = GuardianNews()
    policy = run_rounds(llm, news, personas, initial_policy,
                        args.dates, args.out, seed=args.seed)
    print(f"final policy v{policy['version']}: {policy['topic_mix']} "
          f"headline {policy['headline_answers']} "
          f"clues {policy['clue_style']}")
    print(f"model calls: {llm.calls_made} live, {llm.cache_hits} cached")
    if args.final_dates:
        run_final(llm, news, personas, policy, args.final_dates, args.out,
                  seed=args.seed + 100)
        print(f"model calls total: {llm.calls_made} live, "
              f"{llm.cache_hits} cached")
    return 0


if __name__ == "__main__":
    sys.exit(main())
