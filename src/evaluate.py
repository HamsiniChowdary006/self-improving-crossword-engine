"""Held-out evaluation: initial vs final evolved policy on unseen days.

    py -m src.evaluate --dates 2026-12-18 2026-12-19 2026-12-20 \
        --rounds-out output-v2 --out evaluation

Each date gets one puzzle per policy, played 3 times by the frozen
personas. Player replays force fresh model calls (use_cache=False), so
the spread across plays is real variance, not cache. Nothing here feeds
back into the policy: evaluation days are never tuned on, and the
summary includes every date and play, good or bad.

Checkpoint/resume: one JSON file per date+policy, written atomically
after puzzle creation and after each checker-verified play set, so a
quota stop can split the ~450 calls across windows and loses at most
the play set in flight. A resume trusts a file only if it still
verifies for the same date, label, seed and full policy (settings and
lessons, not just version) — a changed setup must use a fresh folder,
never silently mix into one summary.
"""
import argparse
import datetime
import json
import pathlib
import re
import sys

import check_puzzle
from src.creator import create_puzzle
from src.improver import score
from src.llm import LLMClient, load_env
from src.news import GuardianNews
from src.player import play_puzzle

ROOT = pathlib.Path(__file__).resolve().parent.parent
LABELS = ("initial", "final")
PERSONAS = ("sports_fan", "entertainment_fan", "current_affairs_fan")


def load_final_policy(rounds_out, evaluation_dates):
    """Final evolved policy from a finished rounds run.

    Refuses a missing/corrupt checkpoint, unfinished rounds, and any
    overlap between evaluation dates and the round dates the policy
    was tuned on — held-out means held out.
    """
    path = pathlib.Path(rounds_out) / "state.json"
    if not path.exists():
        raise RuntimeError(
            f"no rounds checkpoint at {path}; run the improvement "
            "rounds first (--rounds-out must be that output folder)")
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        round_dates = state["dates"]
        completed = state["completed_rounds"]
        policy = state["policy"]
        version = policy["version"]
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise RuntimeError(
            f"rounds checkpoint {path} is corrupt ({error})") from error
    if not isinstance(round_dates, list) or not round_dates \
            or not all(isinstance(d, str) for d in round_dates) \
            or not isinstance(completed, int) \
            or isinstance(completed, bool) \
            or not isinstance(policy, dict) \
            or not isinstance(version, int) or isinstance(version, bool):
        raise RuntimeError(f"rounds checkpoint {path} is corrupt")
    if completed != len(round_dates):
        raise RuntimeError(
            f"rounds in {rounds_out} are unfinished "
            f"({completed}/{len(round_dates)} done); finish them "
            "before evaluating the final policy")
    overlap = sorted(set(evaluation_dates) & set(round_dates))
    if overlap:
        raise RuntimeError(
            f"evaluation dates {overlap} overlap round dates "
            f"{round_dates}; evaluation must use unseen days")
    return policy


def validate_evaluation_dates(dates):
    """All dates checked before any model/news call spends quota."""
    if len(dates) != 3 or len(set(dates)) != 3:
        return "--dates must be 3 different days"
    utc_today = datetime.datetime.now(datetime.timezone.utc).date()
    for value in dates:
        if not isinstance(value, str) \
                or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return f"bad date {value!r}: use YYYY-MM-DD"
        try:
            parsed = datetime.date.fromisoformat(value)
        except ValueError:
            return f"bad date {value!r}: use YYYY-MM-DD"
        if parsed >= utc_today:
            return (f"{value} is not a complete UTC day yet "
                    "(complete after 05:30 IST the next morning)")
    return None


def run_evaluation(llm, news, personas, initial_policy, final_policy,
                   dates, out_dir, seed=0, plays=3):
    """Evaluate both policies on every date; returns the summary dict."""
    error = validate_evaluation_dates(dates)
    if error:
        raise ValueError(error)
    if not isinstance(plays, int) or isinstance(plays, bool) or plays < 1:
        raise ValueError(f"--plays must be a positive int, got {plays!r}")
    policies = {"initial": initial_policy, "final": final_policy}
    model = getattr(llm, "model", None)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # A summary from an earlier run must not look current if this
    # run fails partway; it is rewritten only on completion.
    (out_dir / "summary.json").unlink(missing_ok=True)
    records = {}
    for index, news_date in enumerate(dates):
        articles = None  # fetched once per date, only if a label is missing
        for label_index, label in enumerate(LABELS):
            policy = policies[label]
            path = out_dir / f"{news_date}-{label}.json"
            record = None
            if path.exists():
                record = _load_record(path, news_date, label, policy,
                                      seed, model, plays)
                if len(record["plays"]) == plays:
                    print(f"{news_date} {label}: already done, skipped "
                          f"(scores {_scores(record)})")
                    records[(news_date, label)] = record
                    continue
                print(f"{news_date} {label}: resuming with "
                      f"{len(record['plays'])}/{plays} play sets done")
            calls_before = _calls(llm)
            if articles is None:
                articles = news.fetch_day(news_date)
            if record is None:
                puzzle, meta = create_puzzle(
                    llm, policy, articles, news_date,
                    seed=seed + 1000 + index * 10 + label_index)
                record = {
                    "date": news_date,
                    "label": label,
                    "seed": seed,
                    "model": model,
                    "policy": policy,
                    "policy_version": policy["version"],
                    "meta": meta,
                    "puzzle": puzzle,
                    "plays": [],
                }
                _write_json(path, record)
            puzzle = record["puzzle"]
            while len(record["plays"]) < plays:
                play_set = play_puzzle(llm, puzzle, articles, personas,
                                       use_cache=False)
                _verify(puzzle, play_set)
                record["plays"].append(play_set)
                _write_json(path, record)
            records[(news_date, label)] = record
            print(f"{news_date} {label} v{policy['version']}: "
                  f"scores {_scores(record)} "
                  f"| live calls {_calls(llm) - calls_before}")
    summary = summarise(records, dates, policies, plays,
                        seed=seed, model=model)
    _write_json(out_dir / "summary.json", summary)
    _print_summary(summary)
    return summary


def summarise(records, dates, policies, plays, seed=None, model=None):
    """Every date/play included; lower mean score is better (0 = all
    personas inside the 5-6 target on every play)."""
    summary = {
        "dates": list(dates),
        "seed": seed,
        "model": model,
        "plays_per_puzzle": plays,
        "policies": {},
        "per_date": {},
    }
    for label in LABELS:
        label_records = [records[(d, label)] for d in dates]
        summary["policies"][label] = {
            "policy_version": policies[label]["version"],
            **_stats(label_records),
        }
    for news_date in dates:
        summary["per_date"][news_date] = {
            label: _stats([records[(news_date, label)]])
            for label in LABELS
        }
    return summary


def _stats(records):
    play_sets = [play_set for record in records
                 for play_set in record["plays"]]
    scores = [score(play_set) for play_set in play_sets]
    solved = {persona: [] for persona in PERSONAS}
    for play_set in play_sets:
        for play in play_set:
            solved[play["persona"]].append(play["words_solved"])
    all_solved = [value for values in solved.values() for value in values]
    return {
        "scores": scores,
        "mean_score": round(sum(scores) / len(scores), 4),
        "per_persona_mean_solved": {
            persona: round(sum(values) / len(values), 4)
            for persona, values in solved.items()
        },
        "in_target_fraction": round(
            sum(1 for value in all_solved if 5 <= value <= 6)
            / len(all_solved), 4),
        "play_sets": len(play_sets),
        "persona_plays": len(all_solved),
    }


def _scores(record):
    return [score(play_set) for play_set in record["plays"]]


def _load_record(path, news_date, label, policy, seed, model, plays):
    """Existing checkpoint, complete or partial (plays <= requested).

    Seed and the full policy must match exactly: same version number
    with different settings/lessons is a different setup, and mixing
    setups into one summary would corrupt the evidence.
    """
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as error:
        raise RuntimeError(
            f"{path} is corrupt ({error}); "
            "use a fresh --out folder") from error
    try:
        verified = (
            isinstance(record, dict)
            and record.get("date") == news_date
            and record.get("label") == label
            and record.get("seed") == seed
            and record.get("model") == model
            and record.get("policy") == policy
            and record.get("policy_version") == policy["version"]
            and isinstance(record.get("plays"), list)
            and len(record["plays"]) <= plays
            and record["puzzle"].get("news_date") == news_date
            and record["puzzle"].get("puzzle_id", "").endswith(
                f"-v{policy['version']}")
            and all(not check_puzzle.check(
                        {**record["puzzle"], "plays": play_set})
                    for play_set in record["plays"])
        )
        if verified:
            _scores(record)  # personas/words_solved shape, via improver
    except (KeyError, TypeError, ValueError, AttributeError):
        verified = False
    if not verified:
        raise RuntimeError(
            f"{path} exists but does not verify for {news_date} "
            f"{label} v{policy['version']} seed {seed} model {model} "
            f"x{plays} plays; use a fresh --out folder")
    return record


def _verify(puzzle, play_set):
    errors = check_puzzle.check({**puzzle, "plays": play_set})
    if errors:
        raise RuntimeError(
            f"puzzle {puzzle['puzzle_id']} fails checker: {errors}")
    score(play_set)


def _calls(llm):
    return getattr(llm, "calls_made", 0)


def _write_json(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _print_summary(summary):
    print("evaluation summary (mean score: distance from 5-6 target, "
          "lower is better)")
    for label in LABELS:
        stats = summary["policies"][label]
        means = ", ".join(
            f"{persona} {value}"
            for persona, value in stats["per_persona_mean_solved"].items())
        print(f"{label} v{stats['policy_version']}: "
              f"mean score {stats['mean_score']} "
              f"(scores {stats['scores']}) | {means} | "
              f"in-target {stats['in_target_fraction']}")
    for news_date, per_label in summary["per_date"].items():
        print(f"{news_date}: " + " | ".join(
            f"{label} mean score {per_label[label]['mean_score']} "
            f"(scores {per_label[label]['scores']})"
            for label in LABELS))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", nargs=3, required=True,
                        help="3 unseen evaluation dates, YYYY-MM-DD, "
                             "different days, no overlap with rounds")
    parser.add_argument("--rounds-out", default="output-v2",
                        help="rounds output folder holding state.json "
                             "with the final evolved policy")
    parser.add_argument("--out", default="evaluation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plays", type=int, default=3,
                        help="plays per puzzle (locked design: 3)")
    args = parser.parse_args(argv)
    error = validate_evaluation_dates(args.dates)
    if error:
        parser.error(error)
    try:
        final_policy = load_final_policy(args.rounds_out, args.dates)
    except RuntimeError as error:
        parser.error(str(error))

    load_env(ROOT / ".env")
    personas = json.loads(
        (ROOT / "config" / "personas.json").read_text(encoding="utf-8"))
    initial_policy = json.loads(
        (ROOT / "config" / "policy_initial.json").read_text(encoding="utf-8"))
    llm = LLMClient()
    news = GuardianNews()
    run_evaluation(llm, news, personas, initial_policy, final_policy,
                   args.dates, args.out, seed=args.seed, plays=args.plays)
    print(f"model calls: {llm.calls_made} live, {llm.cache_hits} cached")
    return 0


if __name__ == "__main__":
    sys.exit(main())
