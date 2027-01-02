"""Improver: read one round's plays, update the creator policy.

Deterministic rules, no model calls — the same plays always produce the
same next policy, so improvement is auditable in the log. Locked limits:
at most 2 settings changed per round, by 1 step each; topic mix 2-4 per
topic totalling 8; headline answers 0..topic count; clue style
easy/medium/hard. Score = total distance of all personas from the 5-6
target range (0 is best). Rollback: if a round scores at least 2 worse
than the best so far, revert to the best policy.
"""
import copy

PERSONA_TOPIC = {
    "sports_fan": "sports",
    "entertainment_fan": "entertainment",
    "current_affairs_fan": "current_affairs",
}
CLUE_STEPS = ["easy", "medium", "hard"]
MAX_CHANGES = 2
MAX_LESSONS = 5


def score(plays):
    """Total distance from the 5-6 target range across personas."""
    _validate_plays(plays)
    return sum(
        max(0, 5 - play["words_solved"], play["words_solved"] - 6)
        for play in plays
    )


def improve(policy, plays, best_policy=None, best_score=None,
            tried_settings=None, puzzle=None):
    """Returns (new_policy, report).

    report: {score, changes, lesson, rolled_back}
    best_policy is the policy that produced best_score (the best round
    before this one) — not the policy improvement returned after it.
    tried_settings is an iterable of settings dicts already played;
    a mix shift back to tried settings is refused, so the creator does
    not spend rounds undoing its own previous change. puzzle, when given,
    lets the lesson name the words each persona missed.
    """
    _validate_plays(plays)
    current_score = score(plays)
    if best_policy is not None and best_score is not None \
            and current_score >= best_score + 2 \
            and _settings(policy) != _settings(best_policy):
        new_policy = copy.deepcopy(best_policy)
        new_policy["version"] = policy["version"] + 1
        lesson = (
            f"Round scored {current_score}, at least 2 worse than the "
            f"best ({best_score}); rolled back to policy "
            f"v{best_policy['version']} settings."
        )
        lesson += _missed(puzzle, plays)
        new_policy["lessons"] = _with_lesson(policy, lesson)
        return new_policy, {
            "score": current_score,
            "changes": [f"rollback to v{best_policy['version']} settings"],
            "lesson": lesson,
            "rolled_back": True,
        }

    new_policy = copy.deepcopy(policy)
    new_policy["version"] = policy["version"] + 1
    changes = []
    changed_topics = set()
    moved = set()
    tried = {_settings_key(t) for t in (tried_settings or [])} | {_settings_key(policy)}
    # Largest deviation first, so the 2-change budget goes where it hurts.
    ranked = sorted(
        plays,
        key=lambda p: -max(0, 5 - p["words_solved"], p["words_solved"] - 6),
    )
    for play in ranked:
        if len(changes) >= MAX_CHANGES:
            break
        solved = play["words_solved"]
        topic = PERSONA_TOPIC[play["persona"]]
        if solved < 5:
            change = _make_easier(new_policy, topic, plays, tried, moved)
        elif solved > 6:
            change = _make_harder(new_policy, topic, plays, tried, moved)
        else:
            continue
        if change:
            changes.append(change)
            changed_topics.add(topic)

    if changes:
        lesson = _lesson(plays, changes, changed_topics)
    elif current_score == 0:
        lesson = (
            "All personas solved 5-6 of 8; policy unchanged apart from "
            "this lesson."
        )
    else:
        out = ", ".join(
            f"{p['persona']} solved {p['words_solved']}/8"
            for p in plays
            if not 5 <= p["words_solved"] <= 6
        )
        lesson = (
            f"{out}, but no lever could be moved this round; "
            "policy unchanged."
        )
    lesson += _missed(puzzle, plays)
    new_policy["lessons"] = _with_lesson(policy, lesson)
    return new_policy, {
        "score": current_score,
        "changes": changes,
        "lesson": lesson,
        "rolled_back": False,
    }


def _make_easier(policy, topic, plays, tried, moved):
    """One step easier for this persona. The persona reads its own
    topic's articles and only headlines elsewhere, so the headline lever
    that helps it is headline answers in the OTHER topics; adding
    headline answers in its own topic mostly helps the other personas.
    Order: own clues simpler, mix toward own topic, other-topic
    headlines up. Mix precedes headlines because maxed other-topic
    headlines would leave no donor whose headline count survives a
    mix shift, making the mix lever unreachable.
    """
    step = CLUE_STEPS.index(policy["clue_style"][topic])
    if step > 0:
        policy["clue_style"][topic] = CLUE_STEPS[step - 1]
        moved.add(f"clue_style.{topic}")
        return f"clue_style.{topic} -> {CLUE_STEPS[step - 1]}"
    if "topic_mix" not in moved:
        change = _shift_mix(policy, plays, tried, toward=topic)
        if change:
            moved.add("topic_mix")
            return change
    return _headline_other(policy, topic, +1, plays, moved)


def _make_harder(policy, topic, plays, tried, moved):
    """One step harder, mirror of _make_easier: own clues harder, mix
    away from its topic, then headline answers in the other topics down
    (that is what this persona actually reads there)."""
    step = CLUE_STEPS.index(policy["clue_style"][topic])
    if step < len(CLUE_STEPS) - 1:
        policy["clue_style"][topic] = CLUE_STEPS[step + 1]
        moved.add(f"clue_style.{topic}")
        return f"clue_style.{topic} -> {CLUE_STEPS[step + 1]}"
    if "topic_mix" not in moved:
        change = _shift_mix(policy, plays, tried, away_from=topic)
        if change:
            moved.add("topic_mix")
            return change
    return _headline_other(policy, topic, -1, plays, moved)


def _headline_other(policy, topic, delta, plays, moved):
    """Move one other topic's headline count by delta. The third persona
    (neither topic nor the changed one) feels it too: when easing, pick
    the change whose third persona also needs help; when hardening, the
    one whose third persona can best afford it."""
    solved = {PERSONA_TOPIC[p["persona"]]: p["words_solved"] for p in plays}
    candidates = []
    for other in policy["topic_mix"]:
        if other == topic or f"headline_answers.{other}" in moved:
            continue
        value = policy["headline_answers"][other] + delta
        if 0 <= value <= policy["topic_mix"][other]:
            third = next(t for t in policy["topic_mix"]
                         if t not in (topic, other))
            candidates.append((solved[third], other))
    if not candidates:
        return None
    pick = min(candidates) if delta > 0 else max(candidates)
    other = pick[1]
    policy["headline_answers"][other] += delta
    moved.add(f"headline_answers.{other}")
    return f"headline_answers.{other} {'+1' if delta > 0 else '-1'}"


def _missed(puzzle, plays):
    """Lesson fragment naming missed words and their clues per persona,
    from real play, so the creator sees which clue style failed."""
    if not puzzle or not puzzle.get("words"):
        return ""
    words = {w["id"]: w for w in puzzle["words"]}
    parts = []
    for play in plays:
        hit = {a["word"] for a in play.get("attempts", [])
               if "".join(c for c in a.get("guess", "").upper()
                          if c.isalpha())
               == words.get(a.get("word"), {}).get("answer")}
        missed = []
        for wid, w in words.items():
            if wid in hit:
                continue
            clue = w.get("clue")
            clue = clue.strip()[:80] if isinstance(clue, str) else ""
            missed.append(f"{w['answer']}({w['topic']}, clue: {clue!r})"
                          if clue else f"{w['answer']}({w['topic']})")
        if missed:
            parts.append(f"{play['persona']} missed "
                         + ", ".join(missed[:3]))
    return (" " + "; ".join(parts) + ".") if parts else ""


def _shift_mix(policy, plays, tried, toward=None, away_from=None):
    mix = policy["topic_mix"]
    solved = {PERSONA_TOPIC[p["persona"]]: p["words_solved"] for p in plays}
    if toward is not None:
        # Donor: persona solving most, and never one whose headline count
        # would silently clamp — a mix shift must not move a third setting.
        donors = [
            t for t in mix
            if t != toward and mix[t] > 2
            and policy["headline_answers"][t] <= mix[t] - 1
        ]
        if mix[toward] >= 4 or not donors:
            return None
        donor = max(donors, key=lambda t: (solved[t], mix[t]))
        mix[toward] += 1
        mix[donor] -= 1
        if _settings_key(policy) in tried:
            mix[toward] -= 1
            mix[donor] += 1
            return None
        return f"topic_mix.{toward} +1, topic_mix.{donor} -1"
    receivers = [t for t in mix if t != away_from and mix[t] < 4]
    if mix[away_from] <= 2 or not receivers \
            or policy["headline_answers"][away_from] > mix[away_from] - 1:
        return None
    receiver = min(receivers, key=lambda t: (solved[t], mix[t]))
    mix[away_from] -= 1
    mix[receiver] += 1
    if _settings_key(policy) in tried:
        mix[away_from] += 1
        mix[receiver] -= 1
        return None
    return f"topic_mix.{away_from} -1, topic_mix.{receiver} +1"


def _settings(policy):
    return (policy["topic_mix"], policy["headline_answers"],
            policy["clue_style"])


def _settings_key(policy):
    return (
        tuple(sorted(policy["topic_mix"].items())),
        tuple(sorted(policy["headline_answers"].items())),
        tuple(sorted(policy["clue_style"].items())),
    )


def _validate_plays(plays):
    if not isinstance(plays, list):
        raise ValueError(f"plays must be a list, got {type(plays).__name__}")
    personas = [p.get("persona") if isinstance(p, dict) else None
                for p in plays]
    if len(personas) != 3 or set(personas) != set(PERSONA_TOPIC):
        raise ValueError(
            f"plays must be exactly the three personas, got {personas!r}")
    for play in plays:
        solved = play.get("words_solved")
        if not isinstance(solved, int) or isinstance(solved, bool) \
                or not 0 <= solved <= 8:
            raise ValueError(
                f"{play['persona']}: bad words_solved {solved!r}")


def _lesson(plays, changes, changed_topics):
    solved = ", ".join(
        f"{p['persona']} solved {p['words_solved']}/8" for p in plays
    )
    lesson = f"{solved}. Changed: {'; '.join(changes)}."
    unaddressed = [
        p["persona"] for p in plays
        if not 5 <= p["words_solved"] <= 6
        and PERSONA_TOPIC[p["persona"]] not in changed_topics
    ]
    if unaddressed:
        lesson += f" No lever moved for {', '.join(unaddressed)} this round."
    return lesson


def _with_lesson(policy, lesson):
    lessons = list(policy.get("lessons") or []) + [lesson]
    return lessons[-MAX_LESSONS:]
