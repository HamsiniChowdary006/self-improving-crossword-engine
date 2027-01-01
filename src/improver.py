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
            tried_settings=None):
    """Returns (new_policy, report).

    report: {score, changes, lesson, rolled_back}
    best_policy is the policy that produced best_score (the best round
    before this one) — not the policy improvement returned after it.
    tried_settings is an iterable of settings dicts already played;
    a mix shift back to tried settings is refused, so the creator does
    not spend rounds undoing its own previous change.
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
    tried = {_settings_key(t) for t in (tried_settings or [])}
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
            change = _make_easier(new_policy, topic, plays, tried)
        elif solved > 6:
            change = _make_harder(new_policy, topic, plays, tried)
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
    new_policy["lessons"] = _with_lesson(policy, lesson)
    return new_policy, {
        "score": current_score,
        "changes": changes,
        "lesson": lesson,
        "rolled_back": False,
    }


def _make_easier(policy, topic, plays, tried):
    """One step easier for this persona: headline first (their lever),
    then clue style, then topic mix."""
    if policy["headline_answers"][topic] < policy["topic_mix"][topic]:
        policy["headline_answers"][topic] += 1
        return f"headline_answers.{topic} +1"
    step = CLUE_STEPS.index(policy["clue_style"][topic])
    if step > 0:
        policy["clue_style"][topic] = CLUE_STEPS[step - 1]
        return f"clue_style.{topic} -> {CLUE_STEPS[step - 1]}"
    return _shift_mix(policy, plays, tried, toward=topic)


def _make_harder(policy, topic, plays, tried):
    """One step harder for this persona: clue style first, then headline
    count, then topic mix. Clue style leads because the persona reads its
    own topic's articles (headlines only for the rest), so removing a
    headline-findable answer barely bites (first 5-round run, 26-30 Dec
    2026: headline cuts left
    scores at 7-8/8 and the policy rolled back to its start); a harder
    clue is the lever that actually slows a strong reader down."""
    step = CLUE_STEPS.index(policy["clue_style"][topic])
    if step < len(CLUE_STEPS) - 1:
        policy["clue_style"][topic] = CLUE_STEPS[step + 1]
        return f"clue_style.{topic} -> {CLUE_STEPS[step + 1]}"
    if policy["headline_answers"][topic] > 0:
        policy["headline_answers"][topic] -= 1
        return f"headline_answers.{topic} -1"
    return _shift_mix(policy, plays, tried, away_from=topic)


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
    if mix[away_from] <= 2 or not receivers:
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
