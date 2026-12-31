"""Creator agent: one day's news + a policy -> one crossword puzzle.

The model proposes candidate answers/clues per topic; code validates
every candidate (shape, source, clue does not contain the answer),
selects a subset matching the policy (topic mix, headline-findable
count per topic, at most 2 names), and fits it with grid.place().

Grid failure fallback, in the locked order, each step logged in meta:
1. more candidates (another model call per topic, new answers only)
2. headline count per topic changed by 1
3. topic mix changed by 1 (still 8 words, 2-4 per topic)
Always exactly 8 connected words.
"""
import itertools
import random
import re

from src.grid import place

TOPICS = ("sports", "entertainment", "current_affairs")
CANDIDATES_PER_TOPIC = 12
ARTICLES_PER_TOPIC = 12
BODY_EXCERPT_CHARS = 800
MAX_GRID_TRIES = 40  # shared across all fallback stages
MAX_NAMES = 2

CLUE_STYLE_GUIDE = {
    "easy": "direct: state what happened plainly, answer is the obvious word",
    "medium": "indirect: describe the event without naming the answer's category",
    "hard": "oblique: hint at the event sideways; fair, but needs thought",
}


class CreatorError(RuntimeError):
    pass


def create_puzzle(llm, policy, articles_by_topic, news_date, seed=0):
    """Returns (puzzle, meta). Puzzle has no plays yet (player adds them)."""
    _validate_policy(policy)
    for topic in TOPICS:
        for article in articles_by_topic.get(topic, []):
            if article.get("published_date") != news_date:
                raise CreatorError(
                    f"article {article.get('id')} is dated "
                    f"{article.get('published_date')}, not {news_date}"
                )
    rng = random.Random(seed)
    budget = [MAX_GRID_TRIES]
    candidates = {
        topic: _generate_candidates(
            llm, policy, topic, articles_by_topic.get(topic, []), exclude=set()
        )
        for topic in TOPICS
    }
    relaxations = []

    result = _try_select(
        candidates, policy["topic_mix"], policy["headline_answers"],
        rng, budget)
    if result is None:
        # Fallback 1: more candidates, including other lengths.
        relaxations.append("more_candidates")
        for topic in TOPICS:
            known = {c["answer"] for c in candidates[topic]}
            extra = _generate_candidates(
                llm, policy, topic, articles_by_topic.get(topic, []),
                exclude=known,
            )
            candidates[topic].extend(
                c for c in extra if c["answer"] not in known
            )
        result = _try_select(
            candidates, policy["topic_mix"], policy["headline_answers"],
            rng, budget)
    if result is None:
        # Fallback 2: headline count by 1, per topic, either direction.
        for topic in TOPICS:
            for delta in (-1, 1):
                headline = dict(policy["headline_answers"])
                headline[topic] += delta
                if not 0 <= headline[topic] <= policy["topic_mix"][topic]:
                    continue
                result = _try_select(
                    candidates, policy["topic_mix"], headline, rng, budget)
                if result is not None:
                    relaxations.append(f"headline_count:{topic}:{delta:+d}")
                    break
            if result is not None:
                break
    if result is None:
        # Fallback 3: topic mix by 1, still totalling 8, 2-4 per topic.
        for give in TOPICS:
            for take in TOPICS:
                if give == take:
                    continue
                mix = dict(policy["topic_mix"])
                mix[give] -= 1
                mix[take] += 1
                if not all(2 <= mix[t] <= 4 for t in TOPICS):
                    continue
                if any(policy["headline_answers"][t] > mix[t]
                       for t in TOPICS):
                    continue
                result = _try_select(
                    candidates, mix, policy["headline_answers"], rng, budget)
                if result is not None:
                    relaxations.append(f"topic_mix:{give}-1:{take}+1")
                    break
            if result is not None:
                break
    if result is None:
        raise CreatorError(
            f"could not build a puzzle for {news_date} even after fallbacks"
        )

    grid, placements, chosen = result
    by_answer = {c["answer"]: c for c in chosen}
    words = []
    for placement in placements:
        candidate = by_answer[placement["answer"]]
        words.append({
            **placement,
            "clue": candidate["clue"],
            "topic": candidate["topic"],
            "source": candidate["source"],
        })
    puzzle = {
        "puzzle_id": f"{news_date}-v{policy['version']}",
        "news_date": news_date,
        "grid": grid,
        "words": words,
    }
    meta = {
        "policy_version": policy["version"],
        "relaxations": relaxations,
        "candidate_counts": {t: len(candidates[t]) for t in TOPICS},
        "topic_mix": {
            t: sum(1 for c in chosen if c["topic"] == t) for t in TOPICS
        },
        "headline_answers": {
            t: sum(1 for c in chosen
                   if c["topic"] == t and c["headline_findable"])
            for t in TOPICS
        },
    }
    return puzzle, meta


def _try_select(candidates, topic_mix, headline_answers, rng, budget):
    """Sample subsets matching mix+headline counts; first that fits wins.
    Grid tries come from the shared budget across all fallback stages."""
    per_topic_combos = []
    for topic in TOPICS:
        pool = candidates[topic]
        combos = [
            combo for combo in itertools.combinations(pool, topic_mix[topic])
            if sum(1 for c in combo if c["headline_findable"])
            == headline_answers[topic]
        ]
        if not combos:
            return None
        rng.shuffle(combos)
        per_topic_combos.append(combos[:60])
    while budget[0] > 0:
        chosen = [c for combos in per_topic_combos
                  for c in rng.choice(combos)]
        if len({c["answer"] for c in chosen}) != 8:
            continue
        if sum(1 for c in chosen if c["kind"] == "name") > MAX_NAMES:
            continue
        budget[0] -= 1
        placed = place(
            [c["answer"] for c in chosen],
            seed=rng.randrange(1_000_000),
        )
        if placed is not None:
            grid, placements = placed
            return grid, placements, chosen
    return None


def _generate_candidates(llm, policy, topic, articles, exclude):
    if not articles:
        raise CreatorError(f"no articles for topic {topic}")
    prompt = _candidate_prompt(policy, topic, articles, exclude)
    reply = llm.generate_json(prompt, temperature=0.7)
    raw = reply.get("candidates") if isinstance(reply, dict) else None
    if not isinstance(raw, list):
        raise CreatorError(f"model returned no candidate list for {topic}")
    by_id = {a["id"]: a for a in articles}
    valid, seen = [], set(exclude)
    for item in raw[: CANDIDATES_PER_TOPIC * 3]:
        candidate = _validate_candidate(item, topic, by_id)
        if candidate is None or candidate["answer"] in seen:
            continue
        seen.add(candidate["answer"])
        valid.append(candidate)
        if len(valid) >= CANDIDATES_PER_TOPIC:
            break
    return valid


def _validate_candidate(item, topic, articles_by_id):
    if not isinstance(item, dict):
        return None
    answer = item.get("answer")
    clue = item.get("clue")
    article = articles_by_id.get(item.get("article_id"))
    if not isinstance(answer, str) or not isinstance(clue, str) \
            or article is None:
        return None
    answer = answer.strip().upper()
    clue = clue.strip()
    if not re.fullmatch(r"[A-Z]{3,9}", answer) or not clue \
            or len(clue) > 160:
        return None
    if answer.lower() in re.sub(r"[^a-z]", "", clue.lower()):
        return None  # checker rule: clue must not contain the answer
    if len(answer) >= 5 and answer[:4].lower() in \
            re.sub(r"[^a-z]", "", clue.lower()):
        return None  # clue gives away the answer's stem
    # The answer must be grounded in its source article as a whole word
    # (CAT inside "Category" is not in the news), plural allowed.
    pattern = rf"\b{answer}(?:e?s)?\b"
    text = f"{article['title']}. {article['body']}"
    if not re.search(pattern, text, re.IGNORECASE):
        return None
    # Headline-findable only if the answer is actually in the headline;
    # otherwise downgrade rather than trust the model's claim.
    headline_findable = item.get("headline_findable") is True and \
        bool(re.search(pattern, article["title"], re.IGNORECASE))
    kind = "name" if item.get("kind") == "name" or \
        _looks_like_name(answer, text) else "familiar"
    return {
        "answer": answer,
        "clue": clue,
        "topic": topic,
        "kind": kind,
        "headline_findable": headline_findable,
        "source": {
            "title": article["title"],
            "url": article["url"],
            "published_date": article["published_date"],
        },
    }


def _looks_like_name(answer, text):
    """Proper-name inference overriding the model's label: every whole-word
    occurrence capitalised, at least one not sentence-initial."""
    occurrences = list(re.finditer(rf"\b{answer}(?:e?s)?\b", text,
                                   re.IGNORECASE))
    if not occurrences:
        return False
    capitalised = [m for m in occurrences if m.group()[0].isupper()]
    if len(capitalised) != len(occurrences):
        return False
    for match in capitalised:
        before = text[:match.start()].rstrip()
        if before and before[-1] not in ".!?":
            return True
    return False


def _validate_policy(policy):
    try:
        mix = policy["topic_mix"]
        headline = policy["headline_answers"]
        style = policy["clue_style"]
        policy["version"]
    except (KeyError, TypeError) as error:
        raise CreatorError(f"policy missing field: {error}") from error
    if set(mix) != set(TOPICS) or sum(mix.values()) != 8 or \
            not all(isinstance(mix[t], int) and 2 <= mix[t] <= 4
                    for t in TOPICS):
        raise CreatorError(f"bad topic_mix: {mix}")
    if set(headline) != set(TOPICS) or not all(
            isinstance(headline[t], int) and 0 <= headline[t] <= mix[t]
            for t in TOPICS):
        raise CreatorError(f"bad headline_answers: {headline}")
    if set(style) != set(TOPICS) or not all(
            style[t] in CLUE_STYLE_GUIDE for t in TOPICS):
        raise CreatorError(f"bad clue_style: {style}")


def _candidate_prompt(policy, topic, articles, exclude):
    style = policy["clue_style"][topic]
    lessons = policy.get("lessons") or []
    lines = [
        f"You are creating crossword candidates from today's {topic} news.",
        f"Propose {CANDIDATES_PER_TOPIC} candidates as JSON: "
        '{"candidates": [{"answer": "...", "clue": "...", '
        '"article_id": "...", "headline_findable": true/false, '
        '"kind": "familiar" or "name"}]}',
        "Rules:",
        "- answer: one word, 3-9 letters, A-Z only, no spaces or hyphens",
        "- mostly familiar everyday words; at most 2 well-known names "
        "(kind=name); no obscure names",
        "- the answer must appear in its article's headline or body",
        "- headline_findable=true only when someone reading just the "
        "headline could answer the clue",
        "- pool balance: at least 4 headline-findable candidates and at "
        "least 8 that are not; at most 1 name in this list",
        "- answers with common letters (E, A, R, T, S) and varied lengths "
        "4-7 cross best in a grid; prefer those",
        f"- clue style ({style}): {CLUE_STYLE_GUIDE[style]}",
        "- the clue must not contain the answer or part of it",
    ]
    if lessons:
        lines.append("Lessons from previous rounds:")
        lines.extend(f"- {lesson}" for lesson in lessons)
    if exclude:
        lines.append(
            "Do not repeat these answers: " + ", ".join(sorted(exclude))
        )
    lines.append("\nArticles:")
    for article in articles[:ARTICLES_PER_TOPIC]:
        lines.append(
            f"\n[{article['id']}] {article['title']}\n"
            f"{article['body'][:BODY_EXCERPT_CHARS]}"
        )
    return "\n".join(lines)
