"""Player agent: three fixed personas play a puzzle they cannot see into.

Each persona reads full articles only for its own topic and headlines for
everything else. It picks the word it is most confident about, one try
per word; code compares guesses, reveals crossing letters from solved
words, tracks the miss streak, and stops at the persona's give-up limit.

Isolation rules, enforced by construction:
- answers, topics, headline flags and sources never enter the prompt
  (the reading material may contain answers naturally — the persona
  read the news, that is the point)
- no memory between puzzles: every play starts from the reading material
- personas never change: same prompt shape and temperature every round

Known player-vs-human difference, stated plainly: "reads full articles"
is the first 12 own-topic articles as 3000-character excerpts (the
creator grounds answers inside the first 800, so gameplay is fair, but
it is excerpts, not full text). A model-call failure propagates and
loses the play; the caller (run.py) must checkpoint per persona.
"""
import re

TOPICS = ("sports", "entertainment", "current_affairs")
FULL_ARTICLES = 12
FULL_EXCERPT_CHARS = 3000
TEMPERATURE = 0.5  # frozen; gives evaluation replays real variance
MAX_FORMAT_RETRIES = 2  # per persona; quota math assumes bounded retries

# Personas never change: exact config pinned, anything else is rejected.
EXPECTED_PERSONAS = {
    "sports_fan": {"miss_limit": 3, "reads_full": ["sports"]},
    "entertainment_fan": {"miss_limit": 4, "reads_full": ["entertainment"]},
    "current_affairs_fan": {"miss_limit": 6,
                            "reads_full": ["current_affairs"]},
}

PERSONA_BLURB = {
    "sports_fan": "a sports fan who reads full sports articles and only "
                  "headlines for everything else",
    "entertainment_fan": "an entertainment fan who reads full film, music "
                         "and celebrity articles and only headlines for "
                         "everything else",
    "current_affairs_fan": "a current-affairs fan who reads full politics, "
                           "business and technology articles and only "
                           "headlines for everything else",
}


def play_puzzle(llm, puzzle, articles_by_topic, personas, use_cache=True):
    """Play all personas; returns plays in checker format.

    use_cache=False forces fresh model calls — evaluation replays must
    be real measurements, not the first play served from cache.
    """
    if len(puzzle["words"]) != 8 or \
            len({w["id"] for w in puzzle["words"]}) != 8:
        raise ValueError("puzzle must have exactly 8 unique word ids")
    for topic in TOPICS:
        for article in articles_by_topic.get(topic, []):
            if not all(isinstance(article.get(field), str)
                       for field in ("title", "body")):
                raise ValueError(
                    f"article {article.get('id')} missing title/body")
    for name, config in personas.items():
        _validate_persona(name, config)
    return [
        _play_persona(
            llm, puzzle, articles_by_topic, name, config, use_cache)
        for name, config in personas.items()
    ]


def _play_persona(llm, puzzle, articles_by_topic, name, config, use_cache):
    reading = _reading_material(config, articles_by_topic)
    words = {w["id"]: w for w in puzzle["words"]}
    remaining = set(words)
    solved = set()
    attempts = []
    miss_streak = 0
    format_retries = 0
    while remaining and miss_streak < config["miss_limit"]:
        prompt = _turn_prompt(name, reading, words, remaining, solved)
        reply = llm.generate_json(
            prompt, temperature=TEMPERATURE, use_cache=use_cache)
        if not _is_valid_reply(reply, remaining) and \
                format_retries < MAX_FORMAT_RETRIES:
            # A format retry, so a reply slip does not burn a word the
            # model never picked; capped per persona for quota honesty.
            format_retries += 1
            reply = llm.generate_json(
                prompt + "\nYour last reply was not valid JSON with a "
                "remaining word_id. Reply only as "
                '{"word_id": "...", "guess": "ONEWORD"}',
                temperature=TEMPERATURE, use_cache=use_cache)
        word_id, guess = _parse_reply(reply, remaining)
        attempts.append({"word": word_id, "guess": guess})
        remaining.discard(word_id)  # one try per word, hit or miss
        if guess == words[word_id]["answer"]:
            solved.add(word_id)
            miss_streak = 0
        else:
            miss_streak += 1
    return {
        "persona": name,
        "attempts": attempts,
        "gave_up": miss_streak >= config["miss_limit"],
        "words_solved": len(solved),
    }


def _is_valid_reply(reply, remaining):
    return isinstance(reply, dict) \
        and reply.get("word_id") in remaining \
        and isinstance(reply.get("guess"), str)


def _validate_persona(name, config):
    if name not in EXPECTED_PERSONAS:
        raise ValueError(f"unknown persona: {name!r}")
    if not isinstance(config, dict) or \
            config.get("miss_limit") != EXPECTED_PERSONAS[name]["miss_limit"] \
            or list(config.get("reads_full") or []) != \
            EXPECTED_PERSONAS[name]["reads_full"]:
        raise ValueError(
            f"{name}: persona config {config!r} differs from the frozen "
            f"{EXPECTED_PERSONAS[name]!r}")


def _parse_reply(reply, remaining):
    """A malformed reply is a miss, not a crash: empty guess on the named
    word if it is still in play, else on the first remaining word."""
    if isinstance(reply, dict):
        word_id = reply.get("word_id")
        guess = reply.get("guess")
        if word_id in remaining and isinstance(guess, str):
            return word_id, re.sub(r"[^A-Z]", "", guess.upper())
        if word_id in remaining:
            return word_id, ""
    return sorted(remaining)[0], ""


def _reading_material(config, articles_by_topic):
    lines = []
    for topic in TOPICS:
        articles = articles_by_topic.get(topic, [])
        if topic in config["reads_full"]:
            lines.append(f"\nFull {topic} articles you read:")
            for article in articles[:FULL_ARTICLES]:
                lines.append(
                    f"\n{article['title']}\n"
                    f"{article['body'][:FULL_EXCERPT_CHARS]}"
                )
        else:
            lines.append(f"\n{topic} headlines you saw:")
            lines.extend(f"- {a['title']}" for a in articles)
    return "\n".join(lines)


def _turn_prompt(name, reading, words, remaining, solved):
    revealed = _revealed_letters(words, solved)
    lines = [
        f"You are {PERSONA_BLURB[name]}. You are playing a crossword "
        "about today's news.",
        reading,
        "\nWords still to solve (id, clue, pattern; _ is unknown):",
    ]
    for word_id in sorted(remaining):
        word = words[word_id]
        pattern = " ".join(
            revealed.get(cell, "_") for cell in _word_cells(word)
        )
        lines.append(f"{word_id}: {word['clue']} [{pattern}]")
    if solved:
        lines.append(f"\nAlready solved: {', '.join(sorted(solved))}")
    lines.append(
        "\nPick the ONE word you are most confident about, based only on "
        "what you read above and the revealed letters. Reply as JSON: "
        '{"word_id": "...", "guess": "ONEWORD"}'
    )
    return "\n".join(lines)


def _word_cells(word):
    dr, dc = (0, 1) if word["direction"] == "across" else (1, 0)
    row, col = word["row"] - 1, word["col"] - 1  # checker rows are 1-based
    return [(row + dr * i, col + dc * i) for i in range(len(word["answer"]))]


def _revealed_letters(words, solved):
    revealed = {}
    for word_id in solved:
        word = words[word_id]
        for cell, letter in zip(_word_cells(word), word["answer"]):
            revealed[cell] = letter
    return revealed
