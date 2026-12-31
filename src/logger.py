"""Improvement log: written by code, one entry per round.

The submission includes this log, so entries are plain Markdown a human
can read: words solved per persona, score, relaxations, what the
creator changed, and the lesson it recorded.
"""
import pathlib


def append_round(path, entry):
    """Append one round entry to the log at `path`, creating it if needed.

    entry: {round, news_date, policy_version, plays, score, relaxations,
            changes, lesson, rolled_back}
    """
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    solved = ", ".join(
        f"{p['persona']} {p['words_solved']}/8" for p in entry["plays"]
    )
    lines = [
        f"## Round {entry['round']} — {entry['news_date']} "
        f"(policy v{entry['policy_version']})",
        "",
        f"- Words solved: {solved}",
        f"- Score (distance from 5-6 target, 0 is best): {entry['score']}",
    ]
    if entry.get("relaxations"):
        lines.append(
            "- Grid relaxations: " + ", ".join(entry["relaxations"]))
    if entry.get("rolled_back"):
        lines.append("- Rolled back to the best previous policy settings.")
    changes = entry.get("changes") or []
    lines.append(
        "- Creator changed: " + ("; ".join(changes) if changes else "nothing")
    )
    lines.append(f"- Lesson: {entry['lesson']}")
    lines.append("")
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if f"## Round {entry['round']} —" in existing:
        return False  # rerun after a crash must not duplicate a round
    with path.open("a", encoding="utf-8") as log:
        if not existing:
            log.write("# Improvement log\n\n")
        elif not existing.endswith("\n"):
            log.write("\n\n")
        log.write("\n".join(lines) + "\n")
    return True
