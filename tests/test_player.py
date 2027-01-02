"""player.py tests with a fake model: no network, no quota.

Run: python3 -m unittest discover -s tests
"""
import pathlib
import copy
import re
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import check_puzzle
from src.grid import place
from src.player import play_puzzle

DATE = "2026-12-30"
WORDS = ["TRAILER", "WICKET", "ALBUM", "BUDGET",
         "MEDAL", "MERGER", "ACTOR", "SINGER"]
PERSONAS = {
    "sports_fan": {"miss_limit": 3, "reads_full": ["sports"]},
    "entertainment_fan": {"miss_limit": 4, "reads_full": ["entertainment"]},
    "current_affairs_fan": {"miss_limit": 6,
                            "reads_full": ["current_affairs"]},
}
ARTICLES = {
    topic: [{
        "id": f"{topic}/1", "topic": topic,
        "title": f"A {topic} headline",
        "url": f"https://example.com/{topic}/1",
        "published_date": DATE,
        "body": f"Body text about {topic} events today. " * 10,
    }]
    for topic in ("sports", "entertainment", "current_affairs")
}


def make_puzzle():
    grid, placements = place(WORDS, seed=8)
    return {
        "puzzle_id": "test", "news_date": DATE, "grid": grid,
        "words": [
            {**p, "clue": f"Clue for {p['id']}", "topic": "other",
             "source": {"title": "t", "url": "https://example.com/x",
                        "published_date": DATE}}
            for p in placements
        ],
    }


class FakeLLM:
    """Guesses from a script: correct, wrong, or a fixed reply queue."""

    def __init__(self, puzzle, mode="correct", queue=None):
        self.answers = {w["id"]: w["answer"] for w in puzzle["words"]}
        self.mode = mode
        self.queue = list(queue or [])
        self.prompts = []

    def generate_json(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if self.queue:
            return self.queue.pop(0)
        word_id = re.search(r"\n(\d+[AD]):", prompt).group(1)
        if self.mode == "correct":
            return {"word_id": word_id, "guess": self.answers[word_id]}
        return {"word_id": word_id, "guess": "XXXXXX"}


class TestPlayPuzzle(unittest.TestCase):
    def test_solve_all_passes_checker(self):
        puzzle = make_puzzle()
        plays = play_puzzle(FakeLLM(puzzle), puzzle, ARTICLES, PERSONAS)
        for play in plays:
            self.assertEqual(play["words_solved"], 8)
            self.assertFalse(play["gave_up"])
            self.assertEqual(len(play["attempts"]), 8)
        puzzle["plays"] = plays
        self.assertEqual(check_puzzle.check(puzzle), [])

    def test_give_up_at_miss_limit(self):
        puzzle = make_puzzle()
        plays = play_puzzle(
            FakeLLM(puzzle, mode="wrong"), puzzle, ARTICLES, PERSONAS)
        by_persona = {p["persona"]: p for p in plays}
        self.assertEqual(len(by_persona["sports_fan"]["attempts"]), 3)
        self.assertEqual(len(by_persona["entertainment_fan"]["attempts"]), 4)
        self.assertEqual(
            len(by_persona["current_affairs_fan"]["attempts"]), 6)
        for play in plays:
            self.assertTrue(play["gave_up"])
            self.assertEqual(play["words_solved"], 0)
        puzzle["plays"] = plays
        self.assertEqual(check_puzzle.check(puzzle), [])

    def test_answers_and_sources_never_in_prompt(self):
        puzzle = make_puzzle()
        llm = FakeLLM(puzzle, mode="wrong")
        play_puzzle(llm, puzzle, ARTICLES, PERSONAS)
        for prompt in llm.prompts:
            for answer in WORDS:
                self.assertNotIn(answer, prompt)
            self.assertNotIn("example.com", prompt)
            self.assertNotIn("headline_findable", prompt)

    def test_reading_material_matches_persona(self):
        puzzle = make_puzzle()
        llm = FakeLLM(puzzle, mode="wrong")
        play_puzzle(llm, puzzle, ARTICLES,
                    {"sports_fan": PERSONAS["sports_fan"]})
        prompt = llm.prompts[0]
        self.assertIn("Full sports articles", prompt)
        self.assertIn("entertainment headlines", prompt)
        self.assertIn("Body text about sports", prompt)
        self.assertNotIn("Body text about entertainment", prompt)

    def test_excerpt_cut_at_3000_chars(self):
        articles = copy.deepcopy(ARTICLES)
        articles["sports"][0]["body"] = "x" * 3000 + "PASTCUTMARKER"
        llm = FakeLLM(make_puzzle(), mode="wrong")
        play_puzzle(llm, make_puzzle(), articles,
                    {"sports_fan": PERSONAS["sports_fan"]})
        self.assertNotIn("PASTCUTMARKER", llm.prompts[0])
        self.assertIn("x" * 3000, llm.prompts[0])

    def test_crossing_letters_revealed_after_solve(self):
        puzzle = make_puzzle()
        llm = FakeLLM(puzzle)
        play_puzzle(llm, puzzle, ARTICLES,
                    {"sports_fan": PERSONAS["sports_fan"]})
        # Second turn: some pattern shows a revealed letter, not all _.
        patterns = re.findall(r"\[([A-Z_ ]+)\]", llm.prompts[1])
        self.assertTrue(any("_" in p and re.search(r"[A-Z]", p)
                            for p in patterns))

    def test_malformed_reply_retried_once_then_miss(self):
        puzzle = make_puzzle()
        llm = FakeLLM(puzzle, queue=[{"nonsense": True}] * 6)
        plays = play_puzzle(llm, puzzle, ARTICLES,
                            {"sports_fan": PERSONAS["sports_fan"]})
        self.assertEqual(len(plays[0]["attempts"]), 3)
        self.assertTrue(plays[0]["gave_up"])
        self.assertTrue(all(a["guess"] == "" for a in plays[0]["attempts"]))


    def test_malformed_then_valid_reply_solves(self):
        puzzle = make_puzzle()
        first_id = sorted(w["id"] for w in puzzle["words"])[0]
        answer = next(w["answer"] for w in puzzle["words"]
                      if w["id"] == first_id)
        llm = FakeLLM(puzzle, queue=[
            {"word_id": "99Z", "guess": "NOPE"},
            {"word_id": first_id, "guess": answer},
        ])
        plays = play_puzzle(llm, puzzle, ARTICLES,
                            {"sports_fan": PERSONAS["sports_fan"]})
        self.assertEqual(plays[0]["attempts"][0],
                         {"word": first_id, "guess": answer})

    def test_bad_persona_config_rejected(self):
        puzzle = make_puzzle()
        with self.assertRaises(ValueError):
            play_puzzle(FakeLLM(puzzle), puzzle, ARTICLES,
                        {"sports_fan": {"miss_limit": 3,
                                        "reads_full": ["sport"]}})


    def test_persona_redefinition_rejected(self):
        puzzle = make_puzzle()
        with self.assertRaises(ValueError):
            play_puzzle(FakeLLM(puzzle), puzzle, ARTICLES,
                        {"sports_fan": {"miss_limit": 99,
                                        "reads_full": ["entertainment"]}})


if __name__ == "__main__":
    unittest.main()
