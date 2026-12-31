"""grid.py tests. The strongest check: build a full puzzle from a placed
grid and run the assignment's own checker on it.

Run: python3 -m unittest discover -s tests
"""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import check_puzzle
from src.grid import place

SAMPLE_WORDS = ["TRAILER", "WICKET", "ALBUM", "BUDGET",
                "MEDAL", "MERGER", "ACTOR", "SINGER"]


def as_puzzle(grid, placements):
    return {
        "puzzle_id": "test",
        "news_date": "2026-12-30",
        "grid": grid,
        "words": [
            {**p, "clue": "a clue", "topic": "other",
             "source": {"title": "t", "url": "https://example.com/x",
                        "published_date": "2026-12-30"}}
            for p in placements
        ],
        "plays": [
            {"persona": persona, "attempts": [], "gave_up": False,
             "words_solved": 0}
            for persona in ("sports_fan", "entertainment_fan",
                            "current_affairs_fan")
        ],
    }


class TestPlace(unittest.TestCase):
    def test_sample_words_fit_and_pass_checker(self):
        result = place(SAMPLE_WORDS, seed=8)
        self.assertIsNotNone(result)
        grid, placements = result
        self.assertEqual(len(placements), 8)
        self.assertEqual(check_puzzle.check(as_puzzle(grid, placements)), [])

    def test_many_seeds_all_pass_checker(self):
        for seed in (0, 2, 5, 8, 9):  # known-fast seeds for this set
            result = place(SAMPLE_WORDS, seed=seed)
            self.assertIsNotNone(result, f"seed {seed}")
            grid, placements = result
            self.assertEqual(
                check_puzzle.check(as_puzzle(grid, placements)), [],
                f"seed {seed}",
            )

    def test_same_seed_same_layout(self):
        first = place(SAMPLE_WORDS, seed=8)
        self.assertIsNotNone(first)
        self.assertEqual(first, place(SAMPLE_WORDS, seed=8))

    def test_words_with_no_shared_letters_cannot_fit(self):
        words = ["ABC", "DEF", "GHI", "JKL", "MNO", "PQR", "STU", "VWX"]
        self.assertIsNone(place(words, seed=1))

    def test_rejects_unplaceable_words(self):
        good = ["CAT", "DOG", "SUN", "RUN", "FUN", "BIG", "RED"]
        for bad in ("lower", "AB", "TOOLONGWORDX", "HAS SPACE", None, 123):
            with self.assertRaises(ValueError):
                place(good + [bad])
        with self.assertRaises(ValueError):
            place(good + ["CAT"])  # duplicate
        with self.assertRaises(ValueError):
            place(good)  # exactly 8 words, always
        with self.assertRaises(ValueError):
            place(SAMPLE_WORDS, seed=None)
        with self.assertRaises(ValueError):
            place(None)
        for budget in (0, -5, True, 1.5, None):
            with self.assertRaises(ValueError):
                place(SAMPLE_WORDS, attempts=budget)
            with self.assertRaises(ValueError):
                place(SAMPLE_WORDS, max_nodes=budget)

    def test_shared_letters_but_impossible_returns_none(self):
        # Exercises search exhaustion, not the no-shared-letters shortcut.
        words = ["CAT", "DOG", "SUN", "RUN", "FUN", "BIG", "RED", "TOP"]
        self.assertIsNone(place(words, seed=1, attempts=50))

    def test_placements_cover_every_word_once(self):
        _, placements = place(SAMPLE_WORDS, seed=8)
        self.assertEqual(sorted(p["answer"] for p in placements),
                         sorted(SAMPLE_WORDS))
        self.assertEqual(len({p["id"] for p in placements}), 8)


if __name__ == "__main__":
    unittest.main()
