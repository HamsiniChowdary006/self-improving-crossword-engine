"""Config invariants: the decisions locked before any results are seen.

Run: python3 -m unittest discover -s tests
"""
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load(name):
    return json.loads((ROOT / "config" / name).read_text())


class TestPersonas(unittest.TestCase):
    def test_personas_exact(self):
        self.assertEqual(
            load("personas.json"),
            {
                "sports_fan": {"reads_full": ["sports"], "miss_limit": 3},
                "entertainment_fan": {
                    "reads_full": ["entertainment"],
                    "miss_limit": 4,
                },
                "current_affairs_fan": {
                    "reads_full": ["current_affairs"],
                    "miss_limit": 6,
                },
            },
        )


class TestInitialPolicy(unittest.TestCase):
    def test_initial_policy_exact(self):
        # Fixed before any results: improvement is measured from this baseline.
        self.assertEqual(
            load("policy_initial.json"),
            {
                "version": 1,
                "topic_mix": {
                    "sports": 3,
                    "entertainment": 3,
                    "current_affairs": 2,
                },
                "headline_answers": {
                    "sports": 1,
                    "entertainment": 1,
                    "current_affairs": 1,
                },
                "clue_style": {
                    "sports": "medium",
                    "entertainment": "medium",
                    "current_affairs": "medium",
                },
                "lessons": [],
            },
        )


class TestGitignore(unittest.TestCase):
    def test_secrets_and_article_bodies_stay_out(self):
        lines = (ROOT / ".gitignore").read_text().splitlines()
        for required in (".env*", "!.env.example", "data/news/", ".cache/"):
            self.assertIn(required, lines)


if __name__ == "__main__":
    unittest.main()
