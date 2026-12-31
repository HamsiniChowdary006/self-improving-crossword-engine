"""Config invariants: the decisions locked before any results are seen.

Run: python3 -m unittest discover -s tests
"""
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
TOPICS = {"sports", "entertainment", "current_affairs"}


def load(name):
    return json.loads((ROOT / "config" / name).read_text())


class TestPersonas(unittest.TestCase):
    def test_personas_and_miss_limits(self):
        personas = load("personas.json")
        self.assertEqual(
            {name: p["miss_limit"] for name, p in personas.items()},
            {"sports_fan": 3, "entertainment_fan": 4, "current_affairs_fan": 6},
        )
        for persona in personas.values():
            self.assertTrue(set(persona["reads_full"]) <= TOPICS)
            self.assertEqual(len(persona["reads_full"]), 1)


class TestInitialPolicy(unittest.TestCase):
    def test_topic_mix_totals_eight_within_bounds(self):
        policy = load("policy_initial.json")
        self.assertEqual(set(policy["topic_mix"]), TOPICS)
        self.assertEqual(sum(policy["topic_mix"].values()), 8)
        for count in policy["topic_mix"].values():
            self.assertTrue(2 <= count <= 4)

    def test_headline_answers_within_topic_count(self):
        policy = load("policy_initial.json")
        for topic, count in policy["headline_answers"].items():
            self.assertTrue(0 <= count <= policy["topic_mix"][topic])

    def test_clue_styles_valid(self):
        policy = load("policy_initial.json")
        self.assertEqual(set(policy["clue_style"]), TOPICS)
        for style in policy["clue_style"].values():
            self.assertIn(style, {"easy", "medium", "hard"})


if __name__ == "__main__":
    unittest.main()
