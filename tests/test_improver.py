"""improver.py + logger.py tests.

Run: python3 -m unittest discover -s tests
"""
import copy
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.improver import improve, score
from src.logger import append_round

POLICY = {
    "version": 1,
    "topic_mix": {"sports": 3, "entertainment": 3, "current_affairs": 2},
    "headline_answers": {"sports": 1, "entertainment": 1,
                         "current_affairs": 1},
    "clue_style": {"sports": "medium", "entertainment": "medium",
                   "current_affairs": "medium"},
    "lessons": [],
}


def plays(sports, entertainment, current_affairs):
    return [
        {"persona": "sports_fan", "words_solved": sports},
        {"persona": "entertainment_fan", "words_solved": entertainment},
        {"persona": "current_affairs_fan", "words_solved": current_affairs},
    ]


class TestScore(unittest.TestCase):
    def test_distance_from_target(self):
        self.assertEqual(score(plays(5, 6, 5)), 0)
        self.assertEqual(score(plays(3, 8, 5)), 4)
        self.assertEqual(score(plays(0, 0, 0)), 15)


class TestImprove(unittest.TestCase):
    def test_too_hard_raises_headline_count(self):
        new_policy, report = improve(POLICY, plays(2, 5, 6))
        self.assertEqual(new_policy["headline_answers"]["sports"], 2)
        self.assertEqual(report["changes"], ["headline_answers.sports +1"])
        self.assertEqual(new_policy["version"], 2)
        self.assertIn("sports_fan solved 2/8", report["lesson"])

    def test_too_easy_hardens_clues_first(self):
        # Headline count is still 1, but clue style must move first: the
        # persona reads its own topic as excerpts, so headline cuts barely
        # bite (first 5-round run rolled back to the starting policy).
        new_policy, report = improve(POLICY, plays(5, 8, 5))
        self.assertEqual(new_policy["clue_style"]["entertainment"], "hard")
        self.assertEqual(new_policy["headline_answers"]["entertainment"], 1)
        self.assertEqual(report["changes"],
                         ["clue_style.entertainment -> hard"])

    def test_too_easy_lowers_headline_when_clues_already_hard(self):
        policy = copy.deepcopy(POLICY)
        policy["clue_style"]["entertainment"] = "hard"
        new_policy, report = improve(policy, plays(5, 8, 5))
        self.assertEqual(new_policy["headline_answers"]["entertainment"], 0)
        self.assertEqual(report["changes"],
                         ["headline_answers.entertainment -1"])

    def test_at_most_two_changes(self):
        _, report = improve(POLICY, plays(1, 1, 8))
        self.assertEqual(len(report["changes"]), 2)

    def test_all_in_range_changes_nothing(self):
        new_policy, report = improve(POLICY, plays(5, 6, 5))
        self.assertEqual(report["changes"], [])
        self.assertEqual(new_policy["topic_mix"], POLICY["topic_mix"])
        self.assertEqual(len(new_policy["lessons"]), 1)

    def test_clue_style_step_when_headline_maxed(self):
        policy = copy.deepcopy(POLICY)
        policy["headline_answers"]["sports"] = 3
        new_policy, report = improve(policy, plays(2, 5, 5))
        self.assertEqual(new_policy["clue_style"]["sports"], "easy")
        self.assertEqual(report["changes"], ["clue_style.sports -> easy"])

    def test_mix_shift_keeps_total_and_bounds(self):
        policy = copy.deepcopy(POLICY)
        policy["headline_answers"]["current_affairs"] = 2
        policy["clue_style"]["current_affairs"] = "easy"
        new_policy, report = improve(policy, plays(5, 5, 1))
        self.assertEqual(sum(new_policy["topic_mix"].values()), 8)
        self.assertTrue(all(2 <= v <= 4
                            for v in new_policy["topic_mix"].values()))
        self.assertEqual(new_policy["topic_mix"]["current_affairs"], 3)

    def test_rollback_when_two_worse_than_best(self):
        best = copy.deepcopy(POLICY)
        current = copy.deepcopy(POLICY)
        current["version"] = 3
        current["headline_answers"]["sports"] = 3
        new_policy, report = improve(
            current, plays(1, 1, 1), best_policy=best, best_score=1)
        self.assertTrue(report["rolled_back"])
        self.assertEqual(new_policy["headline_answers"]["sports"], 1)
        self.assertEqual(new_policy["version"], 4)

    def test_no_rollback_when_one_worse(self):
        _, report = improve(
            POLICY, plays(4, 5, 5), best_policy=POLICY, best_score=0)
        self.assertFalse(report["rolled_back"])

    def test_original_policy_not_mutated(self):
        original = copy.deepcopy(POLICY)
        improve(POLICY, plays(1, 8, 1))
        self.assertEqual(POLICY, original)


    def test_exhausted_levers_lesson_is_honest(self):
        policy = copy.deepcopy(POLICY)
        policy["topic_mix"] = {"sports": 4, "entertainment": 2,
                               "current_affairs": 2}
        policy["headline_answers"]["sports"] = 4
        policy["clue_style"]["sports"] = "easy"
        _, report = improve(policy, plays(1, 5, 5))
        self.assertEqual(report["changes"], [])
        self.assertIn("sports_fan solved 1/8", report["lesson"])
        self.assertIn("no lever could be moved", report["lesson"])

    def test_mix_shift_never_clamps_headline_silently(self):
        policy = copy.deepcopy(POLICY)
        policy["topic_mix"] = {"sports": 2, "entertainment": 3,
                               "current_affairs": 3}
        policy["headline_answers"] = {"sports": 2, "entertainment": 3,
                                      "current_affairs": 1}
        policy["clue_style"]["sports"] = "easy"
        new_policy, report = improve(policy, plays(1, 5, 5))
        # Entertainment would clamp 3->2, so current_affairs donates;
        # entertainment headline untouched, mix actually shifted.
        self.assertEqual(new_policy["topic_mix"],
                         {"sports": 3, "entertainment": 3,
                          "current_affairs": 2})
        self.assertEqual(new_policy["headline_answers"]["entertainment"], 3)
        self.assertIn("topic_mix.sports +1", report["changes"][0])

    def test_repeated_rollback_falls_through_to_rules(self):
        best = copy.deepcopy(POLICY)
        current = copy.deepcopy(POLICY)
        current["version"] = 5
        _, report = improve(current, plays(1, 1, 1),
                            best_policy=best, best_score=0)
        self.assertFalse(report["rolled_back"])
        self.assertTrue(report["changes"])

    def test_bad_plays_rejected(self):
        with self.assertRaises(ValueError):
            improve(POLICY, [])
        with self.assertRaises(ValueError):
            improve(POLICY, plays(9, 5, 5))

    def test_bounds_hold_over_many_rounds(self):
        import random
        rng = random.Random(7)
        policy = copy.deepcopy(POLICY)
        best, best_score = None, None
        for _ in range(2000):
            round_plays = plays(rng.randint(0, 8), rng.randint(0, 8),
                                rng.randint(0, 8))
            played_policy = copy.deepcopy(policy)
            policy, report = improve(policy, round_plays,
                                     best_policy=best, best_score=best_score)
            if best_score is None or report["score"] < best_score:
                best, best_score = played_policy, report["score"]
            self.assertEqual(sum(policy["topic_mix"].values()), 8)
            for topic, count in policy["topic_mix"].items():
                self.assertTrue(2 <= count <= 4)
                self.assertTrue(
                    0 <= policy["headline_answers"][topic] <= count)
            self.assertLessEqual(len(report["changes"]), 2)
            self.assertLessEqual(len(policy["lessons"]), 5)


class TestLogger(unittest.TestCase):
    def test_append_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "improvement_log.md"
            entry = {
                "round": 1, "news_date": "2026-12-28", "policy_version": 1,
                "plays": plays(2, 5, 6), "score": 3,
                "relaxations": ["more_candidates"],
                "changes": ["headline_answers.sports +1"],
                "lesson": "sports_fan solved 2/8.",
                "rolled_back": False,
            }
            append_round(path, entry)
            append_round(path, {**entry, "round": 2})
            text = path.read_text()
        self.assertIn("# Improvement log", text)
        self.assertIn("## Round 1 — 2026-12-28 (policy v1)", text)
        self.assertIn("sports_fan 2/8", text)
        self.assertIn("Grid relaxations: more_candidates", text)
        self.assertIn("## Round 2", text)
        self.assertEqual(text.count("# Improvement log"), 1)

    def test_rerun_does_not_duplicate_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "log.md"
            path.write_text("existing no newline")
            entry = {
                "round": 1, "news_date": "2026-12-28", "policy_version": 1,
                "plays": plays(2, 5, 6), "score": 3, "relaxations": [],
                "changes": [], "lesson": "x", "rolled_back": False,
            }
            append_round(path, entry)
            append_round(path, entry)
            text = path.read_text()
        self.assertIn("existing no newline\n\n## Round 1", text)
        self.assertEqual(text.count("## Round 1"), 1)


if __name__ == "__main__":
    unittest.main()
