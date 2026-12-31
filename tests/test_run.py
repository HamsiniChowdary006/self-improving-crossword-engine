"""run.py tests with fake model/news: no network, no quota.

Run: python3 -m unittest discover -s tests
"""
import copy
import json
import pathlib
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import check_puzzle
from src.run import run_final, run_rounds, validate_dates
from test_creator import ARTICLES, CANDIDATES, POLICY

PERSONAS = {
    "sports_fan": {"miss_limit": 3, "reads_full": ["sports"]},
    "entertainment_fan": {"miss_limit": 4, "reads_full": ["entertainment"]},
    "current_affairs_fan": {"miss_limit": 6,
                            "reads_full": ["current_affairs"]},
}
DATES = ["2026-12-28", "2026-12-29"]


EXTRA = {"sports": "RACKET", "entertainment": "CINEMA",
         "current_affairs": "SENATE"}


class FakeNews:
    def fetch_day(self, news_date):
        articles = copy.deepcopy(ARTICLES)
        for topic, answer in EXTRA.items():
            articles[topic].append({
                "id": f"{topic}/{answer.lower()}",
                "topic": topic,
                "title": "A quiet day in the news",
                "url": f"https://example.com/{topic}/{answer.lower()}",
                "published_date": news_date,
                "body": f"The {answer.lower()} story unfolded today. " * 20,
            })
        for topic_articles in articles.values():
            for article in topic_articles:
                article["published_date"] = news_date
        return articles


class FakeLLM:
    """Creator prompts get candidates; player solves fixture words."""

    def __init__(self):
        self.calls = 0

    def generate_json(self, prompt, **kwargs):
        self.calls += 1
        if "creating crossword candidates" in prompt:
            topic = next(t for t in CANDIDATES
                         if f"today's {t} news" in prompt)
            if "Do not repeat" in prompt:
                answer = EXTRA[topic]
                return {"candidates": [
                    {"answer": answer,
                     "clue": f"Starts with {answer[0]} in the {topic} story",
                     "article_id": f"{topic}/{answer.lower()}",
                     "headline_findable": False, "kind": "familiar"}]}
            return {"candidates": [
                {"answer": answer, "clue": f"Starts with {answer[0]} in the {topic} story",
                 "article_id": f"{topic}/{answer.lower()}",
                 "headline_findable": headline, "kind": "familiar"}
                for answer, headline in CANDIDATES[topic]
            ]}
        # Player: solve by matching pattern length/revealed letters
        # against the known fixture answers.
        answers = [a for topic in CANDIDATES.values() for a, _ in topic] + list(EXTRA.values())
        for word_id, first, pattern in re.findall(
                r"\n(\d+[AD]): Starts with ([A-Z])[^\[]*\[([A-Z_ ]+)\]",
                prompt):
            letters = pattern.split()
            match = [a for a in answers if len(a) == len(letters)
                     and a[0] == first
                     and all(l == "_" or l == a[i]
                             for i, l in enumerate(letters))]
            if len(match) == 1:
                return {"word_id": word_id, "guess": match[0]}
        word_id = re.search(r"\n(\d+[AD]):", prompt).group(1)
        return {"word_id": word_id, "guess": "XXXXXX"}


class TestRunRounds(unittest.TestCase):
    def test_rounds_write_puzzles_log_and_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            llm = FakeLLM()
            policy = run_rounds(llm, FakeNews(), PERSONAS, POLICY,
                                DATES, tmp, seed=8)
            out = pathlib.Path(tmp)
            for name in ("round-1.json", "round-2.json",
                         "improvement_log.md", "state.json"):
                self.assertTrue((out / name).exists(), name)
            puzzle = json.loads((out / "round-1.json").read_text())
            self.assertEqual(check_puzzle.check(puzzle), [])
            log = (out / "improvement_log.md").read_text()
            self.assertIn("## Round 1", log)
            self.assertIn("## Round 2", log)
            state = json.loads((out / "state.json").read_text())
            self.assertEqual(state["completed_rounds"], 2)
            self.assertEqual(policy["version"], 3)

    def test_resume_skips_completed_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_rounds(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                       DATES, tmp, seed=8)
            llm = FakeLLM()
            run_rounds(llm, FakeNews(), PERSONAS, POLICY,
                       DATES, tmp, seed=8)
            self.assertEqual(llm.calls, 0)
            log = (pathlib.Path(tmp) / "improvement_log.md").read_text()
            self.assertEqual(log.count("## Round 1"), 1)

    def test_checkpoint_date_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_rounds(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                       DATES, tmp, seed=8)
            with self.assertRaises(RuntimeError):
                run_rounds(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                           ["2026-12-20", "2026-12-21"], tmp, seed=8)

    def test_final_writes_submitted_puzzles(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_final(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                      ["2026-12-30"], tmp, seed=8)
            puzzle = json.loads(
                (pathlib.Path(tmp) / "final-1.json").read_text())
            self.assertEqual(check_puzzle.check(puzzle), [])
            self.assertEqual(len(puzzle["plays"]), 3)


    def test_final_rerun_makes_no_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_final(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                      ["2026-12-30"], tmp, seed=8)
            llm = FakeLLM()
            run_final(llm, FakeNews(), PERSONAS, POLICY,
                      ["2026-12-30"], tmp, seed=8)
            self.assertEqual(llm.calls, 0)

    def test_resume_with_missing_round_file_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_rounds(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                       DATES, tmp, seed=8)
            (pathlib.Path(tmp) / "round-1.json").unlink()
            with self.assertRaises(RuntimeError):
                run_rounds(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                           DATES, tmp, seed=8)

    def test_validate_dates(self):
        good = ["2026-12-20", "2026-12-21", "2026-12-22",
                "2026-12-23", "2026-12-24"]
        self.assertIsNone(validate_dates(
            good, ["2026-12-25", "2026-12-26", "2026-12-27"]))
        self.assertIn("3 different", validate_dates(
            good, ["2026-12-25", "2026-12-25", "2026-12-25"]))
        self.assertIn("unseen", validate_dates(
            good, ["2026-12-24", "2026-12-26", "2026-12-27"]))
        self.assertIn("bad date", validate_dates(
            good, ["2026-13-01", "2026-12-26", "2026-12-27"]))


    def test_state_deleted_with_outputs_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_rounds(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                       DATES, tmp, seed=8)
            (pathlib.Path(tmp) / "state.json").unlink()
            with self.assertRaises(RuntimeError):
                run_rounds(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                           DATES, tmp, seed=8)

    def test_final_policy_mismatch_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_final(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                      ["2026-12-30"], tmp, seed=8)
            newer = {**POLICY, "version": 6}
            with self.assertRaises(RuntimeError):
                run_final(FakeLLM(), FakeNews(), PERSONAS, newer,
                          ["2026-12-30"], tmp, seed=8)

    def test_corrupt_round_file_on_resume_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_rounds(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                       DATES, tmp, seed=8)
            (pathlib.Path(tmp) / "round-1.json").write_text("corrupt")
            with self.assertRaises(RuntimeError):
                run_rounds(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                           DATES, tmp, seed=8)

    def test_pending_log_flush_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_rounds(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                       DATES[:1], tmp, seed=8)
            out = pathlib.Path(tmp)
            state = json.loads((out / "state.json").read_text())
            # Simulate crash after checkpoint, before log append:
            # remove round 1 from log, mark it pending.
            (out / "improvement_log.md").write_text("# Improvement log\n\n")
            state["pending_log"] = {
                "round": 1, "news_date": DATES[0], "policy_version": 1,
                "plays": [{"persona": p, "words_solved": 8}
                          for p in PERSONAS],
                "score": 6, "relaxations": [], "changes": [],
                "lesson": "pending lesson", "rolled_back": False,
            }
            (out / "state.json").write_text(json.dumps(state))
            run_rounds(FakeLLM(), FakeNews(), PERSONAS, POLICY,
                       DATES[:1], tmp, seed=8)
            log = (out / "improvement_log.md").read_text()
            self.assertEqual(log.count("## Round 1"), 1)
            self.assertIn("pending lesson", log)


if __name__ == "__main__":
    unittest.main()
