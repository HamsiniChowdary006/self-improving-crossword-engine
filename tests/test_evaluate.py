"""evaluate.py tests with fake model/news: no network, no quota.

Run: python3 -m unittest discover -s tests
"""
import copy
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import check_puzzle
from src.evaluate import (load_final_policy, run_evaluation, summarise,
                          validate_evaluation_dates)
from test_creator import POLICY
from test_run import PERSONAS, FakeLLM, FakeNews

DATES = ["2026-12-18", "2026-12-19", "2026-12-20"]
FINAL_POLICY = {**copy.deepcopy(POLICY), "version": 6,
                "lessons": ["hard clues helped"]}


class RecordingFakeLLM(FakeLLM):
    def __init__(self, model="fake-model"):
        super().__init__()
        self.model = model
        self.calls_made = 0
        self.kwargs_seen = []

    def generate_json(self, prompt, **kwargs):
        self.kwargs_seen.append(kwargs)
        reply = super().generate_json(prompt, **kwargs)
        self.calls_made = self.calls
        return reply


class CountingFakeNews(FakeNews):
    def __init__(self):
        self.fetches = []

    def fetch_day(self, news_date):
        self.fetches.append(news_date)
        return super().fetch_day(news_date)


def play_set(sports, entertainment, current_affairs):
    return [
        {"persona": "sports_fan", "attempts": [], "gave_up": False,
         "words_solved": sports},
        {"persona": "entertainment_fan", "attempts": [], "gave_up": False,
         "words_solved": entertainment},
        {"persona": "current_affairs_fan", "attempts": [],
         "gave_up": False, "words_solved": current_affairs},
    ]


class TestRunEvaluation(unittest.TestCase):
    def run_eval(self, tmp, llm=None, news=None, seed=8,
                 final_policy=None):
        return run_evaluation(
            llm or RecordingFakeLLM(), news or CountingFakeNews(),
            PERSONAS, POLICY, final_policy or FINAL_POLICY, DATES, tmp,
            seed=seed)

    def test_writes_verified_files_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            news = CountingFakeNews()
            summary = self.run_eval(tmp, news=news)
            out = pathlib.Path(tmp)
            # News fetched once per date, shared by both policies.
            self.assertEqual(news.fetches, DATES)
            for news_date in DATES:
                for label, version in (("initial", 1), ("final", 6)):
                    record = json.loads(
                        (out / f"{news_date}-{label}.json").read_text())
                    self.assertEqual(record["date"], news_date)
                    self.assertEqual(record["label"], label)
                    self.assertEqual(record["policy_version"], version)
                    self.assertEqual(len(record["plays"]), 3)
                    for play_set_ in record["plays"]:
                        self.assertEqual(check_puzzle.check(
                            {**record["puzzle"], "plays": play_set_}), [])
            self.assertTrue((out / "summary.json").exists())
            for label in ("initial", "final"):
                stats = summary["policies"][label]
                self.assertEqual(stats["play_sets"], 9)
                self.assertEqual(stats["persona_plays"], 27)
                self.assertEqual(len(stats["scores"]), 9)
            self.assertEqual(set(summary["per_date"]), set(DATES))

    def test_player_replays_force_fresh_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            llm = RecordingFakeLLM()
            self.run_eval(tmp, llm=llm)
            player_calls = [k for k in llm.kwargs_seen
                            if k.get("temperature") == 0.5]
            self.assertTrue(player_calls)
            self.assertTrue(all(k.get("use_cache") is False
                                for k in player_calls))

    def test_resume_skips_everything_with_no_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_eval(tmp)
            llm, news = RecordingFakeLLM(), CountingFakeNews()
            summary = self.run_eval(tmp, llm=llm, news=news)
            self.assertEqual(llm.calls, 0)
            self.assertEqual(news.fetches, [])
            self.assertEqual(summary["policies"]["final"]["play_sets"], 9)

    def test_corrupt_existing_file_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_eval(tmp)
            (pathlib.Path(tmp) / f"{DATES[0]}-initial.json").write_text(
                "corrupt")
            with self.assertRaises(RuntimeError):
                self.run_eval(tmp)

    def test_policy_version_mismatch_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_eval(tmp)
            path = pathlib.Path(tmp) / f"{DATES[0]}-final.json"
            record = json.loads(path.read_text())
            record["policy_version"] = 99
            path.write_text(json.dumps(record))
            with self.assertRaises(RuntimeError):
                self.run_eval(tmp)

    def test_seed_mismatch_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_eval(tmp)
            with self.assertRaises(RuntimeError):
                self.run_eval(tmp, seed=9)

    def test_same_version_different_policy_errors(self):
        # Same version number, different lessons = different setup;
        # resume must not mix it into the existing summary.
        with tempfile.TemporaryDirectory() as tmp:
            self.run_eval(tmp)
            changed = {**copy.deepcopy(FINAL_POLICY),
                       "lessons": ["different lesson"]}
            with self.assertRaises(RuntimeError):
                self.run_eval(tmp, final_policy=changed)

    def test_partial_record_resumes_missing_plays_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_eval(tmp)
            path = pathlib.Path(tmp) / f"{DATES[0]}-initial.json"
            record = json.loads(path.read_text())
            kept = record["plays"][:1]
            record["plays"] = kept
            path.write_text(json.dumps(record))
            llm = RecordingFakeLLM()
            summary = self.run_eval(tmp, llm=llm)
            record = json.loads(path.read_text())
            self.assertEqual(len(record["plays"]), 3)
            self.assertEqual(record["plays"][0], kept[0])
            # Only the 2 missing play sets were replayed: player calls
            # (temperature 0.5), no creator calls for that puzzle.
            player_calls = [k for k in llm.kwargs_seen
                            if k.get("temperature") == 0.5]
            self.assertTrue(player_calls)
            self.assertEqual(
                [k for k in llm.kwargs_seen
                 if k.get("temperature") != 0.5], [])
            self.assertEqual(summary["policies"]["initial"]["play_sets"], 9)

    def test_model_mismatch_errors_and_clears_stale_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = self.run_eval(tmp)
            self.assertEqual(summary["seed"], 8)
            self.assertEqual(summary["model"], "fake-model")
            with self.assertRaises(RuntimeError):
                self.run_eval(tmp, llm=RecordingFakeLLM(model="other"))
            # Failed rerun must not leave the old summary looking current.
            self.assertFalse(
                (pathlib.Path(tmp) / "summary.json").exists())

    def test_overfull_record_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_eval(tmp)
            path = pathlib.Path(tmp) / f"{DATES[0]}-initial.json"
            record = json.loads(path.read_text())
            record["plays"] = record["plays"] + record["plays"][:1]
            path.write_text(json.dumps(record))
            with self.assertRaises(RuntimeError):
                self.run_eval(tmp)


class TestLoadFinalPolicy(unittest.TestCase):
    def write_state(self, tmp, **overrides):
        state = {
            "dates": ["2026-12-26", "2026-12-27", "2026-12-28",
                      "2026-12-29", "2026-12-30"],
            "completed_rounds": 5,
            "policy": FINAL_POLICY,
        }
        state.update(overrides)
        (pathlib.Path(tmp) / "state.json").write_text(json.dumps(state))

    def test_loads_final_policy_from_finished_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_state(tmp)
            policy = load_final_policy(tmp, DATES)
            self.assertEqual(policy["version"], 6)

    def test_missing_checkpoint_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                load_final_policy(tmp, DATES)

    def test_unfinished_rounds_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_state(tmp, completed_rounds=4)
            with self.assertRaises(RuntimeError):
                load_final_policy(tmp, DATES)

    def test_overlap_with_round_dates_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_state(tmp)
            with self.assertRaises(RuntimeError):
                load_final_policy(
                    tmp, ["2026-12-18", "2026-12-19", "2026-12-26"])


class TestValidateAndSummary(unittest.TestCase):
    def test_validate_evaluation_dates(self):
        self.assertIsNone(validate_evaluation_dates(DATES))
        self.assertIn("3 different", validate_evaluation_dates(
            [DATES[0], DATES[0], DATES[1]]))
        self.assertIn("bad date", validate_evaluation_dates(
            ["2026-13-01", DATES[1], DATES[2]]))
        self.assertIn("not a complete UTC day",
                      validate_evaluation_dates(
                          ["2999-01-01", DATES[1], DATES[2]]))

    def test_summary_math_includes_every_play(self):
        # initial: scores 0,3,6 per date; final: score 1 every play.
        records = {}
        for news_date in DATES:
            records[(news_date, "initial")] = {"plays": [
                play_set(5, 6, 5), play_set(8, 7, 5), play_set(8, 8, 8)]}
            records[(news_date, "final")] = {"plays": [
                play_set(4, 5, 6)] * 3}
        summary = summarise(
            records, DATES,
            {"initial": POLICY, "final": FINAL_POLICY}, plays=3)
        initial = summary["policies"]["initial"]
        self.assertEqual(initial["scores"], [0, 3, 6] * 3)
        self.assertEqual(initial["mean_score"], 3.0)
        self.assertEqual(
            initial["per_persona_mean_solved"]["sports_fan"], 7.0)
        # In target: 3 + 1 + 0 of 9 persona plays per date.
        self.assertEqual(initial["in_target_fraction"], round(12 / 27, 4))
        final = summary["policies"]["final"]
        self.assertEqual(final["mean_score"], 1.0)
        self.assertEqual(final["in_target_fraction"], round(18 / 27, 4))
        self.assertEqual(
            summary["per_date"][DATES[0]]["final"]["mean_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
