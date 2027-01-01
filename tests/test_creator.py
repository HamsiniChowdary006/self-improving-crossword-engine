"""creator.py tests with a fake model: no network, no quota.

Run: python3 -m unittest discover -s tests
"""
import itertools
import pathlib
import random
import string
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import check_puzzle
from src.creator import (
    CreatorError, _try_select, _validate_candidate, create_puzzle,
)

DATE = "2026-12-30"
POLICY = {
    "version": 1,
    "topic_mix": {"sports": 3, "entertainment": 3, "current_affairs": 2},
    "headline_answers": {"sports": 1, "entertainment": 1,
                         "current_affairs": 1},
    "clue_style": {"sports": "medium", "entertainment": "medium",
                   "current_affairs": "medium"},
    "lessons": [],
}

# answer -> (topic, headline_findable)
CANDIDATES = {
    "sports": [("WICKET", True), ("MEDAL", False), ("SINGER", False)],
    "entertainment": [("TRAILER", True), ("ALBUM", False),
                      ("ACTOR", False)],
    "current_affairs": [("BUDGET", True), ("MERGER", False)],
}


def articles_for(topic):
    articles = []
    for answer, headline in CANDIDATES[topic]:
        title = f"{answer.title()} makes the news" if headline \
            else "A quiet day in the news"
        articles.append({
            "id": f"{topic}/{answer.lower()}",
            "topic": topic,
            "title": title,
            "url": f"https://example.com/{topic}/{answer.lower()}",
            "published_date": DATE,
            "body": f"The {answer.lower()} story unfolded today. " * 20,
        })
    return articles


ARTICLES = {topic: articles_for(topic) for topic in CANDIDATES}


class FakeLLM:
    def __init__(self, extra=None):
        self.calls = []
        self.extra = extra or {}

    def generate_json(self, prompt, **kwargs):
        self.calls.append(prompt)
        topic = next(t for t in CANDIDATES if f"today's {t} news" in prompt)
        if "Do not repeat" in prompt:
            return {"candidates": self.extra.get(topic, [])}
        return {"candidates": [
            {
                "answer": answer,
                "clue": f"A clue about the {topic} story",
                "article_id": f"{topic}/{answer.lower()}",
                "headline_findable": headline,
                "kind": "familiar",
            }
            for answer, headline in CANDIDATES[topic]
        ]}


class TestCreatePuzzle(unittest.TestCase):
    def test_happy_path_passes_checker(self):
        puzzle, meta = create_puzzle(
            FakeLLM(), POLICY, ARTICLES, DATE, seed=8)
        self.assertEqual(len(puzzle["words"]), 8)
        self.assertEqual(meta["relaxations"], [])
        puzzle["plays"] = [
            {"persona": p, "attempts": [], "gave_up": False,
             "words_solved": 0}
            for p in ("sports_fan", "entertainment_fan",
                      "current_affairs_fan")
        ]
        self.assertEqual(check_puzzle.check(puzzle), [])

    def test_topic_mix_and_headline_counts_match_policy(self):
        puzzle, meta = create_puzzle(
            FakeLLM(), POLICY, ARTICLES, DATE, seed=8)
        from collections import Counter
        self.assertEqual(Counter(w["topic"] for w in puzzle["words"]),
                         Counter(POLICY["topic_mix"]))
        self.assertEqual(meta["headline_answers"],
                         POLICY["headline_answers"])

    def test_missing_topic_articles_raise(self):
        with self.assertRaises(CreatorError):
            create_puzzle(FakeLLM(), POLICY, {"sports": []}, DATE)


    def test_fallback_more_candidates(self):
        # First pool per topic is one word short; fallback 1 completes it.
        class ShortFirstLLM(FakeLLM):
            def generate_json(self, prompt, **kwargs):
                reply = super().generate_json(prompt, **kwargs)
                if "Do not repeat" not in prompt:
                    reply["candidates"] = reply["candidates"][:-1]
                return reply

        extra = {
            topic: [{
                "answer": CANDIDATES[topic][-1][0],
                "clue": f"A clue about the {topic} story",
                "article_id": f"{topic}/{CANDIDATES[topic][-1][0].lower()}",
                "headline_findable": CANDIDATES[topic][-1][1],
                "kind": "familiar",
            }]
            for topic in CANDIDATES
        }
        puzzle, meta = create_puzzle(
            ShortFirstLLM(extra=extra), POLICY, ARTICLES, DATE, seed=8)
        self.assertEqual(meta["relaxations"], ["more_candidates"])
        self.assertEqual(len(puzzle["words"]), 8)

    def test_fallback_headline_count(self):
        # No headline-findable sports candidate: headline count relaxes.
        class NoHeadlineLLM(FakeLLM):
            def generate_json(self, prompt, **kwargs):
                reply = super().generate_json(prompt, **kwargs)
                if "today's sports news" in prompt:
                    for c in reply["candidates"]:
                        c["headline_findable"] = False
                return reply

        articles = {t: [dict(a) for a in arts]
                    for t, arts in ARTICLES.items()}
        for article in articles["sports"]:
            article["title"] = "A quiet day in the news"
        puzzle, meta = create_puzzle(
            NoHeadlineLLM(), POLICY, articles, DATE, seed=8)
        self.assertIn("more_candidates", meta["relaxations"])
        self.assertIn("headline_count:sports:-1", meta["relaxations"])
        self.assertEqual(meta["headline_answers"]["sports"], 0)

    def test_empty_pool_retries_fresh(self):
        # Live failure 2027-01-01: model used key "clup" not "clue",
        # so every candidate was rejected; cached, it repeated
        # forever. Empty pool must retry with a fresh call.
        class ClupFirstLLM(FakeLLM):
            def __init__(self):
                super().__init__()
                self.kwargs_seen = []
                self.sports_calls = 0

            def generate_json(self, prompt, **kwargs):
                self.kwargs_seen.append(kwargs)
                reply = super().generate_json(prompt, **kwargs)
                if "today's sports news" in prompt:
                    self.sports_calls += 1
                    if self.sports_calls == 1:
                        for c in reply["candidates"]:
                            c["clup"] = c.pop("clue")
                return reply

        llm = ClupFirstLLM()
        puzzle, meta = create_puzzle(llm, POLICY, ARTICLES, DATE, seed=8)
        self.assertEqual(len(puzzle["words"]), 8)
        self.assertEqual(llm.sports_calls, 2)
        fresh = [k for k in llm.kwargs_seen
                 if k.get("use_cache") is False]
        self.assertEqual(len(fresh), 1)

    def test_missing_candidates_list_retries_fresh(self):
        class NoListFirstLLM(FakeLLM):
            def __init__(self):
                super().__init__()
                self.sports_calls = 0

            def generate_json(self, prompt, **kwargs):
                if "today's sports news" in prompt:
                    self.sports_calls += 1
                    if self.sports_calls == 1:
                        self.calls.append(prompt)
                        return {"words": []}
                return super().generate_json(prompt, **kwargs)

        llm = NoListFirstLLM()
        puzzle, meta = create_puzzle(llm, POLICY, ARTICLES, DATE, seed=8)
        self.assertEqual(len(puzzle["words"]), 8)
        self.assertEqual(llm.sports_calls, 2)

    def test_empty_pool_attempt_cap_is_three(self):
        class AlwaysClupLLM(FakeLLM):
            def __init__(self):
                super().__init__()
                self.sports_calls = 0

            def generate_json(self, prompt, **kwargs):
                reply = super().generate_json(prompt, **kwargs)
                if "today's sports news" in prompt:
                    self.sports_calls += 1
                    for c in reply["candidates"]:
                        c["clup"] = c.pop("clue")
                return reply

        llm = AlwaysClupLLM()
        with self.assertRaises(CreatorError):
            create_puzzle(llm, POLICY, ARTICLES, DATE, seed=8)
        # 3 initial attempts + 3 fallback attempts, never more:
        # the quota bound on empty pools.
        self.assertEqual(llm.sports_calls, 6)

    def test_more_candidates_fallback_is_fresh(self):
        # Fallback exists to get new answers; a cached replay of the
        # same prompt (empty exclude) can never provide them.
        class RecordingLLM(FakeLLM):
            def __init__(self, extra=None):
                super().__init__(extra)
                self.kwargs_seen = []

            def generate_json(self, prompt, **kwargs):
                self.kwargs_seen.append((prompt, kwargs))
                reply = super().generate_json(prompt, **kwargs)
                if "Do not repeat" not in prompt:
                    reply["candidates"] = reply["candidates"][:-1]
                return reply

        extra = {
            topic: [{
                "answer": CANDIDATES[topic][-1][0],
                "clue": f"A clue about the {topic} story",
                "article_id": f"{topic}/{CANDIDATES[topic][-1][0].lower()}",
                "headline_findable": CANDIDATES[topic][-1][1],
                "kind": "familiar",
            }]
            for topic in CANDIDATES
        }
        llm = RecordingLLM(extra=extra)
        create_puzzle(llm, POLICY, ARTICLES, DATE, seed=8)
        fallback = [k for p, k in llm.kwargs_seen
                    if "Do not repeat" in p]
        self.assertEqual(len(fallback), 3)
        self.assertTrue(all(k.get("use_cache") is False
                            for k in fallback))

    def test_nothing_fits_raises(self):
        class JunkLLM:
            def generate_json(self, prompt, **kwargs):
                return {"candidates": []}

        with self.assertRaises(CreatorError):
            create_puzzle(JunkLLM(), POLICY, ARTICLES, DATE)

    def test_wrong_date_articles_rejected_before_model_calls(self):
        articles = {t: [dict(a, published_date="2020-01-01") for a in arts]
                    for t, arts in ARTICLES.items()}
        llm = FakeLLM()
        with self.assertRaises(CreatorError):
            create_puzzle(llm, POLICY, articles, DATE)
        self.assertEqual(llm.calls, [])

    def test_bad_policy_rejected_before_model_calls(self):
        llm = FakeLLM()
        bad = dict(POLICY, topic_mix={"sports": 4, "entertainment": 3,
                                      "current_affairs": 2})
        with self.assertRaises(CreatorError):
            create_puzzle(llm, bad, ARTICLES, DATE)
        self.assertEqual(llm.calls, [])


    def test_all_name_pool_fails_instead_of_hanging(self):
        class NameLLM(FakeLLM):
            def generate_json(self, prompt, **kwargs):
                reply = super().generate_json(prompt, **kwargs)
                for c in reply["candidates"]:
                    c["kind"] = "name"
                return reply

        with self.assertRaises(CreatorError):
            create_puzzle(NameLLM(), POLICY, ARTICLES, DATE)


class TestTrySelect(unittest.TestCase):
    def test_longest_combos_are_capped_out_before_sampling(self):
        # Live smoke test 2027-01-01: random combos fit the grid
        # 8/40 tries, shortest-combo sampling 27/40. The 60-combo cap
        # must keep the shortest combos, so a candidate that only
        # appears in longer combos is never tried.
        def candidate(answer, headline=False):
            return {
                "answer": answer,
                "headline_findable": headline,
                "kind": "familiar",
                "source": {"url": f"https://example.com/{answer.lower()}"},
            }

        eight_letter = [
            "AAAAAA" + a + b
            for a, b in itertools.product(string.ascii_uppercase, repeat=2)
        ][:70]
        candidates = {
            "sports": [candidate("WICKET", True), candidate("MEDAL"),
                       candidate("SINGER")],
            "entertainment": [candidate("TRAILER", True),
                              candidate("ALBUM"), candidate("ACTOR")],
            # ZZZZZZZZZ second in the pool: without the length sort its
            # combo is inside the first 60 and gets sampled.
            "current_affairs": [candidate("CAT", True),
                                candidate("ZZZZZZZZZ"), candidate("DOG")]
            + [candidate(word) for word in eight_letter],
        }
        tried = []

        def never_fits(words, seed):
            tried.append(words)
            return None

        budget = [500]
        with patch("src.creator.place", never_fits):
            result = _try_select(
                candidates, POLICY["topic_mix"],
                POLICY["headline_answers"], random.Random(0), budget)
        self.assertIsNone(result)
        self.assertEqual(budget, [0])
        self.assertEqual(len(tried), 500)
        self.assertTrue(all("ZZZZZZZZZ" not in words for words in tried))

    def test_short_name_concentration_does_not_lock_out_feasible(self):
        # Ponytail review 2027-01-01: short names concentrate in the
        # shortest combos; without dropping combos that break the
        # name cap on their own, every capped combo has 3 names and
        # no subset ever reaches the grid.
        def candidate(answer, headline=False, kind="familiar"):
            return {
                "answer": answer,
                "headline_findable": headline,
                "kind": kind,
                "source": {"url": f"https://example.com/{answer.lower()}"},
            }

        short_names = [
            a + b + "Z"
            for a, b in itertools.product(string.ascii_uppercase, repeat=2)
        ][:12]
        long_familiar = [
            "AAAAAA" + letter for letter in string.ascii_uppercase[:6]
        ]
        candidates = {
            "sports": [candidate("KERR", True, "name")]
            + [candidate(word, kind="name") for word in short_names]
            + [candidate(word) for word in long_familiar],
            "entertainment": [candidate("TRAILER", True),
                              candidate("ALBUM"), candidate("ACTOR")],
            "current_affairs": [candidate("BUDGET", True),
                                candidate("MERGER")],
        }
        budget = [10]
        with patch("src.creator.place", return_value=([], [])):
            result = _try_select(
                candidates, POLICY["topic_mix"],
                POLICY["headline_answers"], random.Random(0), budget)
        self.assertIsNotNone(result)
        chosen = result[2]
        self.assertLessEqual(
            sum(1 for c in chosen if c["kind"] == "name"), 2)

    def test_window_advance_rescues_joint_name_concentration(self):
        # Second ponytail review 2027-01-01: shortest sports and
        # entertainment combos each carry 2 names (4 total, over the
        # cap), so the first window can never reach the grid; longer
        # familiar combos in the next window must get their turn.
        def candidate(answer, headline=False, kind="familiar"):
            return {
                "answer": answer,
                "headline_findable": headline,
                "kind": kind,
                "source": {"url": f"https://example.com/{answer.lower()}"},
            }

        def topic_pool(headline, name_suffix, familiar_prefix):
            short_names = [
                a + b + name_suffix
                for a, b in itertools.product(
                    string.ascii_uppercase, repeat=2)
            ][:12]
            long_familiar = [
                familiar_prefix + letter
                for letter in string.ascii_uppercase[:6]
            ]
            return [candidate(headline, True)] \
                + [candidate(word, kind="name") for word in short_names] \
                + [candidate(word) for word in long_familiar]

        candidates = {
            "sports": topic_pool("CAT", "Z", "AAAAAA"),
            "entertainment": topic_pool("DOG", "Y", "BBBBBB"),
            "current_affairs": [candidate("BUDGET", True),
                                candidate("MERGER")],
        }
        budget = [10]
        with patch("src.creator.place", return_value=([], [])):
            result = _try_select(
                candidates, POLICY["topic_mix"],
                POLICY["headline_answers"], random.Random(0), budget)
        self.assertIsNotNone(result)
        chosen = result[2]
        self.assertLessEqual(
            sum(1 for c in chosen if c["kind"] == "name"), 2)


class TestValidateCandidate(unittest.TestCase):
    def setUp(self):
        self.article = {
            "id": "sports/1", "title": "Wicket falls at dawn",
            "url": "https://example.com/1", "published_date": DATE,
            "body": "The wicket fell and the medal was awarded.",
        }
        self.by_id = {"sports/1": self.article}

    def candidate(self, **overrides):
        item = {"answer": "WICKET", "clue": "It fell at dawn",
                "article_id": "sports/1", "headline_findable": True,
                "kind": "familiar"}
        item.update(overrides)
        return _validate_candidate(item, "sports", self.by_id)

    def test_valid_candidate(self):
        result = self.candidate()
        self.assertEqual(result["answer"], "WICKET")
        self.assertTrue(result["headline_findable"])

    def test_clue_containing_answer_rejected(self):
        self.assertIsNone(self.candidate(clue="The wicket fell"))
        self.assertIsNone(self.candidate(clue="A wick et fell"))

    def test_ungrounded_answer_rejected(self):
        self.assertIsNone(self.candidate(answer="GOALIE"))

    def test_headline_claim_downgraded_when_not_in_title(self):
        result = self.candidate(answer="MEDAL", clue="It was awarded")
        self.assertFalse(result["headline_findable"])

    def test_bad_shapes_rejected(self):
        for overrides in ({"answer": "AB"}, {"answer": "TWO WORDS"},
                          {"answer": None}, {"clue": ""},
                          {"article_id": "nope"}):
            self.assertIsNone(self.candidate(**overrides), overrides)


    def test_substring_grounding_rejected(self):
        article = {"id": "x/1", "title": "Category theory wins",
                   "url": "https://example.com/1",
                   "published_date": DATE,
                   "body": "The category party was artistry."}
        item = {"answer": "CAT", "clue": "A pet", "article_id": "x/1",
                "headline_findable": True, "kind": "familiar"}
        self.assertIsNone(
            _validate_candidate(item, "sports", {"x/1": article}))

    def test_name_inferred_despite_familiar_label(self):
        article = {"id": "x/1", "title": "Final decided at dawn",
                   "url": "https://example.com/1",
                   "published_date": DATE,
                   "body": "Fans watched Messi score twice for the team."}
        item = {"answer": "MESSI", "clue": "He scored twice",
                "article_id": "x/1", "headline_findable": False,
                "kind": "familiar"}
        result = _validate_candidate(item, "sports", {"x/1": article})
        self.assertEqual(result["kind"], "name")

    def test_string_false_headline_flag_not_true(self):
        result = self.candidate(headline_findable="false")
        self.assertFalse(result["headline_findable"])


if __name__ == "__main__":
    unittest.main()
