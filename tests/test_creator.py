"""creator.py tests with a fake model: no network, no quota.

Run: python3 -m unittest discover -s tests
"""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import check_puzzle
from src.creator import CreatorError, _validate_candidate, create_puzzle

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
