"""news.py tests with a fake transport: no network, no real key.

Run: python3 -m unittest discover -s tests
"""
import json
import os
import time
import pathlib
import sys
import tempfile
import unittest
import urllib.parse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.news import GuardianNews, NewsError

DATE = "2026-12-30"
LONG_BODY = "word " * 200  # 1000 chars, above the minimum


def item(article_id, title="A headline", date=DATE, body=LONG_BODY):
    return {
        "id": article_id,
        "webTitle": title,
        "webUrl": f"https://www.theguardian.com/{article_id}",
        "webPublicationDate": f"{date}T10:00:00Z",
        "fields": {"headline": title, "bodyText": body},
    }


class FakeTransport:
    """Answers per Guardian section; records every URL it was given."""

    def __init__(self, by_section):
        self.by_section = by_section
        self.urls = []

    def __call__(self, url, headers, timeout):
        self.urls.append(url)
        params = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        section = params["section"][0]
        results = self.by_section.get(section, [])
        return 200, {}, json.dumps(
            {"response": {"status": "ok", "results": results}})


def all_sections(items_by_section):
    base = {section: [] for section in
            ["sport", "football", "culture", "film", "music",
             "tv-and-radio", "politics", "business", "technology", "world"]}
    base.update(items_by_section)
    return base


class TestFetchDay(unittest.TestCase):
    def make_client(self, transport, tmp, **kwargs):
        return GuardianNews(
            api_key="test-key",
            cache_dir=pathlib.Path(tmp) / "news",
            transport=transport,
            sleep=lambda seconds: None,
            min_interval=0,
            **kwargs,
        )

    def test_groups_by_topic_and_dedupes(self):
        transport = FakeTransport(all_sections({
            "sport": [item("sport/1")],
            "football": [item("sport/1"), item("football/2")],  # duplicate id
            "film": [item("film/1")],
            "politics": [item("politics/1")],
        }))
        with tempfile.TemporaryDirectory() as tmp:
            result = self.make_client(transport, tmp).fetch_day(DATE)
        self.assertEqual([a["id"] for a in result["sports"]],
                         ["sport/1", "football/2"])
        self.assertEqual(result["sports"][0]["topic"], "sports")
        self.assertEqual(len(result["entertainment"]), 1)
        self.assertEqual(len(result["current_affairs"]), 1)
        for articles in result.values():
            for article in articles:
                self.assertEqual(article["published_date"], DATE)

    def test_filters_wrong_date_and_short_body(self):
        transport = FakeTransport(all_sections({
            "sport": [
                item("sport/old", date="2026-12-29"),
                item("sport/short", body="too short"),
                item("sport/good"),
            ],
            "film": [item("film/1")],
            "politics": [item("politics/1")],
        }))
        with tempfile.TemporaryDirectory() as tmp:
            result = self.make_client(transport, tmp).fetch_day(DATE)
        self.assertEqual([a["id"] for a in result["sports"]], ["sport/good"])

    def test_bad_date_raises_before_any_call(self):
        transport = FakeTransport(all_sections({}))
        with tempfile.TemporaryDirectory() as tmp:
            client = self.make_client(transport, tmp)
            with self.assertRaises(ValueError):
                client.fetch_day("30-12-2026")
        self.assertEqual(transport.urls, [])

    def test_missing_key_fails_before_any_call(self):
        transport = FakeTransport(all_sections({}))
        with tempfile.TemporaryDirectory() as tmp:
            client = GuardianNews(
                api_key="",
                cache_dir=pathlib.Path(tmp) / "news",
                transport=transport,
            )
            with self.assertRaises(NewsError):
                client.fetch_day(DATE)
        self.assertEqual(transport.urls, [])

    def test_cache_hit_then_expiry_refetches(self):
        now = [1798675200.0]  # 2026-12-31 UTC
        transport = FakeTransport(all_sections({
            "sport": [item("sport/1")], "film": [item("film/1")],
            "politics": [item("politics/1")]}))
        with tempfile.TemporaryDirectory() as tmp:
            client = self.make_client(transport, tmp, clock=lambda: now[0])
            client.fetch_day(DATE)
            calls_after_first = len(transport.urls)
            client.fetch_day(DATE)  # cached: no new calls
            self.assertEqual(len(transport.urls), calls_after_first)
            now[0] += 25 * 60 * 60  # past the 24h expiry
            client.fetch_day(DATE)
            self.assertGreater(len(transport.urls), calls_after_first)

    def test_error_never_contains_key(self):
        def failing(url, headers, timeout):
            return 401, {}, "invalid api key test-key"

        with tempfile.TemporaryDirectory() as tmp:
            client = self.make_client(failing, tmp)
            with self.assertRaises(NewsError) as caught:
                client.fetch_day(DATE)
        self.assertNotIn("test-key", str(caught.exception))

    def test_retries_on_429(self):
        responses = [(429, {}, "slow down")]
        good = FakeTransport(all_sections({
            "sport": [item("sport/1")], "film": [item("film/1")],
            "politics": [item("politics/1")]}))

        def flaky(url, headers, timeout):
            if responses:
                return responses.pop(0)
            return good(url, headers, timeout)

        with tempfile.TemporaryDirectory() as tmp:
            result = self.make_client(flaky, tmp).fetch_day(DATE)
        self.assertEqual(len(result["sports"]), 1)


    def full_transport(self):
        return FakeTransport(all_sections({
            "sport": [item("sport/1")], "film": [item("film/1")],
            "politics": [item("politics/1")]}))

    def test_expired_cache_files_are_swept(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = pathlib.Path(tmp) / "news"
            cache_dir.mkdir(parents=True)
            old = cache_dir / "2026-12-01.json"
            old.write_text("{}")
            leftover = cache_dir / "2026-12-02.tmp"
            leftover.write_text("{}")
            past = time.time() - 25 * 60 * 60
            os.utime(old, (past, past))
            os.utime(leftover, (past, past))
            self.make_client(self.full_transport(), tmp).fetch_day(DATE)
            self.assertFalse(old.exists())
            self.assertFalse(leftover.exists())

    def test_unusable_cache_is_a_miss(self):
        bad_caches = [
            {"fetched_at": "soon", "topics": {}},
            {"fetched_at": 9_999_999_999, "topics": {}},  # future
            {"fetched_at": 1798675200.0, "topics": []},
            {"fetched_at": 1798675200.0, "topics": {
                "sports": [{"published_date": "2020-01-01"}],
                "entertainment": [{"published_date": DATE}],
                "current_affairs": [{"published_date": DATE}]}},
        ]
        for bad in bad_caches:
            with tempfile.TemporaryDirectory() as tmp:
                client = self.make_client(
                    self.full_transport(), tmp, clock=lambda: 1798675300.0)
                cache_file = client._cache_file(DATE)
                cache_file.parent.mkdir(parents=True)
                cache_file.write_text(json.dumps(bad))
                result = client.fetch_day(DATE)
                self.assertEqual(len(result["sports"]), 1)

    def test_empty_topic_raises_and_is_not_cached(self):
        transport = FakeTransport(all_sections({"sport": [item("sport/1")]}))
        with tempfile.TemporaryDirectory() as tmp:
            client = self.make_client(transport, tmp)
            with self.assertRaises(NewsError):
                client.fetch_day(DATE)
            self.assertFalse(client._cache_file(DATE).exists())

    def test_compact_date_is_normalised(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.make_client(self.full_transport(), tmp) \
                .fetch_day("20261230")
        self.assertEqual(result["sports"][0]["published_date"], DATE)

    def test_no_section_floods_a_topic(self):
        transport = FakeTransport(all_sections({
            "sport": [item("sport/1")], "film": [item("film/1")],
            "world": [item(f"world/{i}", body="word " * (300 + i))
                      for i in range(15)],
            "politics": [item(f"politics/{i}") for i in range(3)],
        }))
        with tempfile.TemporaryDirectory() as tmp:
            result = self.make_client(transport, tmp).fetch_day(DATE)
        ids = [a["id"] for a in result["current_affairs"]]
        self.assertEqual(sum(i.startswith("world/") for i in ids), 8)
        self.assertEqual(sum(i.startswith("politics/") for i in ids), 3)

    def test_duplicate_across_topics_claimed_once(self):
        transport = FakeTransport(all_sections({
            "sport": [item("sport/1")],
            "film": [item("shared/1")],
            "politics": [item("shared/1"), item("politics/2")],
        }))
        with tempfile.TemporaryDirectory() as tmp:
            result = self.make_client(transport, tmp).fetch_day(DATE)
        all_ids = [a["id"] for arts in result.values() for a in arts]
        self.assertEqual(all_ids.count("shared/1"), 1)

    def test_error_status_body_raises(self):
        def failing(url, headers, timeout):
            return 200, {}, json.dumps(
                {"response": {"status": "error", "message": "bad key"}})

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NewsError):
                self.make_client(failing, tmp).fetch_day(DATE)

    def test_malformed_items_are_dropped(self):
        transport = FakeTransport(all_sections({
            "sport": ["not a dict", {"id": "x", "fields": {"headline": 42}},
                      item("sport/1")],
            "film": [item("film/1")], "politics": [item("politics/1")],
        }))
        with tempfile.TemporaryDirectory() as tmp:
            result = self.make_client(transport, tmp).fetch_day(DATE)
        self.assertEqual([a["id"] for a in result["sports"]], ["sport/1"])

    def test_retry_after_header_is_honoured(self):
        sleeps = []
        responses = [(429, {"Retry-After": "60"}, "slow down")]
        good = self.full_transport()

        def flaky(url, headers, timeout):
            if responses:
                return responses.pop(0)
            return good(url, headers, timeout)

        with tempfile.TemporaryDirectory() as tmp:
            client = GuardianNews(
                api_key="test-key",
                cache_dir=pathlib.Path(tmp) / "news",
                transport=flaky,
                sleep=sleeps.append,
                min_interval=0,
            )
            client.fetch_day(DATE)
        self.assertIn(60, sleeps)

    def test_pacing_waits_between_calls(self):
        sleeps = []
        now = [100.0]
        with tempfile.TemporaryDirectory() as tmp:
            client = GuardianNews(
                api_key="test-key",
                cache_dir=pathlib.Path(tmp) / "news",
                transport=self.full_transport(),
                sleep=sleeps.append,
                monotonic=lambda: now[0],
                min_interval=1.1,
            )
            client.fetch_day(DATE)
        # 10 section calls, clock never advances: 9 waits of 1.1s
        self.assertEqual(len(sleeps), 9)
        self.assertTrue(all(abs(s - 1.1) < 1e-9 for s in sleeps))


    def test_incomplete_utc_day_is_refused(self):
        import datetime
        today_utc = datetime.datetime.now(
            datetime.timezone.utc).date().isoformat()
        transport = self.full_transport()
        with tempfile.TemporaryDirectory() as tmp:
            client = self.make_client(transport, tmp)
            with self.assertRaises(NewsError):
                client.fetch_day(today_utc)
            with self.assertRaises(NewsError):
                client.fetch_day("2999-01-01")
        self.assertEqual(transport.urls, [])

    def test_cache_with_nan_fetched_at_or_bare_article_is_a_miss(self):
        good_article = {
            "id": "sport/1", "topic": "sports", "title": "T",
            "url": "https://x", "published_date": DATE, "body": "b" * 600,
        }
        bad_caches = [
            '{"fetched_at": NaN, "topics": {}}',
            json.dumps({"fetched_at": 1798675200.0, "topics": {
                "sports": [{"published_date": DATE, "topic": "WRONG"}],
                "entertainment": [dict(good_article,
                                       topic="entertainment")],
                "current_affairs": [dict(good_article,
                                         topic="current_affairs")]}}),
        ]
        for bad in bad_caches:
            with tempfile.TemporaryDirectory() as tmp:
                client = self.make_client(
                    self.full_transport(), tmp,
                    clock=lambda: 1798675300.0)
                cache_file = client._cache_file(DATE)
                cache_file.parent.mkdir(parents=True)
                cache_file.write_text(bad)
                result = client.fetch_day(DATE)
                self.assertEqual(result["sports"][0]["title"],
                                 "A headline")

    def test_non_string_id_is_dropped_not_crash(self):
        bad = item("sport/bad")
        bad["id"] = ["x"]
        transport = FakeTransport(all_sections({
            "sport": [bad, item("sport/1")],
            "film": [item("film/1")], "politics": [item("politics/1")],
        }))
        with tempfile.TemporaryDirectory() as tmp:
            result = self.make_client(transport, tmp).fetch_day(DATE)
        self.assertEqual([a["id"] for a in result["sports"]], ["sport/1"])

    def test_article_cut_by_cap_can_serve_another_topic(self):
        transport = FakeTransport(all_sections({
            "sport": [item("sport/1")],
            "film": [item(f"film/{i}", body="word " * (300 + i))
                     for i in range(8)] + [item("shared/1")],
            "politics": [item("shared/1")],
        }))
        with tempfile.TemporaryDirectory() as tmp:
            result = self.make_client(transport, tmp).fetch_day(DATE)
        self.assertEqual([a["id"] for a in result["current_affairs"]],
                         ["shared/1"])

    def test_pagination_fetches_page_two_when_section_is_short(self):
        def paged(url, headers, timeout):
            params = urllib.parse.parse_qs(
                urllib.parse.urlparse(url).query)
            section, page = params["section"][0], params["page"][0]
            if section == "sport" and page == "1":
                results = [item(f"sport/short{i}", body="tiny")
                           for i in range(50)]
                pages = 2
            elif section == "sport":
                results, pages = [item("sport/long")], 2
            elif section in ("film", "politics"):
                results, pages = [item(f"{section}/1")], 1
            else:
                results, pages = [], 1
            return 200, {}, json.dumps({"response": {
                "status": "ok", "pages": pages, "results": results}})

        with tempfile.TemporaryDirectory() as tmp:
            result = self.make_client(paged, tmp).fetch_day(DATE)
        self.assertEqual([a["id"] for a in result["sports"]],
                         ["sport/long"])

    def test_garbled_200_is_retried(self):
        responses = [(200, {}, "<html>not json</html>")]
        good = self.full_transport()

        def flaky(url, headers, timeout):
            if responses:
                return responses.pop(0)
            return good(url, headers, timeout)

        with tempfile.TemporaryDirectory() as tmp:
            result = self.make_client(flaky, tmp).fetch_day(DATE)
        self.assertEqual(len(result["sports"]), 1)


if __name__ == "__main__":
    unittest.main()
