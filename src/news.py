"""One day's news from the Guardian Open Platform, grouped by persona topic.

News dates are UTC days (Guardian timestamps are UTC), so a date is only
complete after 05:30 IST the next morning.

Article bodies are cached locally only (data/news/ is gitignored) and the
cache expires after 24 hours; outputs elsewhere keep clues and source
links, never bodies. A production version would use a commercial key or a
licensed feed — this module is the only place that knows the source, so
swapping it touches nothing else.

Smoke test (needs GUARDIAN_API_KEY in .env):
    python3 -m src.news 2026-12-30
"""
import datetime
import math
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from src.llm import USER_AGENT, load_env, redact

API_ROOT = "https://content.guardianapis.com/search"

# Persona topic -> Guardian sections that feed it.
TOPIC_SECTIONS = {
    "sports": ["sport", "football"],
    "entertainment": ["culture", "film", "music", "tv-and-radio"],
    "current_affairs": ["politics", "business", "technology", "world"],
}

MIN_BODY_CHARS = 500     # shorter pieces rarely carry a usable answer+clue
MAX_BODY_CHARS = 20000   # cap stored body; prompts truncate further
MAX_PER_TOPIC = 20
MAX_PER_SECTION = 8  # no section may flood a topic
CACHE_TTL_SECONDS = 24 * 60 * 60


class NewsError(RuntimeError):
    pass


def _urllib_transport(url, headers, timeout):
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), \
                response.read().decode(errors="replace")
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), \
            error.read().decode(errors="replace")


class GuardianNews:
    def __init__(
        self,
        api_key=None,
        cache_dir="data/news",
        transport=None,
        sleep=time.sleep,
        clock=time.time,
        monotonic=time.monotonic,
        min_interval=1.1,  # developer key: 1 call/second
        max_attempts=3,
        timeout=30,
    ):
        self.api_key = (
            api_key if api_key is not None
            else os.environ.get("GUARDIAN_API_KEY", "")
        )
        self.cache_dir = pathlib.Path(cache_dir)
        self.transport = transport or _urllib_transport
        self.sleep = sleep
        self.clock = clock
        self.monotonic = monotonic
        self.min_interval = min_interval
        self.max_attempts = max_attempts
        self.timeout = timeout
        self._last_call_at = None

    def fetch_day(self, news_date):
        """Articles for one date: {topic: [article, ...]}.

        Article: {id, topic, title, url, published_date, body}.
        Every article's published_date equals news_date (the puzzle
        checker requires source date == news_date).
        """
        news_date = datetime.date.fromisoformat(news_date).isoformat()
        utc_today = datetime.datetime.fromtimestamp(
            self.clock(), datetime.timezone.utc).date()
        if datetime.date.fromisoformat(news_date) >= utc_today:
            # An incomplete UTC day must never be cached or built on:
            # rerunning after it completes would serve the partial pool.
            raise NewsError(
                f"{news_date} is not a complete UTC day yet "
                f"(complete after 05:30 IST the next morning)"
            )
        self._sweep_cache()
        cached = self._read_cache(news_date)
        if cached is not None:
            return cached
        if not self.api_key:
            raise NewsError("GUARDIAN_API_KEY is not set (see .env.example)")
        by_topic, seen = {}, set()
        for topic, sections in TOPIC_SECTIONS.items():
            articles = []
            for section in sections:
                section_articles = []
                for article in self._fetch_section(news_date, section):
                    if article["id"] in seen:
                        continue
                    article["topic"] = topic
                    section_articles.append(article)
                section_articles.sort(
                    key=lambda a: len(a["body"]), reverse=True)
                kept = section_articles[:MAX_PER_SECTION]
                # Only kept articles claim their id: one cut by this
                # section's cap may still serve another topic.
                seen.update(a["id"] for a in kept)
                articles.extend(kept)
            articles.sort(key=lambda a: len(a["body"]), reverse=True)
            by_topic[topic] = articles[:MAX_PER_TOPIC]
        empty = [t for t, a in by_topic.items() if not a]
        if empty:
            # Never cache an empty/partial day: fail loudly so a rerun
            # refetches (e.g. the UTC day is not complete yet).
            raise NewsError(
                f"no usable articles for {', '.join(empty)} on {news_date}"
            )
        self._write_cache(news_date, by_topic)
        return by_topic

    # -- internals ------------------------------------------------------

    def _fetch_section(self, news_date, section):
        """Usable articles from one section. Newest first, 50 per page;
        further pages are fetched while the section is still short of
        MAX_PER_SECTION usable articles (busy sections publish far more
        than 50 a day, and the newest slice alone can be all short
        pieces)."""
        articles, page, pages = [], 1, 1
        while page <= pages and len(articles) < MAX_PER_SECTION:
            params = {
                "api-key": self.api_key,
                "from-date": news_date,
                "to-date": news_date,
                "section": section,
                "type": "article",
                "show-fields": "headline,bodyText",
                "page-size": "50",
                "order-by": "newest",
                "page": str(page),
            }
            url = f"{API_ROOT}?{urllib.parse.urlencode(params)}"
            data = self._get_json(url)
            response = data.get("response") if isinstance(data, dict) else None
            if not isinstance(response, dict) \
                    or response.get("status") != "ok":
                message = ""
                if isinstance(response, dict):
                    message = str(response.get("message", ""))
                raise NewsError(
                    f"Guardian API error for section {section}: "
                    f"{redact(message, self.api_key)}"
                )
            results = response.get("results")
            if not isinstance(results, list):
                raise NewsError(
                    f"Guardian returned no results list for {section}")
            total_pages = response.get("pages")
            pages = total_pages if isinstance(total_pages, int) else 1
            for item in results:
                if not isinstance(item, dict):
                    continue
                article = self._to_article(item, news_date)
                if article is not None:
                    articles.append(article)
            page += 1
        return articles

    @staticmethod
    def _to_article(item, news_date):
        fields = item.get("fields")
        if not isinstance(fields, dict):
            fields = {}
        title = fields.get("headline") or item.get("webTitle") or ""
        body = fields.get("bodyText") or ""
        published = item.get("webPublicationDate") or ""
        if not all(isinstance(v, str) for v in (
                title, body, published,
                item.get("id"), item.get("webUrl"))):
            return None
        title, body, published = title.strip(), body.strip(), published[:10]
        if not title or not item.get("webUrl") or not item.get("id"):
            return None
        if published != news_date or len(body) < MIN_BODY_CHARS:
            return None
        return {
            "id": item["id"],
            "topic": None,  # filled in by fetch_day
            "title": title,
            "url": item["webUrl"],
            "published_date": published,
            "body": body[:MAX_BODY_CHARS],
        }

    def _get_json(self, url):
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        last_error = None
        for attempt in range(self.max_attempts):
            self._pace()
            self._last_call_at = self.monotonic()
            try:
                status, resp_headers, text = self.transport(
                    url, headers, self.timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                last_error = NewsError(f"network error fetching news: {error}")
                status, resp_headers, text = None, {}, ""
            if status == 200:
                try:
                    return json.loads(text)
                except ValueError as error:
                    last_error = NewsError(
                        f"Guardian returned invalid JSON: {error}"
                    )
                    status = None  # garbled 200: retry like a 5xx
            if status is not None and status != 429 and status < 500:
                # Never include the URL: it carries the API key.
                raise NewsError(
                    f"Guardian API returned {status}: {redact(text, self.api_key)}"
                )
            if status is not None:
                last_error = NewsError(
                    f"Guardian API returned {status}: {redact(text, self.api_key)}"
                )
            if attempt + 1 < self.max_attempts:
                self.sleep(self._retry_delay(resp_headers, attempt))
        raise last_error or NewsError("news fetch failed")

    def _pace(self):
        if self._last_call_at is None:
            return
        wait = self.min_interval - (self.monotonic() - self._last_call_at)
        if wait > 0:
            self.sleep(wait)

    @staticmethod
    def _retry_delay(headers, attempt):
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
        if retry_after:
            try:
                seconds = float(retry_after)
            except ValueError:
                seconds = None
            if seconds is not None and math.isfinite(seconds) and seconds >= 0:
                return min(seconds, 120)
        return (2, 5, 15)[min(attempt, 2)]

    def _cache_file(self, news_date):
        return self.cache_dir / f"{news_date}.json"

    def _sweep_cache(self):
        """Delete expired cache files for every date, not just this one:
        rounds move forward and never re-fetch old dates, so expiry must
        not depend on revisiting a date."""
        if not self.cache_dir.exists():
            return
        for path in self.cache_dir.iterdir():
            if path.suffix not in (".json", ".tmp"):
                continue
            try:
                stamp = path.stat().st_mtime
                if path.suffix == ".json":
                    try:
                        fetched_at = json.loads(
                            path.read_text())["fetched_at"]
                        if isinstance(fetched_at, (int, float)) and \
                                math.isfinite(fetched_at):
                            stamp = fetched_at
                    except (ValueError, KeyError, TypeError, OSError):
                        pass
                if self.clock() - stamp > CACHE_TTL_SECONDS:
                    path.unlink(missing_ok=True)
            except OSError:
                pass

    def _read_cache(self, news_date):
        cache_file = self._cache_file(news_date)
        if not cache_file.exists():
            return None
        try:
            data = json.loads(cache_file.read_text())
            fetched_at = data["fetched_at"]
            topics = data["topics"]
            if not isinstance(fetched_at, (int, float)) or \
                    not math.isfinite(fetched_at):
                raise ValueError("bad fetched_at")
            age = self.clock() - fetched_at
            if age < 0 or age > CACHE_TTL_SECONDS:
                cache_file.unlink(missing_ok=True)
                return None
            if not isinstance(topics, dict) or \
                    set(topics) != set(TOPIC_SECTIONS):
                raise ValueError("bad topics")
            for topic, articles in topics.items():
                if not isinstance(articles, list) or not articles:
                    raise ValueError("bad article list")
                for article in articles:
                    if not isinstance(article, dict) or \
                            article.get("published_date") != news_date or \
                            article.get("topic") != topic or \
                            not all(isinstance(article.get(field), str)
                                    and article[field]
                                    for field in ("id", "title", "url",
                                                  "body")):
                        raise ValueError("cached article is unusable")
            return topics
        except (ValueError, KeyError, TypeError, OSError):
            return None  # unusable cache: refetch live

    def _write_cache(self, news_date, by_topic):
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file = self._cache_file(news_date)
            tmp = cache_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(
                {"fetched_at": self.clock(), "topics": by_topic}
            ))
            tmp.replace(cache_file)
        except OSError:
            pass  # caching is an optimisation, never a reason to fail


if __name__ == "__main__":
    load_env()
    date = sys.argv[1] if len(sys.argv) > 1 else \
        (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
    result = GuardianNews().fetch_day(date)
    for topic, articles in result.items():
        print(f"{topic}: {len(articles)} articles")
        for article in articles[:3]:
            print(f"  - {article['title']}")
