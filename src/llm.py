"""One place for every model call: Gemini, cached, paced, retried.

Free-tier reality this is built for: ~15 requests/minute and ~500/day on
Gemini Flash-Lite. So identical prompts are served from a local cache
(reruns cost nothing), live calls are paced, and 429/5xx responses retry
with backoff instead of killing a multi-round run.

The API key travels in a header, never in the URL, and never appears in
error messages or logs. Cache files hold responses only, locally
(.cache/ is gitignored); prompts are hashed for the filename, never stored.
"""
import hashlib
import math
import json
import os
import pathlib
import time
import urllib.error
import urllib.parse
import urllib.request

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
USER_AGENT = "self-improving-crossword-engine/0.1"


class LLMError(RuntimeError):
    pass


class InvalidJSONError(LLMError):
    """The model replied, but not with parseable JSON. Worth a fresh call:
    one malformed reply (rerun round 5, 2027-01-01) must not kill a run.
    Other LLMErrors (quota, key, empty reply) are not retried here."""


def redact(text, secret):
    """Error-body text safe to log: secret removed first, then truncated
    (truncating first can slice through the secret and leak its start)."""
    if secret:
        text = text.replace(secret, "***")
        encoded = urllib.parse.quote_plus(secret)
        if encoded != secret:
            text = text.replace(encoded, "***")
    return text[:200]


def load_env(path=".env"):
    """Load KEY=VALUE lines into os.environ without overriding real env vars."""
    env_file = pathlib.Path(path)
    if not env_file.exists():
        return
    values = {}
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        values[key] = value  # later lines win, like other .env tools
    for key, value in values.items():
        if not os.environ.get(key):
            os.environ[key] = value


def _urllib_transport(url, headers, body, timeout):
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers), response.read().decode(errors="replace")
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read().decode(errors="replace")


class LLMClient:
    def __init__(
        self,
        api_key=None,
        model=None,
        cache_dir=".cache/llm",
        transport=None,
        sleep=time.sleep,
        clock=time.monotonic,
        min_interval=4.2,  # seconds between live calls: stays under 15/minute
        max_attempts=3,
        timeout=60,
    ):
        self.api_key = (
            api_key if api_key is not None
            else os.environ.get("GEMINI_API_KEY", "")
        )
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        self.cache_dir = pathlib.Path(cache_dir)
        self.transport = transport or _urllib_transport
        self.sleep = sleep
        self.clock = clock
        self.min_interval = min_interval
        self.max_attempts = max_attempts
        self.timeout = timeout
        self.calls_made = 0
        self.cache_hits = 0
        self._last_call_at = None

    # -- public ---------------------------------------------------------

    def generate(self, prompt, temperature=0.2, max_output_tokens=2048,
                 json_mode=False, use_cache=True):
        """One model reply. use_cache=False forces a fresh live call —
        evaluation replays must not be served the first play's answers."""
        cache_file = self._cache_file(prompt, temperature, max_output_tokens,
                                      json_mode)
        if use_cache and cache_file.exists():
            try:
                text = json.loads(cache_file.read_text())["response"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("cached response is not usable text")
                if json_mode:
                    self._parse_json(text)
                self.cache_hits += 1
                return text
            except (ValueError, KeyError, OSError, LLMError):
                pass  # unusable cache file: treat as a miss, refetch live
        if not self.api_key:
            raise LLMError("GEMINI_API_KEY is not set (see .env.example)")
        text = self._call_with_retries(prompt, temperature, max_output_tokens,
                                       json_mode)
        if not text.strip():
            raise LLMError("model returned an empty response")
        if json_mode:
            self._parse_json(text)  # never cache unparseable JSON
        if use_cache:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(".tmp")
                tmp.write_text(json.dumps({"response": text}))
                tmp.replace(cache_file)
            except OSError:
                pass  # caching is an optimisation, never a reason to fail
        return text

    def generate_json(self, prompt, **kwargs):
        kwargs.pop("json_mode", None)
        for attempt in range(3):
            try:
                return self._parse_json(
                    self.generate(prompt, json_mode=True, **kwargs))
            except InvalidJSONError:
                if attempt == 2:
                    raise
                # Malformed reply was never cached, so the retry is a
                # fresh live call with the same prompt.

    @staticmethod
    def _parse_json(text):
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`").strip()
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:]
        try:
            return json.loads(
                cleaned,
                parse_constant=lambda name: (_ for _ in ()).throw(
                    ValueError(f"invalid JSON constant {name}")
                ),
            )
        except ValueError as error:
            raise InvalidJSONError(
                f"model did not return valid JSON: {error}") from error

    # -- internals ------------------------------------------------------

    def _cache_file(self, prompt, temperature, max_output_tokens, json_mode):
        key = hashlib.sha256(
            json.dumps(
                [self.model, prompt, temperature, max_output_tokens, json_mode]
            ).encode()
        ).hexdigest()
        return self.cache_dir / f"{key}.json"

    def _pace(self):
        if self._last_call_at is None:
            return
        wait = self.min_interval - (self.clock() - self._last_call_at)
        if wait > 0:
            self.sleep(wait)

    def _call_with_retries(self, prompt, temperature, max_output_tokens,
                           json_mode):
        url = f"{API_ROOT}/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "x-goog-api-key": self.api_key,
        }
        generation = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
        }
        if json_mode:
            generation["responseMimeType"] = "application/json"
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": generation,
        }
        last_error = None
        for attempt in range(self.max_attempts):
            self._pace()
            self._last_call_at = self.clock()
            self.calls_made += 1
            try:
                status, resp_headers, resp_text = self.transport(
                    url, headers, body, self.timeout
                )
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                last_error = LLMError(f"network error calling model: {error}")
                status, resp_headers, resp_text = None, {}, ""
            if status == 200:
                return self._extract_text(resp_text)
            if status is not None and status != 429 and status < 500:
                raise LLMError(
                    f"model API returned {status}: {self._redact(resp_text)}"
                )
            if status is not None:
                last_error = LLMError(
                    f"model API returned {status}: {self._redact(resp_text)}"
                )
            if attempt + 1 < self.max_attempts:
                self.sleep(self._retry_delay(resp_headers, attempt))
        raise last_error or LLMError("model call failed")

    def _redact(self, text):
        return redact(text, self.api_key)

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
        return (5, 15, 45)[min(attempt, 2)]

    def _extract_text(self, resp_text):
        try:
            data = json.loads(resp_text)
            candidate = data["candidates"][0]
            finish = candidate.get("finishReason")
            if finish and finish != "STOP":
                raise LLMError(
                    f"model stopped early ({finish}); reply is incomplete"
                )
            parts = candidate["content"]["parts"]
            if not isinstance(parts, list):
                raise TypeError("parts is not a list")
            return "".join(
                part.get("text", "")
                for part in parts
                if isinstance(part, dict) and not part.get("thought")
            )
        except LLMError:
            raise
        except (ValueError, KeyError, IndexError, TypeError,
                AttributeError) as error:
            raise LLMError(
                "unexpected model response shape: "
                f"{self._redact(resp_text)}"
            ) from error
