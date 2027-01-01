"""llm.py tests with a fake transport: no network, no real key.

Run: python3 -m unittest discover -s tests
"""
import json
import os
import pathlib
import sys
import tempfile
import unittest
import unittest.mock
import urllib.error

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.llm import LLMClient, LLMError, _urllib_transport, load_env


def ok_response(text):
    body = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    return 200, {}, json.dumps(body)


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, body))
        return self.responses.pop(0)


class TestLLMClient(unittest.TestCase):
    def make_client(self, transport, tmp, **kwargs):
        return LLMClient(
            api_key="test-key",
            model="test-model",
            cache_dir=pathlib.Path(tmp) / "cache",
            transport=transport,
            sleep=lambda seconds: None,
            min_interval=0,
            **kwargs,
        )

    def test_generate_and_cache_hit(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([ok_response("hello")])
            client = self.make_client(transport, tmp)
            self.assertEqual(client.generate("hi"), "hello")
            self.assertEqual(client.generate("hi"), "hello")
            self.assertEqual(len(transport.calls), 1)  # second was cached
            self.assertEqual(client.cache_hits, 1)
            url, headers, body = transport.calls[0]
            self.assertNotIn("test-key", url)
            self.assertEqual(headers["x-goog-api-key"], "test-key")

    def test_different_prompt_is_not_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([ok_response("a"), ok_response("b")])
            client = self.make_client(transport, tmp)
            self.assertEqual(client.generate("one"), "a")
            self.assertEqual(client.generate("two"), "b")

    def test_retries_on_429_then_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport(
                [(429, {"Retry-After": "1"}, "slow down"), ok_response("ok")]
            )
            client = self.make_client(transport, tmp)
            self.assertEqual(client.generate("hi"), "ok")
            self.assertEqual(len(transport.calls), 2)

    def test_no_retry_on_400(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([(400, {}, "bad request")])
            client = self.make_client(transport, tmp)
            with self.assertRaises(LLMError):
                client.generate("hi")
            self.assertEqual(len(transport.calls), 1)

    def test_gives_up_after_max_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([(503, {}, "down")] * 3)
            client = self.make_client(transport, tmp)
            with self.assertRaises(LLMError):
                client.generate("hi")
            self.assertEqual(len(transport.calls), 3)

    def test_missing_key_fails_before_any_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([])
            client = LLMClient(
                api_key="",
                cache_dir=pathlib.Path(tmp) / "cache",
                transport=transport,
            )
            with self.assertRaises(LLMError):
                client.generate("hi")
            self.assertEqual(transport.calls, [])

    def test_generate_json_strips_code_fence(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([ok_response('```json\n{"a": 1}\n```')])
            client = self.make_client(transport, tmp)
            self.assertEqual(client.generate_json("hi"), {"a": 1})

    def test_generate_json_retries_malformed_reply(self):
        # One malformed JSON reply must not kill a run (rerun round 5,
        # 2027-01-01): fresh call, same prompt, garbage never cached.
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport(
                [ok_response('{"a": 1,}'), ok_response('{"a": 1}')])
            client = self.make_client(transport, tmp)
            self.assertEqual(client.generate_json("hi"), {"a": 1})
            self.assertEqual(len(transport.calls), 2)

    def test_generate_json_rejects_garbage_after_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([ok_response("not json")] * 3)
            client = self.make_client(transport, tmp)
            with self.assertRaises(LLMError):
                client.generate_json("hi")
            self.assertEqual(len(transport.calls), 3)

    def test_generate_json_does_not_retry_other_errors(self):
        # Only malformed JSON retries; a 400 must fail fast, not burn
        # 3 JSON retries x 3 HTTP retries.
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([(400, {}, "bad request")])
            client = self.make_client(transport, tmp)
            with self.assertRaises(LLMError):
                client.generate_json("hi")
            self.assertEqual(len(transport.calls), 1)

    def test_pacing_waits_between_live_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            sleeps = []
            now = [100.0]
            transport = FakeTransport([ok_response("a"), ok_response("b")])
            client = LLMClient(
                api_key="test-key",
                model="test-model",
                cache_dir=pathlib.Path(tmp) / "cache",
                transport=transport,
                sleep=sleeps.append,
                clock=lambda: now[0],
                min_interval=4.2,
            )
            client.generate("one")
            now[0] += 1.0  # only 1s later: must wait ~3.2s
            client.generate("two")
            self.assertEqual(len(sleeps), 1)
            self.assertAlmostEqual(sleeps[0], 3.2, places=5)


    def test_empty_response_raises_and_is_not_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([ok_response(""), ok_response("real")])
            client = self.make_client(transport, tmp)
            with self.assertRaises(LLMError):
                client.generate("hi")
            self.assertEqual(client.generate("hi"), "real")

    def test_unparseable_json_is_not_cached(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport(
                [ok_response('{"a": '), ok_response('{"a": 1}')]
            )
            client = self.make_client(transport, tmp)
            # Garbage is retried live, never cached; the valid reply is.
            self.assertEqual(client.generate_json("hi"), {"a": 1})
            self.assertEqual(client.generate_json("hi"), {"a": 1})
            self.assertEqual(len(transport.calls), 2)

    def test_corrupt_cache_file_is_a_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([ok_response("fresh")])
            client = self.make_client(transport, tmp)
            cache_file = client._cache_file("hi", 0.2, 2048, False)
            cache_file.parent.mkdir(parents=True)
            cache_file.write_text("not json{")
            self.assertEqual(client.generate("hi"), "fresh")

    def test_use_cache_false_forces_live_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([ok_response("one"), ok_response("two")])
            client = self.make_client(transport, tmp)
            self.assertEqual(client.generate("hi"), "one")
            self.assertEqual(client.generate("hi", use_cache=False), "two")
            self.assertEqual(len(transport.calls), 2)

    def test_cache_write_failure_still_returns_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocker = pathlib.Path(tmp) / "blocker"
            blocker.write_text("file, not a directory")
            transport = FakeTransport([ok_response("kept")])
            client = LLMClient(
                api_key="test-key",
                model="test-model",
                cache_dir=blocker / "cache",
                transport=transport,
                sleep=lambda seconds: None,
                min_interval=0,
            )
            self.assertEqual(client.generate("hi"), "kept")

    def test_network_error_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def flaky(url, headers, body, timeout):
                calls.append(url)
                if len(calls) == 1:
                    raise TimeoutError("timed out")
                return ok_response("recovered")

            client = self.make_client(flaky, tmp)
            self.assertEqual(client.generate("hi"), "recovered")

    def test_blocked_prompt_shape_raises_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocked = json.dumps({"promptFeedback": {"blockReason": "SAFETY"}})
            transport = FakeTransport([(200, {}, blocked)])
            client = self.make_client(transport, tmp)
            with self.assertRaises(LLMError):
                client.generate("hi")

    def test_bad_retry_after_header_falls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport(
                [(429, {"Retry-After": "-5"}, "slow"), ok_response("ok")]
            )
            client = self.make_client(transport, tmp)
            self.assertEqual(client.generate("hi"), "ok")

    def test_error_message_redacts_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([(400, {}, "bad key test-key rejected")])
            client = self.make_client(transport, tmp)
            with self.assertRaises(LLMError) as caught:
                client.generate("hi")
            self.assertNotIn("test-key", str(caught.exception))

    def test_generate_json_uppercase_fence(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([ok_response('```JSON\n{"a": 1}\n```')])
            client = self.make_client(transport, tmp)
            self.assertEqual(
                client.generate_json("hi", json_mode=True), {"a": 1}
            )


    def test_unusable_cached_values_are_misses(self):
        for bad in ('{"response": ""}', '{"response": 123}',
                    '{"response": null}'):
            with tempfile.TemporaryDirectory() as tmp:
                transport = FakeTransport([ok_response("fresh")])
                client = self.make_client(transport, tmp)
                cache_file = client._cache_file("hi", 0.2, 2048, False)
                cache_file.parent.mkdir(parents=True)
                cache_file.write_text(bad)
                self.assertEqual(client.generate("hi"), "fresh")

    def test_invalid_utf8_cache_file_is_a_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([ok_response("fresh")])
            client = self.make_client(transport, tmp)
            cache_file = client._cache_file("hi", 0.2, 2048, False)
            cache_file.parent.mkdir(parents=True)
            cache_file.write_bytes(b"\xff\xfe{}")
            self.assertEqual(client.generate("hi"), "fresh")

    def test_cut_off_reply_raises_and_is_not_cached(self):
        body = {"candidates": [{
            "finishReason": "MAX_TOKENS",
            "content": {"parts": [{"text": "partial ans"}]},
        }]}
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport(
                [(200, {}, json.dumps(body)), ok_response("complete")]
            )
            client = self.make_client(transport, tmp)
            with self.assertRaises(LLMError):
                client.generate("hi")
            self.assertEqual(client.generate("hi"), "complete")

    def test_thought_parts_are_skipped(self):
        body = {"candidates": [{"finishReason": "STOP", "content": {
            "parts": [{"text": "thinking...", "thought": True},
                      {"text": "answer"}]}}]}
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([(200, {}, json.dumps(body))])
            client = self.make_client(transport, tmp)
            self.assertEqual(client.generate("hi"), "answer")

    def test_malformed_parts_shape_raises_llm_error(self):
        for parts in ({"text": "x"}, ["plain string"]):
            body = {"candidates": [{"content": {"parts": parts}}]}
            with tempfile.TemporaryDirectory() as tmp:
                transport = FakeTransport([(200, {}, json.dumps(body))])
                client = self.make_client(transport, tmp)
                with self.assertRaises(LLMError):
                    client.generate("hi")

    def test_redaction_when_key_straddles_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            body = "x" * 190 + "test-key" + "y" * 50
            transport = FakeTransport([(400, {}, body)])
            client = self.make_client(transport, tmp)
            with self.assertRaises(LLMError) as caught:
                client.generate("hi")
            self.assertNotIn("test-", str(caught.exception))

    def test_generate_json_rejects_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            transport = FakeTransport([ok_response('{"a": NaN}')] * 3)
            client = self.make_client(transport, tmp)
            with self.assertRaises(LLMError):
                client.generate_json("hi")


class TestTransport(unittest.TestCase):
    def test_success_with_invalid_utf8_byte(self):
        class FakeResponse:
            status = 200
            headers = {}
            def read(self):
                return b'{"ok": "\xff"}'
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
        with unittest.mock.patch(
            "src.llm.urllib.request.urlopen", return_value=FakeResponse()
        ):
            status, _, text = _urllib_transport("https://x", {}, {}, 5)
        self.assertEqual(status, 200)
        self.assertIn("ok", text)

    def test_http_error_returns_status_and_body(self):
        import io
        error = urllib.error.HTTPError(
            "https://x", 429, "slow", {}, io.BytesIO(b"rate limited")
        )
        with unittest.mock.patch(
            "src.llm.urllib.request.urlopen", side_effect=error
        ):
            status, _, text = _urllib_transport("https://x", {}, {}, 5)
        self.assertEqual((status, text), (429, "rate limited"))


class TestLoadEnv(unittest.TestCase):
    def test_loads_without_overriding(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = pathlib.Path(tmp) / ".env"
            env_file.write_text("# comment\nNEW_KEY=abc\nEXISTING_KEY=from_file\n")
            os.environ["EXISTING_KEY"] = "from_env"
            os.environ.pop("NEW_KEY", None)
            try:
                load_env(env_file)
                self.assertEqual(os.environ["NEW_KEY"], "abc")
                self.assertEqual(os.environ["EXISTING_KEY"], "from_env")
            finally:
                os.environ.pop("NEW_KEY", None)
                os.environ.pop("EXISTING_KEY", None)


    def test_export_prefix_inline_comment_and_empty_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = pathlib.Path(tmp) / ".env"
            env_file.write_text(
                "export EXPORTED_KEY=abc\nCOMMENTED_KEY=xyz # note\n"
                "EMPTY_KEY=from_file\n"
            )
            os.environ["EMPTY_KEY"] = ""
            for key in ("EXPORTED_KEY", "COMMENTED_KEY"):
                os.environ.pop(key, None)
            try:
                load_env(env_file)
                self.assertEqual(os.environ["EXPORTED_KEY"], "abc")
                self.assertEqual(os.environ["COMMENTED_KEY"], "xyz")
                self.assertEqual(os.environ["EMPTY_KEY"], "from_file")
            finally:
                for key in ("EXPORTED_KEY", "COMMENTED_KEY", "EMPTY_KEY"):
                    os.environ.pop(key, None)


    def test_bom_quoted_hash_and_duplicate_last_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = pathlib.Path(tmp) / ".env"
            env_file.write_bytes(
                b"\xef\xbb\xbfBOM_KEY=abc\n"
                b'QUOTED_KEY="a # b"\n'
                b"DUP_KEY=first\nDUP_KEY=second\n"
            )
            for key in ("BOM_KEY", "QUOTED_KEY", "DUP_KEY"):
                os.environ.pop(key, None)
            try:
                load_env(env_file)
                self.assertEqual(os.environ["BOM_KEY"], "abc")
                self.assertEqual(os.environ["QUOTED_KEY"], "a # b")
                self.assertEqual(os.environ["DUP_KEY"], "second")
            finally:
                for key in ("BOM_KEY", "QUOTED_KEY", "DUP_KEY"):
                    os.environ.pop(key, None)


if __name__ == "__main__":
    unittest.main()
