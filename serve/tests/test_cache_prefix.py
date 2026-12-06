"""Tests for explicit `cache_prefix` validation, boundary resolution, HTTP 400s, and pin-aware slot routing."""
from __future__ import annotations

import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer

from serve.api.cache_prefix import PINS_KEY, checked_cache_prefix, common_prefix_len, splice_message_sentinel
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate, TextParts
from serve.handler import make_handler
from serve.models.qwen4 import Qwen4, Qwen4Template
from serve.prompt import PromptText
from serve.router import Router
from serve.service import Service


class _WordTok:
    """Deterministic toy tokenizer (1 token per whitespace-delimited piece / char) for unit tests."""

    def __init__(self):
        self._vocab: dict[str, int] = {}
        self._rev: list[bytes] = []

    def _id(self, s: str) -> int:
        if s not in self._vocab:
            self._vocab[s] = len(self._rev)
            self._rev.append(s.encode("utf-8"))
        return self._vocab[s]

    def encode(self, text: str, parse_special: bool = False, plain=(), cuts=()) -> list[int]:
        out = []
        i = 0
        while i < len(text):
            if text[i] == "<":
                j = text.find(">", i)
                if j > i:
                    out.append(self._id(text[i:j + 1]))
                    i = j + 1
                    continue
            out.append(self._id(text[i]))
            i += 1
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self._rev[i] for i in ids).decode("utf-8", errors="replace")

    def token_bytes(self, i: int) -> bytes:
        return self._rev[i]


SIMPLE_TEMPLATE = (
    "{% if tools %}<|im_start|>system\n"
    "{% if messages[0].role == 'system' %}{{ messages[0].content }}\n{% endif %}"
    "<tools>{{ tools | tojson }}</tools><|im_end|>\n"
    "{% set start = 1 if messages[0].role == 'system' else 0 %}"
    "{% else %}{% set start = 0 %}{% endif %}"
    "{% for m in messages[start:] %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


class _RecordingEngine(MockEngine):
    """Captures PromptText / id requests and reports configurable cached token counts."""

    takes_text = True

    def __init__(self, tok: _WordTok, reused: int = 0):
        super().__init__(tok, "ok")
        self._reply_text = "ok"
        self.reused_to_report = reused
        self.seen: list[tuple[object, dict]] = []
        self.info = {"text_prompt": 1}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None,
                 pin_session=False):
        self.seen.append((ids, dict(sampling or {})))
        if isinstance(ids, PromptText):
            toks = ids.ids()
            for t in ids.pin_tokens:
                if t >= len(toks):
                    raise ValueError(f"cache_prefix tokens ({t}) must be less than prompt length ({len(toks)})")
            ids.settle(len(toks), int(max_new), self.max_context)
            n = len(toks)
        else:
            n = len(ids)
        out = self.tok.encode(self._reply_text)
        for t in out:
            yield t
        self.last = {
            "generated": len(out), "prompt": n, "prompt_ms": 1.0, "decode_ms": 1.0,
            "finish": "stop", "reused": min(self.reused_to_report, n),
            "drafts_accepted": 0, "drafts_offered": 0,
        }


class TestCachePrefixValidation(unittest.TestCase):
    def setUp(self):
        self.msgs = [
            {"role": "system", "content": "You are a helpful agent."},
            {"role": "user", "content": "IDENTITY: Alpha. MEMORY: none. OBS: hello"},
        ]

    def test_valid_single_and_list_forms(self):
        self.assertEqual(checked_cache_prefix({}, self.msgs), [])
        self.assertEqual(checked_cache_prefix({"cache_prefix": None}, self.msgs), [])
        self.assertEqual(checked_cache_prefix({"cache_prefix": {"messages": 1}}, self.msgs), [{"messages": 1}])
        self.assertEqual(checked_cache_prefix({"cache_prefix": {"tokens": 50}}, self.msgs), [{"tokens": 50}])
        self.assertEqual(
            checked_cache_prefix({"cache_prefix": {"message": 1, "chars": 16}}, self.msgs),
            [{"message": 1, "chars": 16}],
        )
        self.assertEqual(
            checked_cache_prefix({"cache_prefix": [{"messages": 1}, {"message": 1, "chars": 16}]}, self.msgs),
            [{"messages": 1}, {"message": 1, "chars": 16}],
        )

    def test_rejects_malformed_mixed_unknown_and_out_of_range(self):
        bad = [
            "messages",
            123,
            True,
            {},
            [],
            ["not-an-object"],
            {"unknown": 1},
            {"messages": 1, "tokens": 10},
            {"messages": 1, "extra": 2},
            {"message": 0},
            {"chars": 5},
            {"message": 0, "chars": 5, "tokens": 10},
            {"messages": 0},
            {"messages": -1},
            {"messages": True},
            {"messages": 3},              # past len(messages) == 2
            {"tokens": 0},
            {"tokens": -5},
            {"tokens": False},
            {"message": -1, "chars": 5},
            {"message": 2, "chars": 5},   # out of range
            {"message": 1, "chars": 0},
            {"message": 1, "chars": 999}, # past len(content)
            [{"messages": 1}, {"bad": 1}],
        ]
        for val in bad:
            with self.subTest(val=val):
                with self.assertRaises(ValueError):
                    checked_cache_prefix({"cache_prefix": val}, self.msgs)

    def test_textparts_length_and_splice(self):
        msgs = [{"role": "user", "content": TextParts(["IDENTITY.", "OBS"])}]
        self.assertEqual(checked_cache_prefix({"cache_prefix": {"message": 0, "chars": 9}}, msgs),
                         [{"message": 0, "chars": 9}])
        with self.assertRaises(ValueError):
            checked_cache_prefix({"cache_prefix": {"message": 0, "chars": 13}}, msgs)
        spliced = splice_message_sentinel(msgs, 0, 9, "<PIN>")
        self.assertEqual(str(spliced[0]["content"]), "IDENTITY.<PIN>OBS")


class TestCachePrefixResolution(unittest.TestCase):
    def test_jinja_messages_includes_tools_and_list_boundary(self):
        tok = _WordTok()
        eng = _RecordingEngine(tok)
        svc = Service(eng, tok, ChatTemplate(SIMPLE_TEMPLATE))
        tools = [{"name": "move", "description": "move agent", "parameters": {"type": "object"}}]
        msgs = [
            {"role": "system", "content": "System prompt + API doc"},
            {"role": "user", "content": "IDENTITY...MEMORY...OBS 1"},
        ]
        prompt, _, _ = svc.prepare(
            msgs, tools, {}, max_new=16,
            cache_prefix=[{"messages": 1}, {"message": 1, "chars": len("IDENTITY...MEMORY...")}],
        )
        self.assertIsInstance(prompt, PromptText)
        self.assertEqual(len(prompt.pin_chars), 2)
        p1, p2 = prompt.pin_chars
        # First pin includes the system message AND the rendered tool definitions
        self.assertIn("<tools>", prompt.body[:p1])
        self.assertIn('"move"', prompt.body[:p1])
        self.assertTrue(prompt.body[p1:].startswith("<|im_start|>user\n"))
        # Second pin sits right between MEMORY... and OBS 1
        self.assertTrue(prompt.body[:p2].endswith("IDENTITY...MEMORY..."))
        self.assertTrue(prompt.body[p2:].startswith("OBS 1"))
        self.assertIn(" pin_byte=", prompt.header_words())

    def test_qwen4_encoder_includes_tools_and_thinking_prefix_behaviour(self):
        tok = _WordTok()
        eng = _RecordingEngine(tok)
        svc = Service(eng, tok, Qwen4Template(), dialect=Qwen4())
        tools = [{"name": "act", "description": "take action", "parameters": {"type": "object", "properties": {}}}]
        msgs = [
            {"role": "system", "content": "Shared world rules."},
            {"role": "user", "content": "IDENTITY: hero\nOBS: forest"},
        ]
        p_on, _, _ = svc.prepare(msgs, tools, {"enable_thinking": True}, max_new=16,
                                 cache_prefix=[{"messages": 1}, {"message": 1, "chars": len("IDENTITY: hero\n")}])
        p_off, _, _ = svc.prepare(msgs, tools, {"enable_thinking": False}, max_new=16,
                                  cache_prefix=[{"messages": 1}])
        self.assertEqual(len(p_on.pin_chars), 2)
        self.assertIn("Reasoning effort is set to high.", p_on.body[:p_on.pin_chars[0]])
        self.assertIn("act", p_on.body[:p_on.pin_chars[0]])
        self.assertIn("Shared world rules.", p_on.body[:p_on.pin_chars[0]])
        self.assertTrue(p_on.body[p_on.pin_chars[0]:].startswith("<|im_start|>user\n"))
        self.assertTrue(p_on.body[:p_on.pin_chars[1]].endswith("IDENTITY: hero\n"))
        self.assertTrue(p_on.body[p_on.pin_chars[1]:].startswith("OBS: forest"))
        # Confirm Qwen4 puts effort in turn 0 so enable_thinking=False has a distinct pinned prefix
        self.assertIn("Reasoning effort is set to off.", p_off.body[:p_off.pin_chars[0]])
        self.assertNotEqual(p_on.body[:p_on.pin_chars[0]], p_off.body[:p_off.pin_chars[0]])

    def test_template_quirk_falls_back_to_lcp_without_failing(self):
        # A quirky template that formats messages[:1] differently when a user message follows
        quirky = (
            "{% if messages|length == 1 %}PREFIX_A_ONLY{% else %}PREFIX_A_FULL{% endif %}"
            "{% for m in messages %}{{ m.content }}{% endfor %}"
        )
        tok = _WordTok()
        eng = _RecordingEngine(tok)
        svc = Service(eng, tok, ChatTemplate(quirky))
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        prompt, _, _ = svc.prepare(msgs, None, {}, max_new=16, cache_prefix=[{"messages": 1}])
        self.assertEqual(prompt.pin_chars, [common_prefix_len("PREFIX_A_ONLYS", "PREFIX_A_FULLSU")])


class TestCachePrefixHttp(unittest.TestCase):
    def setUp(self):
        self.tok = _WordTok()
        self.eng = _RecordingEngine(self.tok, reused=42)
        self.svc = Service(self.eng, self.tok, ChatTemplate(SIMPLE_TEMPLATE), model_name="qwen4")
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Router([self.svc])))
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def _post(self, body: dict):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        conn.close()
        return resp.status, raw

    def test_bad_cache_prefix_returns_400(self):
        status, raw = self._post({
            "model": "qwen4",
            "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
            "cache_prefix": {"messages": 1, "tokens": 5},
        })
        self.assertEqual(status, 400)
        self.assertIn("cache_prefix", raw)

    def test_tokens_past_end_returns_400(self):
        status, raw = self._post({
            "model": "qwen4",
            "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
            "cache_prefix": {"tokens": 99999},
            "stream": True,
        })
        self.assertEqual(status, 400)
        self.assertIn("cache_prefix", raw)

    def test_stream_include_usage_reports_cached_tokens_in_final_chunk(self):
        status, raw = self._post({
            "model": "qwen4",
            "messages": [
                {"role": "system", "content": "System prompt with tools"},
                {"role": "user", "content": "Hello agent"},
            ],
            "tools": [{"type": "function", "function": {"name": "ping", "description": "p", "parameters": {"type": "object"}}}],
            "cache_prefix": {"messages": 1},
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        self.assertEqual(status, 200)
        events = [json.loads(line[6:]) for line in raw.splitlines()
                  if line.startswith("data: ") and line[6:] != "[DONE]"]
        self.assertEqual(events[-1]["choices"], [])
        self.assertEqual(events[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 42)
        self.assertEqual(len(self.eng.seen), 1)
        prompt_obj = self.eng.seen[0][0]
        self.assertIsInstance(prompt_obj, PromptText)
        self.assertIn(" pin_byte=", prompt_obj.header_words())


class TestPinAwareSlotRouting(unittest.TestCase):
    def _engine_with_slots(self, held: list[int]) -> ProcessEngine:
        e = ProcessEngine.__new__(ProcessEngine)
        n = len(held)
        e.batch = n
        e.slot_order = list(range(n))
        e.slot_busy = [False] * n
        e.slot_held = list(held)
        e.slot_used = [float(i) for i in range(n)]
        e.slot_owner = {}
        return e

    def test_empty_slot_preferred_when_pin_covers_shared_head(self):
        # Slot 0 holds agent 1's conversation (2500 tokens, sharing 2000-token system prefix).
        # Slot 1 is empty. A new agent shares 2000 tokens with slot 0 AND a 2000-token pin exists.
        e = self._engine_with_slots([2500, 0, 0, 0])
        # Without pin_match, shared_head(0) == 2000 >= SHARED_HEAD_MIN takes slot 0.
        self.assertEqual(e.pick_slot([2000, 0, 0, 0], 2300), 0)
        # With pin_match == 2000, slot 1 (empty) gets the same 2000 tokens from the pin without clobbering slot 0!
        self.assertEqual(e.pick_slot([2000, 0, 0, 0], 2300, pin_match=2000), 1)
        # Agent 1's follow-up continuation (meet[0] == 2500 == held[0]) still routes to slot 0!
        self.assertEqual(e.pick_slot([2500, 0, 0, 0], 2650, pin_match=2000), 0)
        # If slot 0 had a DEEPER shared checkpoint (3000 > pin_match 2000), slot 0 is still preferred.
        e2 = self._engine_with_slots([3500, 0])
        self.assertEqual(e2.pick_slot([3000, 0], 3200, pin_match=2000), 0)


if __name__ == "__main__":
    unittest.main()
