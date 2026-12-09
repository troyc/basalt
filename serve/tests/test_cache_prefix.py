"""Tests for explicit `cache_prefix` validation, boundary resolution, HTTP 400s, and pin-aware slot routing."""
from __future__ import annotations

import base64
import concurrent.futures
import http.client
import io
import json
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from serve.api.cache_prefix import (
    MAX_PINS_PER_REQUEST, PINS_KEY, checked_cache_prefix, common_prefix_len, splice_message_sentinel,
)
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate, TextParts, openai_to_messages
from serve.handler import make_handler, serve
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
        e.slot_cancelled = [False] * n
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

    def test_same_length_tie_breaking_prefers_lru_or_exact_shorter_slot(self):
        # All slots are warm; slot 0 is hot (most recently used) and holds 9200 tokens, slot 2 is LRU.
        # With pin_match >= meet[slot], pick_slot must take LRU slot 2 rather than truncating hot slot 0.
        e = self._engine_with_slots([9200, 5000, 3000])
        e.slot_used = [100.0, 50.0, 10.0]
        self.assertEqual(e.pick_slot([1930, 1930, 1930], 2345, pin_match=1930), 2)
        # Longer pin_match also avoids truncating any warm slot.
        self.assertEqual(e.pick_slot([1930, 1930, 1930], 2345, pin_match=2000), 2)
        # A slot holding ONLY the pinned prefix (no unshared suffix) is preferred directly without truncation.
        e2 = self._engine_with_slots([9200, 1930, 5000])
        e2.slot_used = [100.0, 90.0, 10.0]
        self.assertEqual(e2.pick_slot([1930, 1930, 1930], 2345, pin_match=1930), 1)

    def test_cancelled_slot_stays_eligible_even_when_pin_covers_match(self):
        # A cancelled slot has nothing worth protecting: reuse its in-VRAM checkpoint directly even when pin_match >= m.
        e = self._engine_with_slots([2500, 0, 0, 0])
        e.slot_cancelled[0] = True
        self.assertEqual(e.pick_slot([2000, 0, 0, 0], 2300, pin_match=2000), 0)
        # Same for a session-owned slot: a non-cancelled warm own slot yields to an unowned empty slot under pin_match,
        # whereas a cancelled own slot is reused directly.
        e.slot_owner = {0: "s1"}
        self.assertEqual(e.pick_slot([2000, 0, 0, 0], 2300, session="s1", pin_match=2000), 0)
        e.slot_cancelled[0] = False
        self.assertEqual(e.pick_slot([2000, 0, 0, 0], 2300, session="s1", pin_match=2000), 1)

    def test_hold_prompt_sends_emb_path_for_multimodal_requests(self):
        e = ProcessEngine.__new__(ProcessEngine)
        e.prompt_lock = threading.Lock()
        e.wlock = threading.Lock()
        e.prompt_q = queue.Queue()
        e.prompt_q.put("PROMPT 7 4")
        e.gen = 1
        e.silence_s = 0
        e.alive = lambda: True
        buf = io.StringIO()
        e.proc = types.SimpleNamespace(stdin=buf)

        handle, n = e._hold_prompt([10, 20, 30, 40], "/tmp/req-1.sve", pins=[2])
        self.assertEqual((handle, n), (7, 4))
        self.assertEqual(buf.getvalue(), "PROMPTI img emb=/tmp/req-1.sve pin=2 10,20,30,40\n")

        buf.seek(0)
        buf.truncate(0)
        e.prompt_q.put("PROMPT 8 4")
        handle, n = e._hold_prompt([10, 20, 30, 40], "/tmp/req-1.sve", pins=[2], cvec=" cvec=0")
        self.assertEqual((handle, n), (8, 4))
        self.assertEqual(buf.getvalue(), "PROMPTI img emb=/tmp/req-1.sve cvec=0 pin=2 10,20,30,40\n")


class _FakeVision:
    """Minimal Vision double that writes real EVS1 .sve records so the engine hashes distinct images distinctly."""

    in_engine = False
    mode = "cpu"

    def __init__(self, tmpdir: Path, img_tokens: int = 32):
        self.dir = tmpdir
        self.img_tokens = img_tokens
        self._seq = 0

    def read(self, sources, access=None):
        out = []
        for s in sources:
            if isinstance(s, str) and s.startswith("data:") and "," in s:
                out.append(base64.b64decode(s.split(",", 1)[1]))
            else:
                out.append(str(s).encode("utf-8"))
        return out

    def encode(self, datas: list[bytes]):
        self._seq += 1
        out = self.dir / f"req-{self._seq}.sve"
        counts = []
        with open(out, "wb") as f:
            for d in datas:
                val = float((sum(d) % 997) + 1)
                hdr = struct.pack("<5i", 0x31455653, self.img_tokens, self.img_tokens, 1, 2)
                rows = struct.pack("<" + "f" * (self.img_tokens * 2), *([val] * (self.img_tokens * 2)))
                f.write(hdr + rows)
                counts.append(self.img_tokens)
        return out, counts


class TestMultimodalPinResolution(unittest.TestCase):
    def test_prepare_maps_pins_before_and_after_image_and_allows_expanded_token_pin(self):
        with tempfile.TemporaryDirectory() as td:
            tok = _WordTok()
            eng = _RecordingEngine(tok)
            eng.max_context = 4096
            vis = _FakeVision(Path(td), img_tokens=16)
            svc = Service(eng, tok, Qwen4Template(), dialect=Qwen4(), vision=vis)
            msgs, _, _ = openai_to_messages({"messages": [
                {"role": "system", "content": "Shared system rules."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUFB"}},
                        {"type": "text", "text": "Describe the image."},
                    ],
                },
                {"role": "assistant", "content": "A picture."},
                {"role": "user", "content": "Follow up."},
            ]})
            pins: list[int] = []
            ids, _, _ = svc.prepare(
                msgs, None, {"enable_thinking": False}, max_new=16,
                cache_prefix=[{"messages": 1}, {"messages": 2}], out_pins=pins,
            )
            self.assertEqual(len(pins), 2)
            # First pin (system message) sits strictly before the image pad run.
            pad_id = tok.encode(Qwen4().image_pad, parse_special=True)[0]
            first_pad = ids.index(pad_id)
            last_pad = len(ids) - 1 - ids[::-1].index(pad_id)
            self.assertEqual(last_pad - first_pad + 1, 16)
            self.assertLess(pins[0], first_pad)
            # Second pin (after user message containing the image) shifts past all 16 expanded pad tokens.
            self.assertGreater(pins[1], last_pad)
            self.assertIn("Describe the image.", tok.decode(ids[:pins[1]]))
            self.assertNotIn("A picture.", tok.decode(ids[:pins[1]]))

            # Explicit token pin past unexpanded length but within expanded length succeeds.
            pins_tok: list[int] = []
            unexpanded_len = len(ids) - 15
            ids2, _, _ = svc.prepare(
                msgs, None, {"enable_thinking": False}, max_new=16,
                cache_prefix=[{"messages": 1}, {"tokens": unexpanded_len + 5}], out_pins=pins_tok,
            )
            self.assertIn(unexpanded_len + 5, pins_tok)
            self.assertGreater(len(ids2), unexpanded_len + 5)


FAKE_PIN_ENGINE = r'''
import json, struct, sys, threading, time

SLOTS = 12
IMAGE_PAD = int(sys.argv[1])
LOG_PATH = sys.argv[2]

log_lock = threading.Lock()
def record(obj):
    with log_lock:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj) + "\n")

def fnv1a(data, h=1469598103934665603):
    mask = (1 << 64) - 1
    for b in data:
        h ^= b
        h = (h * 1099511628211) & mask
    return h

def hash_sve(path, ids):
    out = []
    with open(path, "rb") as f:
        i, n = 0, len(ids)
        while i < n:
            if ids[i] != IMAGE_PAD:
                i += 1
                continue
            hdr = f.read(20)
            if len(hdr) != 20:
                return None
            magic, nrows, nx, ny, embd = struct.unpack("<5i", hdr)
            if magic != 0x31455653 or nrows < 1 or embd < 1:
                return None
            run = 0
            while i + run < n and run < nrows and ids[i + run] == IMAGE_PAD:
                run += 1
            if run != nrows or (i + run < n and ids[i + run] == IMAGE_PAD):
                return None
            rows = f.read(nrows * embd * 4)
            if len(rows) != nrows * embd * 4:
                return None
            h = fnv1a(struct.pack("<3q", nrows, nx, ny))
            h = fnv1a(rows, h)
            out.append((i, h))
            i += run
    return out

def imgs_below(imgs, limit):
    return [(s, h) for (s, h) in imgs if s < limit]

def tok_text(text):
    # Match _ByteTok: special tags <...> -> fixed ids >= 256; other bytes -> 0..255.
    tags = {
        "<|im_start|>": 256, "<|im_end|>": 257, "<|vision_start|>": 258,
        "<|vision_end|>": 259, "<|image_pad|>": IMAGE_PAD, "<think>": 261, "</think>": 262,
        "<tool_call>": 263, "</tool_call>": 264,
    }
    out = []
    i = 0
    while i < len(text):
        hit = False
        for tag, tid in tags.items():
            if text.startswith(tag, i):
                out.append(tid)
                i += len(tag)
                hit = True
                break
        if not hit:
            for b in text[i].encode("utf-8"):
                out.append(b)
            i += 1
    return out

def tok_bytes_len(tid):
    rev = {256: 12, 257: 10, 258: 16, 259: 14, IMAGE_PAD: 13, 261: 7, 262: 8, 263: 11, 264: 12}
    return rev.get(tid, 1)

prompts = {}   # handle -> dict(ids, media, pins, imgs, has_imgs, cvec)
hseq = 0
slots = [{"ids": [], "imgs": [], "checks": [], "active": False, "cvec": True} for _ in range(SLOTS)]
pins = []      # list of (ids, imgs, cvec)

import queue
cmds = queue.Queue()
def reader():
    rd = sys.stdin.buffer
    global hseq
    while True:
        raw = rd.readline()
        if not raw:
            break
        l = raw.decode("utf-8").strip()
        if l.startswith("PROMPT "):
            w = l.split()
            nbytes = int(w[1])
            pin_bytes = []
            cvec = True
            for tok in w[2:]:
                if tok.startswith("pin_byte="):
                    pin_bytes = [int(x) for x in tok[9:].split(",") if x]
                elif tok in ("cvec=0", "cvec=1"):
                    cvec = tok != "cvec=0"
            body = rd.read(nbytes).decode("utf-8")
            ids = tok_text(body)
            rp = []
            acc, ti = 0, 0
            for b in sorted(set(pin_bytes)):
                while ti < len(ids):
                    sz = tok_bytes_len(ids[ti])
                    if acc + sz > b:
                        break
                    acc += sz
                    ti += 1
                if 0 < ti < len(ids):
                    rp.append(ti)
            hseq += 1
            prompts[hseq] = {"ids": ids, "media": False, "pins": sorted(set(rp)), "imgs": [], "has_imgs": False, "cvec": cvec}
            print(f"PROMPT {hseq} {len(ids)}", flush=True)
            continue
        if l.startswith("PROMPTI"):
            w = l.split()
            media, emb_path, rp, cvec = False, None, [], True
            for tok in w[1:-1]:
                if tok == "img":
                    media = True
                elif tok.startswith("emb="):
                    emb_path = tok[4:]
                    media = True
                elif tok in ("cvec=0", "cvec=1"):
                    cvec = tok != "cvec=0"
                elif tok.startswith("pin="):
                    rp = [int(x) for x in tok[4:].split(",") if x]
            ids = [int(x) for x in w[-1].split(",") if x]
            imgs, has_imgs = [], False
            if emb_path:
                parsed = hash_sve(emb_path, ids)
                if parsed is not None:
                    imgs, has_imgs = parsed, True
            hseq += 1
            prompts[hseq] = {"ids": ids, "media": media, "pins": sorted(set(rp)), "imgs": imgs, "has_imgs": has_imgs, "cvec": cvec}
            print(f"PROMPT {hseq} {len(ids)}", flush=True)
            continue
        cmds.put(l)
    cmds.put(None)

threading.Thread(target=reader, daemon=True).start()
print(f"INFO engine=0.7.0 text_prompt=1 batch_slots={SLOTS} slot_cache=1 slot0_solo=1 solo_any_slot=1", flush=True)
print("READY 65536 stop", flush=True)

def lcp(a, b):
    lim = min(len(a), len(b))
    i = 0
    while i < lim and a[i] == b[i]:
        i += 1
    return i

def pin_best(ids, imgs, media, has_imgs, cvec=True):
    best = 0
    if not media or has_imgs:
        for pids, pimgs, pcvec in pins:
            n = len(pids)
            if pcvec == cvec and 0 < n < len(ids) and ids[:n] == pids and imgs_below(imgs, n) == pimgs:
                best = max(best, n)
    else:
        first_m = next((i for i, t in enumerate(ids) if t == IMAGE_PAD), len(ids))
        for pids, pimgs, pcvec in pins:
            n = len(pids)
            if pcvec == cvec and 0 < n <= first_m and n < len(ids) and ids[:n] == pids and not pimgs:
                best = max(best, n)
    return best

def run_prefill(slot, ids, imgs, req_pins, cvec=True):
    sl = slots[slot]
    vram_best = 0
    if sl["cvec"] == cvec:
        if sl["ids"] and len(sl["ids"]) < len(ids) and ids[:len(sl["ids"])] == sl["ids"] and imgs_below(imgs, len(sl["ids"])) == sl["imgs"]:
            vram_best = len(sl["ids"])
        for cids, cimgs in sl["checks"]:
            cl = len(cids)
            if cl > vram_best and cl < len(ids) and ids[:cl] == cids and imgs_below(imgs, cl) == cimgs:
                vram_best = cl
    pm = pin_best(ids, imgs, False, True, cvec)
    reused = pm if pm > vram_best else vram_best
    checks = []
    # Keep root/pin checkpoints + media_at checkpoint (right after last image pad) + turn_at checkpoint.
    for p in req_pins:
        if 0 < p < len(ids):
            c = (ids[:p], imgs_below(imgs, p))
            checks.append(c)
            pentry = (c[0], c[1], cvec)
            if pentry not in pins:
                pins.append(pentry)
    if imgs:
        last_start = imgs[-1][0]
        end = last_start
        while end < len(ids) and ids[end] == IMAGE_PAD:
            end += 1
        if 0 < end < len(ids) - 1:
            checks.append((ids[:end], imgs_below(imgs, end)))
    checks.append((ids[:-1], imgs_below(imgs, len(ids) - 1)))
    # Simulate generated reply tokens (3 tokens + <|im_end|>).
    reply = [ord("o"), ord("k"), 257]
    sl["ids"] = ids + reply[:-1]
    sl["imgs"] = imgs_below(imgs, len(sl["ids"]))
    sl["checks"] = checks
    sl["cvec"] = cvec
    record({"slot": slot, "prompt": len(ids), "reused": reused, "media": bool(imgs), "cvec": cvec})
    return reused, reply

while True:
    line = cmds.get()
    if line is None or line == "QUIT":
        break
    if line.startswith("PFREE "):
        prompts.pop(int(line.split()[1]), None)
        continue
    if line.startswith("PMATCH "):
        h = int(line.split()[1])
        p = prompts[h]
        ids, media, imgs, has_imgs, cvec = p["ids"], p["media"], p["imgs"], p["has_imgs"], p["cvec"]
        check_imgs = (not media) or has_imgs
        parts = []
        for b in range(SLOTS):
            sl = slots[b]
            if sl["active"] or not sl["ids"]:
                parts.append("0:0")
                continue
            held = len(sl["ids"])
            if sl["cvec"] != cvec:
                parts.append(f"0:{held}")
                continue
            sh = lcp(ids, sl["ids"])
            m = held if held < len(ids) and sh == held else 0
            if m > 0 and check_imgs and imgs_below(imgs, m) != imgs_below(sl["imgs"], m):
                m = 0
            for cids, cimgs in sl["checks"]:
                cl = len(cids)
                if cl > m and cl <= sh and cl < len(ids) and ids[:cl] == cids:
                    if not check_imgs or imgs_below(imgs, cl) == cimgs:
                        m = cl
            parts.append(f"{m}:{held}")
        pm = pin_best(ids, imgs, media, has_imgs, cvec)
        suffix = f" pin={pm}" if pm > 0 else ""
        print(f"PMATCH {h} {' '.join(parts)}{suffix}", flush=True)
        continue
    if line.startswith(("SGEN ", "SGENI ", "BGEN ", "BGENI ")):
        w = line.split()
        cmd = w[0]
        slot = int(w[1])
        cvec = True
        for tok in w[2:]:
            if tok in ("cvec=0", "cvec=1"):
                cvec = tok != "cvec=0"
        ref = w[-1]
        h = int(ref[1:].split("+")[0])
        p = prompts[h]
        imgs = p["imgs"]
        if cmd in ("SGENI", "BGENI") and not p["has_imgs"]:
            emb_path = w[-2]
            imgs = hash_sve(emb_path, p["ids"]) or []
        reused, reply = run_prefill(slot, p["ids"], imgs, p["pins"], cvec=cvec)
        if cmd in ("SGEN", "SGENI"):
            print(f"RESUME {reused}", flush=True)
            print(f"REUSED {reused}", flush=True)
            for t in reply:
                print(f"T {t}", flush=True)
            print(f"DONE {len(reply)} {len(p['ids'])} 1.0 1.0 stop 0 0 {reused}", flush=True)
        else:
            slots[slot]["active"] = True
            print(f"RESUME {reused}", flush=True)
            print(f"REUSED {reused}", flush=True)
            print(f"T {reply[0]}", flush=True)
            print(f"DONE 1 {len(p['ids'])} 1.0 1.0 stop 0 0 {reused}", flush=True)
            print(f"BADM {slot} 1", flush=True)
            # Small decode pause so simultaneous requests overlap on distinct slots.
            def finish_slot(b=slot, rest=reply[1:]):
                time.sleep(0.08)
                print(f"BT {b} {' '.join(str(t) for t in rest)}", flush=True)
                slots[b]["active"] = False
                print(f"BDONE {b} {1 + len(rest)} stop 1.0 0 0", flush=True)
            threading.Thread(target=finish_slot, daemon=True).start()
'''


class _ByteTok:
    """Byte + special-tag tokenizer matching FAKE_PIN_ENGINE."""

    IMAGE_PAD = 260
    TAGS = {
        "<|im_start|>": 256, "<|im_end|>": 257, "<|vision_start|>": 258,
        "<|vision_end|>": 259, "<|image_pad|>": IMAGE_PAD, "<think>": 261, "</think>": 262,
        "<tool_call>": 263, "</tool_call>": 264,
    }
    REV = {v: k.encode("utf-8") for k, v in TAGS.items()}

    def encode(self, text: str, parse_special: bool = False, plain=(), cuts=()) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            if parse_special:
                hit = False
                for tag, tid in self.TAGS.items():
                    if text.startswith(tag, i):
                        out.append(tid)
                        i += len(tag)
                        hit = True
                        break
                if hit:
                    continue
            out.extend(text[i].encode("utf-8"))
            i += 1
        return out

    def decode(self, ids: list[int]) -> str:
        buf = bytearray()
        for t in ids:
            if t in self.REV:
                buf.extend(self.REV[t])
            else:
                buf.append(t)
        return buf.decode("utf-8", errors="replace")

    def token_bytes(self, i: int) -> bytes:
        return self.REV[i] if i in self.REV else bytes([i])

    def eos_ids(self):
        return {257}


class TestMultimodalPinSlotRouting(unittest.TestCase):
    """Regression tests for multimodal B1 slot-stealing with cache_prefix pins (sequential & simultaneous)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tdir = Path(self.tmp.name)
        script = self.tdir / "fake_pin_engine.py"
        script.write_text(FAKE_PIN_ENGINE, encoding="utf-8")
        self.log = self.tdir / "runs.jsonl"
        real = subprocess.Popen
        with mock.patch.object(
            subprocess, "Popen",
            lambda cmd, **kw: real([sys.executable, str(script), str(_ByteTok.IMAGE_PAD), str(self.log)], **kw),
        ):
            self.engine = ProcessEngine("basalt", ["--max-running", "12"])
        self.tok = _ByteTok()
        self.vision = _FakeVision(self.tdir, img_tokens=64)
        self.svc = Service(self.engine, self.tok, Qwen4Template(), dialect=Qwen4(),
                           vision=self.vision, model_name="qwen4")
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.engine.unload()
        self.tmp.cleanup()

    def _chat(self, messages: list[dict], cache_prefix=None, extra: dict | None = None) -> dict:
        body = {
            "model": "qwen4",
            "messages": messages,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if cache_prefix is not None:
            body["cache_prefix"] = cache_prefix
        if extra:
            body.update(extra)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        conn.close()
        self.assertEqual(resp.status, 200, raw)
        return json.loads(raw)

    def _metrics(self) -> dict:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        conn.close()
        self.assertEqual(resp.status, 200, raw)
        return json.loads(raw)

    def _runs(self) -> list[dict]:
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _sys_prompt(self) -> str:
        return "SYSTEM_RULES_" + ("x" * 1850)

    def _long_a_text(self) -> str:
        return "CONVERSATION_A_" + ("a" * 7000)

    def _assert_scenario(self, a_has_image: bool, simultaneous: bool):
        sys_msg = {"role": "system", "content": self._sys_prompt()}
        img_a = "data:image/png;base64," + base64.b64encode(b"IMAGE_A_PIXELS").decode()
        img_b = "data:image/png;base64," + base64.b64encode(b"IMAGE_B_PIXELS").decode()
        pin = [{"messages": 1}]

        # A1 (~9K tokens)
        if a_has_image:
            u1_a = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_a}},
                                                {"type": "text", "text": self._long_a_text()}]}
        else:
            u1_a = {"role": "user", "content": self._long_a_text()}
        r_a1 = self._chat([sys_msg, u1_a], cache_prefix=pin)
        reply_a1 = r_a1["choices"][0]["message"]["content"]

        # A2 (hits ~99-100% on A's slot)
        msgs_a2 = [sys_msg, u1_a, {"role": "assistant", "content": reply_a1}, {"role": "user", "content": "Turn 2 A"}]
        r_a2 = self._chat(msgs_a2, cache_prefix=pin)
        reply_a2 = r_a2["choices"][0]["message"]["content"]
        a2_cached = r_a2["usage"]["prompt_tokens_details"]["cached_tokens"]
        self.assertGreater(a2_cached / r_a2["usage"]["prompt_tokens"], 0.95)

        # B1 (multimodal with DIFFERENT image of the SAME size right after system prompt) and A3
        msgs_b1 = [
            sys_msg,
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_b}},
                                         {"type": "text", "text": "Conversation B turn 1 question"}]},
        ]
        msgs_a3 = msgs_a2 + [{"role": "assistant", "content": reply_a2}, {"role": "user", "content": "Turn 3 A"}]

        if simultaneous:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fb = pool.submit(self._chat, msgs_b1, pin)
                fa = pool.submit(self._chat, msgs_a3, pin)
                r_b1, r_a3 = fb.result(), fa.result()
        else:
            r_b1 = self._chat(msgs_b1, cache_prefix=pin)
            r_a3 = self._chat(msgs_a3, cache_prefix=pin)

        runs = self._runs()
        self.assertEqual(len(runs), 4)
        a1_run, a2_run = runs[0], runs[1]
        self.assertEqual(a1_run["slot"], a2_run["slot"])
        slot_a = a1_run["slot"]

        # Identify B1 (short prompt ~2K) and A3 (long prompt ~9K) regardless of parallel completion order.
        tail = runs[2:]
        b1_run = min(tail, key=lambda r: r["prompt"])
        a3_run = max(tail, key=lambda r: r["prompt"])

        # B1 must land on a DIFFERENT slot from A and reuse the pinned system prefix (~1900 tokens).
        self.assertNotEqual(b1_run["slot"], slot_a)
        self.assertGreater(b1_run["reused"], 1800)
        self.assertEqual(r_b1["usage"]["prompt_tokens_details"]["cached_tokens"], b1_run["reused"])

        # A3 must remain on A's warm slot with ~99% cache reuse (NOT evicted down to the system prefix).
        self.assertEqual(a3_run["slot"], slot_a)
        self.assertGreater(a3_run["reused"] / a3_run["prompt"], 0.98)
        self.assertEqual(r_a3["usage"]["prompt_tokens_details"]["cached_tokens"], a3_run["reused"])

        # /metrics reports recent requests with prompt + reused counts matching the preserved cache.
        m = self._metrics()
        self.assertGreaterEqual(len(m["requests"]), 4)

    def test_sequential_text_a_multimodal_b1_preserves_a_slot(self):
        self._assert_scenario(a_has_image=False, simultaneous=False)

    def test_simultaneous_text_a_multimodal_b1_preserves_a_slot(self):
        self._assert_scenario(a_has_image=False, simultaneous=True)

    def test_sequential_multimodal_a_multimodal_b1_same_size_image_preserves_a_slot(self):
        self._assert_scenario(a_has_image=True, simultaneous=False)

    def test_simultaneous_multimodal_a_multimodal_b1_same_size_image_preserves_a_slot(self):
        self._assert_scenario(a_has_image=True, simultaneous=True)

    def test_cvec_zero_does_not_match_cvec_one_pin_or_steal_slot(self):
        sys_msg = {"role": "system", "content": self._sys_prompt()}
        pin = [{"messages": 1}]
        # Turn A1 with default cvec=1 creates a cvec=1 pin and warms slot A.
        r_a1 = self._chat([sys_msg, {"role": "user", "content": self._long_a_text()}], cache_prefix=pin)
        reply_a1 = r_a1["choices"][0]["message"]["content"]
        # Turn B1 with experimental_speed_projection=False (cvec=0) must NOT steal slot A or match the cvec=1 pin.
        r_b1 = self._chat([sys_msg, {"role": "user", "content": "cvec=0 turn"}], cache_prefix=pin,
                          extra={"experimental_speed_projection": False})
        # Turn A2 (cvec=1) still lands on A's warm slot with ~99% reuse.
        msgs_a2 = [sys_msg, {"role": "user", "content": self._long_a_text()},
                   {"role": "assistant", "content": reply_a1}, {"role": "user", "content": "Turn 2 A"}]
        r_a2 = self._chat(msgs_a2, cache_prefix=pin)

        runs = self._runs()
        self.assertEqual(len(runs), 3)
        self.assertNotEqual(runs[1]["slot"], runs[0]["slot"])
        self.assertFalse(runs[1]["cvec"])
        self.assertEqual(runs[1]["reused"], 0)
        self.assertEqual(r_b1["usage"]["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertEqual(runs[2]["slot"], runs[0]["slot"])
        self.assertGreater(runs[2]["reused"] / runs[2]["prompt"], 0.98)
        self.assertEqual(r_a2["usage"]["prompt_tokens_details"]["cached_tokens"], runs[2]["reused"])


class CachePrefixReviewFixesTest(unittest.TestCase):
    """Regression tests for review findings 2, 3, 5, 14, and 15."""

    def test_max_pins_per_request_cap(self):
        msgs = [{"role": "user", "content": "hello world"}]
        ok_list = [{"tokens": i + 1} for i in range(MAX_PINS_PER_REQUEST)]
        self.assertEqual(len(checked_cache_prefix({"cache_prefix": ok_list}, msgs)), MAX_PINS_PER_REQUEST)
        too_many = [{"tokens": i + 1} for i in range(MAX_PINS_PER_REQUEST + 1)]
        with self.assertRaisesRegex(ValueError, "at most"):
            checked_cache_prefix({"cache_prefix": too_many}, msgs)

    def test_video_splicing_shifts_pin_chars(self):
        tok = _WordTok()
        eng = _RecordingEngine(tok)
        eng.max_context = 4096
        with tempfile.TemporaryDirectory() as td:
            class _VideoVision(_FakeVision):
                def video_state(self):
                    return "on ffmpeg"

                def read_video(self, src, access):
                    return b"FAKEVIDEO"

                def encode_media(self, jobs):
                    p = self.dir / "vid.emb"
                    p.write_bytes(b"EVS1")
                    res = types.SimpleNamespace(times=[0.0, 2.0], rows=4)
                    return str(p), [res]

            vis = _VideoVision(Path(td), img_tokens=4)
            svc = Service(eng, tok, Qwen4Template(), dialect=Qwen4(), vision=vis)
            msgs, _, _ = openai_to_messages({"messages": [
                {"role": "system", "content": "System instructions."},
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,QUFB"}},
                        {"type": "text", "text": "What happens in the video?"},
                    ],
                },
                {"role": "assistant", "content": "A dog jumps."},
                {"role": "user", "content": "Describe frame 2."},
            ]})
            pins: list[int] = []
            ids, _, _ = svc.prepare(
                msgs, None, {"enable_thinking": False}, max_new=16,
                cache_prefix=[{"messages": 1}, {"messages": 2}, {"messages": 3}], out_pins=pins,
            )
            self.assertEqual(len(pins), 3)
            # Pin after message 2 must sit past the spliced video timestamps and user question, before assistant reply.
            prefix2 = tok.decode(ids[:pins[1]])
            self.assertIn("What happens in the video?", prefix2)
            self.assertNotIn("A dog jumps.", prefix2)
            # Pin after message 3 includes assistant reply and excludes the final user turn.
            prefix3 = tok.decode(ids[:pins[2]])
            self.assertIn("A dog jumps.", prefix3)
            self.assertNotIn("Describe frame 2.", prefix3)

    def test_process_engine_preserves_pins_when_resolving_prompt_text(self):
        tok = _WordTok()
        svc = Service(_RecordingEngine(tok), tok, Qwen4Template(), dialect=Qwen4())
        msgs = [
            {"role": "system", "content": "Shared system prefix."},
            {"role": "user", "content": "Hello there."},
        ]
        prompt_str, plain, cuts = svc.render_text(msgs, None, {"enable_thinking": False})
        pin_chars, _ = svc.resolve_cache_prefix(msgs, None, {"enable_thinking": False}, prompt_str, [{"messages": 1}])
        pt = PromptText(tok, prompt_str, plain, cuts=cuts, pin_chars=pin_chars)

        pe = object.__new__(ProcessEngine)
        pe.info = {"text_prompt": 0}
        pe.batch = 0
        pe.max_context = 4096
        pe.silence_s = 0
        pe.can_stop = False
        pe.last = None
        pe.progress = None
        pe.prefill_tok_s_mean = None
        pe.alive = lambda: True
        pe._reset_read = lambda: None
        pe.lines = queue.Queue()
        pe.lines.put("T 1")
        pe.lines.put("DONE 1 10 1.0 1.0 stop 0 0 0")
        written = io.StringIO()
        pe.proc = types.SimpleNamespace(stdin=written)

        out = list(pe._generate_once(pt, 8, {}, threading.Event(), None, None, None, False))
        self.assertEqual(out, [1])
        sent = written.getvalue()
        self.assertTrue(sent.startswith("GEN "))
        self.assertIn(f" pin={pt.resolved_pins()[0]} ", sent)

        # Out-of-range token pin raises ValueError (HTTP 400) when resolving PromptText to ids.
        bad_pt = PromptText(tok, prompt_str, plain, cuts=cuts, pin_tokens=[99999])
        with self.assertRaisesRegex(ValueError, "cache_prefix.tokens"):
            list(pe._generate_once(bad_pt, 8, {}, threading.Event(), None, None, None, False))

    def test_service_run_forced_call_with_grammar_preserves_pins(self):
        tok = _WordTok()
        eng = _RecordingEngine(tok)
        eng.max_context = 4096
        svc = Service(eng, tok, ChatTemplate(SIMPLE_TEMPLATE))
        msgs = [
            {"role": "system", "content": "Shared tools system."},
            {"role": "user", "content": "Call foo."},
        ]
        tools = [{"name": "foo", "description": "d", "parameters": {"type": "object", "properties": {}}}]
        prompt, thinking, max_new = svc.prepare(
            msgs, tools, {"enable_thinking": False}, max_new=16,
            force="<tool_call>\n<function=foo>", cache_prefix=[{"messages": 1}],
        )
        self.assertIsInstance(prompt, PromptText)
        sampling = {"_grammar": {"kind": "json"}}
        events = list(svc.run(prompt, thinking, tools, max_new, sampling, threading.Event(),
                              force="<tool_call>\n<function=foo>"))
        self.assertTrue(events)
        self.assertEqual(len(eng.seen), 1)
        sent_ids, sent_sampling = eng.seen[0]
        self.assertIsInstance(sent_ids, list)
        self.assertEqual(sent_sampling.get(PINS_KEY), prompt.resolved_pins())

    def test_message_index_maps_across_reordered_tool_results(self):
        req = {
            "messages": [
                {"role": "user", "content": "Run two tools."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "call_a", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                        {"id": "call_b", "type": "function", "function": {"name": "b", "arguments": "{}"}},
                    ],
                },
                # Client sends call_b first (index 2), call_a second (index 3); normalization swaps them.
                {"role": "tool", "tool_call_id": "call_b", "content": "LONG_RESULT_FOR_B_0123456789"},
                {"role": "tool", "tool_call_id": "call_a", "content": "SHORT_A"},
            ],
            "cache_prefix": {"message": 2, "chars": 15},
        }
        index_map: list[int] = []
        messages, _, _ = openai_to_messages(req, index_map=index_map)
        # Client index 2 (call_b) moved to normalized index 3; client index 3 (call_a) moved to normalized index 2.
        self.assertEqual(index_map, [0, 1, 3, 2])
        self.assertEqual(messages[3]["content"], "LONG_RESULT_FOR_B_0123456789")
        specs = checked_cache_prefix(req, messages, index_map=index_map)
        self.assertEqual(specs, [{"message": 3, "chars": 15}])

        # Chars past client index 3 ("SHORT_A", len 7) must fail citing client message 3.
        bad_req = {**req, "cache_prefix": {"message": 3, "chars": 15}}
        with self.assertRaisesRegex(ValueError, "message 3"):
            checked_cache_prefix(bad_req, messages, index_map=index_map)

    def test_batch_message_char_sentinels_single_render(self):
        tok = _WordTok()
        svc = Service(_RecordingEngine(tok), tok, Qwen4Template(), dialect=Qwen4())
        msgs = [
            {"role": "system", "content": "ALPHA_BLOCK_1111 BETA_BLOCK_2222"},
            {"role": "user", "content": "GAMMA_BLOCK_3333 DELTA_BLOCK_4444"},
        ]
        full_text, _, _ = svc.render_text(msgs, None, {"enable_thinking": False})
        specs = [
            {"message": 0, "chars": len("ALPHA_BLOCK_1111")},
            {"message": 0, "chars": len("ALPHA_BLOCK_1111 BETA_BLOCK_2222")},
            {"message": 1, "chars": len("GAMMA_BLOCK_3333")},
            {"message": 1, "chars": len("GAMMA_BLOCK_3333")},  # duplicate
        ]
        render_calls = 0
        orig_render = svc.render_text

        def counted_render(*args, **kwargs):
            nonlocal render_calls
            render_calls += 1
            return orig_render(*args, **kwargs)

        svc.render_text = counted_render
        pin_chars, pin_tokens = svc.resolve_cache_prefix(msgs, None, {"enable_thinking": False}, full_text, specs)
        self.assertEqual(render_calls, 1)
        self.assertEqual(pin_tokens, [])
        self.assertEqual(len(pin_chars), 3)
        self.assertTrue(full_text[:pin_chars[0]].endswith("ALPHA_BLOCK_1111"))
        self.assertTrue(full_text[:pin_chars[1]].endswith("BETA_BLOCK_2222"))
        self.assertTrue(full_text[:pin_chars[2]].endswith("GAMMA_BLOCK_3333"))


if __name__ == "__main__":
    unittest.main()
