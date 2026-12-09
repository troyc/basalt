"""Explicit `cache_prefix` validation and boundary resolution for /v1/chat/completions."""
from __future__ import annotations

import copy
import uuid

from serve.frontend import TextParts

REQUEST_KEY = "cache_prefix"
PINS_KEY = "_cache_prefix_pins"       # resolved token offsets for the ID path (sampling dict)
MAX_PINS_PER_REQUEST = 16             # matches C++ basalt::core::kMaxPinsPerRequest

_VALID_KEY_SETS = (
    frozenset({"messages"}),
    frozenset({"tokens"}),
    frozenset({"message", "chars"}),
)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _message_text_len(msg: dict) -> int:
    """Character length of a normalized chat message's text content (matching splice_message_sentinel)."""
    content = msg.get("content")
    if content is None:
        return 0
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        total = 0
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("text", "input_text", None):
                text = part.get("text")
                if isinstance(text, str):
                    total += len(text)
            elif isinstance(part, str):
                total += len(part)
        return total
    return 0


def _validate_one(spec, messages: list[dict], label: str, index_map: list[int] | None = None) -> dict:
    if not isinstance(spec, dict) or not spec:
        raise ValueError(f"{label}: expected a non-empty object")
    keys = frozenset(spec.keys())
    if keys not in _VALID_KEY_SETS:
        allowed = '{"messages": K}, {"tokens": N}, or {"message": I, "chars": N}'
        raise ValueError(f"{label}: unsupported keys {sorted(keys)}; expected one of {allowed}")
    if keys == frozenset({"messages"}):
        k = spec["messages"]
        if not _is_int(k) or k < 1:
            raise ValueError(f"{label}.messages: expected an integer >= 1, not {k!r}")
        if k > len(messages):
            raise ValueError(f"{label}.messages ({k}) exceeds message count ({len(messages)})")
        return {"messages": k}
    if keys == frozenset({"tokens"}):
        n = spec["tokens"]
        if not _is_int(n) or n < 1:
            raise ValueError(f"{label}.tokens: expected an integer >= 1, not {n!r}")
        return {"tokens": n}
    idx, chars = spec["message"], spec["chars"]
    if not _is_int(idx) or idx < 0:
        raise ValueError(f"{label}.message: expected an integer >= 0, not {idx!r}")
    bound = len(index_map) if index_map is not None else len(messages)
    if idx >= bound:
        raise ValueError(f"{label}.message ({idx}) out of range for {bound} message(s)")
    norm_idx = index_map[idx] if index_map is not None else idx
    if not _is_int(chars) or chars < 1:
        raise ValueError(f"{label}.chars: expected an integer >= 1, not {chars!r}")
    text_len = _message_text_len(messages[norm_idx])
    if chars > text_len:
        raise ValueError(f"{label}.chars ({chars}) exceeds message {idx} text length ({text_len})")
    return {"message": norm_idx, "chars": chars}


def checked_cache_prefix(req: dict, messages: list[dict], index_map: list[int] | None = None) -> list[dict]:
    """Validate `req["cache_prefix"]` and return a normalized list of boundary specs (empty when absent).

    Raises ValueError (HTTP 400 before streaming) on malformed types, unknown/mixed keys, too many
    boundaries (at most MAX_PINS_PER_REQUEST), or out-of-range message/character bounds.
    When `index_map` is provided (client index -> normalized index after tool-result call-order sorting),
    `{"message": I, "chars": N}` is mapped to the corresponding normalized message; `{"messages": K}`
    counts messages in the normalized render order, and `chars` counts text length after document expansion.
    Token bounds are validated against the tokenized prompt length later.
    """
    raw = req.get(REQUEST_KEY)
    if raw is None:
        return []
    if isinstance(raw, dict):
        return [_validate_one(raw, messages, REQUEST_KEY, index_map)]
    if isinstance(raw, list):
        if not raw:
            raise ValueError(f"{REQUEST_KEY}: expected a non-empty list of boundary objects")
        if len(raw) > MAX_PINS_PER_REQUEST:
            raise ValueError(f"{REQUEST_KEY}: at most {MAX_PINS_PER_REQUEST} boundaries per request")
        return [_validate_one(item, messages, f"{REQUEST_KEY}[{i}]", index_map) for i, item in enumerate(raw)]
    raise ValueError(f"{REQUEST_KEY}: expected an object or a list of objects")


def token_boundaries(specs: list[dict]) -> list[int]:
    """The `{"tokens": N}` boundaries of checked specs, ascending: they count tokens of the prompt as sent, so they
    need no rendering and move with nothing."""
    return sorted({int(spec["tokens"]) for spec in specs if "tokens" in spec})


def common_prefix_len(a: str, b: str) -> int:
    """Length in characters of the longest common prefix of `a` and `b`."""
    lim = min(len(a), len(b))
    if lim == 0 or a[0] != b[0]:
        return 0
    if a[:lim] == b[:lim]:
        return lim
    lo, hi = 0, lim
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def make_sentinel(full_prompt: str) -> str:
    """Return a sentinel string guaranteed not to appear in `full_prompt`."""
    while True:
        tok = f"\ue000BASALT_PIN_{uuid.uuid4().hex}\ue001"
        if tok not in full_prompt:
            return tok


def splice_message_sentinel(messages: list[dict], index: int, chars: int, sentinel: str) -> list[dict]:
    """Return a shallow copy of `messages` with `sentinel` inserted at character offset `chars` of `messages[index]`."""
    out = list(messages)
    msg = copy.deepcopy(messages[index])
    content = msg.get("content")
    if isinstance(content, TextParts):
        # Preserve TextParts segment boundaries for segmented encoders
        parts, rem = list(content.parts), chars
        for i, p in enumerate(parts):
            if rem <= len(p):
                parts[i] = p[:rem] + sentinel + p[rem:]
                break
            rem -= len(p)
        msg["content"] = TextParts(parts)
    elif isinstance(content, str):
        msg["content"] = content[:chars] + sentinel + content[chars:]
    elif isinstance(content, list):
        rem = chars
        for i, part in enumerate(content):
            if isinstance(part, dict) and part.get("type") in ("text", "input_text", None):
                text = part.get("text")
                if isinstance(text, str):
                    if rem <= len(text):
                        part["text"] = text[:rem] + sentinel + text[rem:]
                        break
                    rem -= len(text)
            elif isinstance(part, str):
                if rem <= len(part):
                    content[i] = part[:rem] + sentinel + part[rem:]
                    break
                rem -= len(part)
    out[index] = msg
    return out


def pins_key(pins) -> str:
    """Format resolved token offsets for the engine's GEN/GENI/PROMPTI `pin=` parameter."""
    if not pins:
        return ""
    vals = sorted({int(p) for p in pins if int(p) > 0})
    return " pin=" + ",".join(str(v) for v in vals) if vals else ""
