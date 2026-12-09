"""Wire format tests for PROMPT / PROMPTI media identity (emb=) and steering mode (cvec=)."""
from __future__ import annotations

import io
import queue
import threading
import unittest
from pathlib import Path

from serve.engine.process import ProcessEngine
from serve.engine.vision import MediaManifest
from serve.prompt import PromptText


class _FakeProc:
    def __init__(self) -> None:
        self.stdin = io.StringIO()

    def poll(self):
        return None


def _engine_for_hold() -> tuple[ProcessEngine, _FakeProc]:
    e = ProcessEngine("missing-executable", [], lazy=True)
    proc = _FakeProc()
    e.proc = proc
    e.ended = False
    e.gen = 1
    e.silence_s = 5.0
    e.prompt_lock = threading.Lock()
    e.wlock = threading.Lock()
    e.prompt_q = queue.Queue()
    return e, proc


class HoldPromptWireFormat(unittest.TestCase):
    def test_prompti_includes_emb_path_for_evs1_and_manifest(self):
        e, proc = _engine_for_hold()
        e.prompt_q.put("PROMPT 1 3\n")
        handle, n = e._hold_prompt([10, 20, 30], Path("/tmp/req-1.sve"))
        self.assertEqual((handle, n), (1, 3))
        self.assertEqual(proc.stdin.getvalue(), "PROMPTI img emb=/tmp/req-1.sve 10,20,30\n")

        manifest = MediaManifest(Path("/tmp/req-2.svm"), [b"blob"], lambda: None)
        proc.stdin = io.StringIO()
        e.prompt_q.put("PROMPT 2 3\n")
        handle, n = e._hold_prompt([10, 20, 30], manifest)
        self.assertEqual((handle, n), (2, 3))
        self.assertEqual(proc.stdin.getvalue(), "PROMPTI img emb=/tmp/req-2.svm 10,20,30\n")

    def test_prompti_omits_emb_when_path_contains_spaces(self):
        e, proc = _engine_for_hold()
        e.prompt_q.put("PROMPT 1 2\n")
        e._hold_prompt([1, 2], Path("/tmp/dir with spaces/req.sve"))
        self.assertEqual(proc.stdin.getvalue(), "PROMPTI img 1,2\n")

    def test_prompti_without_embeddings_omits_img_and_emb(self):
        e, proc = _engine_for_hold()
        e.prompt_q.put("PROMPT 1 2\n")
        e._hold_prompt([1, 2], None)
        self.assertEqual(proc.stdin.getvalue(), "PROMPTI 1,2\n")

    def test_prompti_and_prompt_forward_cvec_when_specified(self):
        e, proc = _engine_for_hold()
        e.prompt_q.put("PROMPT 1 2\n")
        e._hold_prompt([1, 2], Path("/tmp/a.sve"), cvec=" cvec=0")
        self.assertEqual(proc.stdin.getvalue(), "PROMPTI img emb=/tmp/a.sve cvec=0 1,2\n")

        proc.stdin = io.StringIO()
        e.prompt_q.put("PROMPT 2 5\n")
        pt = PromptText(None, "hello")
        e._hold_prompt(pt, None, cvec=" cvec=0")
        self.assertEqual(proc.stdin.getvalue(), "PROMPT 5 cvec=0\nhello")

        proc.stdin = io.StringIO()
        e.prompt_q.put("PROMPT 3 5\n")
        e._hold_prompt(pt, None)
        self.assertEqual(proc.stdin.getvalue(), "PROMPT 5\nhello")


if __name__ == "__main__":
    unittest.main()
