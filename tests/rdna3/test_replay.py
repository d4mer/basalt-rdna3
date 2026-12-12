"""Resumable web chat: exercise a real producer against a broken subscriber."""
import io
import threading
import time
import unittest
from unittest.mock import patch

from serve import replay

KEY = "a" * 32
A = b'data: {"text":"one"}\n\n'
B = b'data: {"text":"two"}\n\n'


class Client:
    def __init__(self):
        self.wfile = io.BytesIO()
        self.started = []
        self.ready = threading.Event()

    def _sse(self):
        pass

    def _json(self, code, body):
        return code

    def _post_body(self, path, _, req):
        self.started.append(self.cancel)
        self.wfile.write(A)
        self.ready.wait(3)
        self.wfile.write(b": keep-alive\n\n")
        self.wfile.write(B + replay.DONE)


class Broken:
    def write(self, data):
        raise ConnectionResetError()


class Recovery(unittest.TestCase):
    def setUp(self):
        self.store = replay.ChatReplay()
        self.client = Client()
        self.client.wfile = Broken()
        self.addCleanup(self.client.ready.set)

    def send(self, action, cursor=0, client=None, key=KEY):
        return self.store.handle(client or self.client, {"stream": True},
                                 dict(id=key, action=action, cursor=cursor))

    def test_disconnect_resume_finished(self):
        self.send("start")
        self.assertFalse(self.client.started[0].is_set())
        self.assertEqual(self.send("resume", key="f"*32), 410)
        self.assertEqual(self.send("resume", cursor=1000), 410)
        self.client.ready.set()
        other = Client()
        self.send("resume", 1, other)
        self.assertEqual(other.wfile.getvalue(), B + replay.DONE)
        same = Client()
        self.send("start", client=same)
        self.assertEqual(same.wfile.getvalue(), A + B + replay.DONE)
        self.assertFalse(same.started)

    def test_cancel(self):
        self.send("start")
        self.assertEqual(self.send("cancel"), 200)
        self.assertTrue(self.client.started[0].is_set())
        self.assertEqual(self.send("resume"), 410)

    def test_expiry(self):
        self.send("start")
        self.store.jobs[KEY].deadline = time.monotonic() - 1
        self.assertTrue(self.client.started[0].wait(3))
        self.assertEqual(self.send("resume"), 410)

    def test_bounded(self):
        job = replay.Replay()
        with patch.object(replay, "MAX_BYTES", len(B + replay.DONE)):
            job.write(A + B + replay.DONE)
        self.assertEqual(job.subscribe(Client(), 0), 410)
        c = Client()
        job.subscribe(c, 1)
        self.assertEqual(c.wfile.getvalue(), B + replay.DONE)
