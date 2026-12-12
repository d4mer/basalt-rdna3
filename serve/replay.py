"""Short-lived, process-local SSE replay for the web chat. Not a prompt retry."""
from __future__ import annotations

import copy
import re
import threading
import time

from serve.engine.process import WakeEvent

GRACE = 120
MAX_STREAMS = 8
MAX_BYTES = 8 << 20
MAX_FRAMES = 32768
DONE = b"data: [DONE]\n\n"
FAILED = b'data: {"error":{"message":"Chat stream interrupted on server"}}\n\n'
GAP = b'data: {"error":{"message":"Chat replay window exceeded"}}\n\n'


class Replay:
    """One producer, one current subscriber. Each cursor counts complete data events."""
    def __init__(self):
        self.cv = threading.Condition()
        self.cancel = WakeEvent()
        self.frames = {}
        self.first = self.end = self.size = self.reader = 0
        self.finished = False
        self.deadline = time.monotonic() + GRACE

    def write(self, data):
        with self.cv:
            for frame in data.split(b"\n\n"):
                if not frame.startswith(b"data:"):
                    continue
                frame += b"\n\n"
                self.frames[self.end] = frame
                self.size += len(frame)
                self.end += 1
                while self.size > MAX_BYTES or len(self.frames) > MAX_FRAMES:
                    self.size -= len(self.frames.pop(self.first))
                    self.first += 1
            self.cv.notify_all()
        return len(data)

    def flush(self):
        pass

    def produce(self, producer, req):
        try:
            producer._post_body("/v1/chat/completions", None, req)
        finally:
            with self.cv:
                if self.frames.get(self.end - 1) != DONE:
                    self.write(FAILED + DONE)
                self.finished = True
                self.cv.notify_all()

    def subscribe(self, handler, cursor):
        with self.cv:
            if not self.first <= cursor <= self.end:
                return handler._json(410, {"error": {"message": "Chat replay position unavailable"}})
            self.reader += 1
            ticket = self.reader
            self.deadline = time.monotonic() + GRACE
            self.cv.notify_all()
        try:
            handler._sse()
            while True:
                with self.cv:
                    if cursor == self.end and not self.finished:
                        self.cv.wait(4)
                    if ticket != self.reader or self.cancel.is_set():
                        return
                    if cursor < self.first:
                        data = GAP + DONE
                    elif cursor < self.end:
                        data = self.frames[cursor]
                        cursor += 1
                    elif self.finished:
                        return
                    else:
                        data = b": keep-alive\n\n"
                handler.wfile.write(data)
                handler.wfile.flush()
                if data.endswith(DONE):
                    return
                with self.cv:
                    self.deadline = time.monotonic() + GRACE
        except OSError:
            pass  # Only the subscriber left. A new POST can take its place.


class ChatReplay:
    def __init__(self):
        self.lock = threading.Lock()
        self.jobs = {}
        self.cleaning = False

    def _expire(self):
        while True:
            expired = []
            with self.lock:
                for key, job in list(self.jobs.items()):
                    with job.cv:
                        if job.deadline <= time.monotonic():
                            expired.append(self.jobs.pop(key))
                empty = not self.jobs
                if empty:
                    self.cleaning = False
            for job in expired:
                job.cancel.set()
                with job.cv:
                    job.cv.notify_all()
            if empty:
                return
            time.sleep(1)

    def handle(self, handler, req, control):
        if not isinstance(control, dict):
            raise ValueError("invalid replay control")
        key, action, cursor = control.get("id"), control.get("action"), control.get("cursor", 0)
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
            raise ValueError("invalid replay id")
        if type(cursor) is not int or cursor < 0 or action not in ("start", "resume", "cancel"):
            raise ValueError("invalid replay action or cursor")
        if action == "start" and (req.get("stream") is not True or cursor):
            raise ValueError("replay requires streaming from position zero")
        with self.lock:
            job = self.jobs.get(key)
            if action == "start" and job is None:
                if len(self.jobs) >= MAX_STREAMS:
                    for old, candidate in list(self.jobs.items()):
                        if candidate.finished:
                            del self.jobs[old]
                            break
                if len(self.jobs) < MAX_STREAMS:
                    job = self.jobs[key] = Replay()
                    # Keep admission, monitoring, model routing and cleanup on the
                    # producer thread. It never writes to the original connection.
                    producer = copy.copy(handler)
                    producer.wfile = job
                    producer.cancel = job.cancel
                    producer.sse_open = True
                    if not self.cleaning:
                        self.cleaning = True
                        threading.Thread(target=self._expire, daemon=True).start()
                    threading.Thread(target=job.produce, args=(producer, req), daemon=True).start()
            elif action == "cancel" and job:
                del self.jobs[key]
        if job is None:
            if action == "start":
                return handler._json(429, {"error": {"message": "Too many active chat streams"}})
            return handler._json(410, {"error": {"message": "Chat stream expired or unavailable"}})
        if action == "cancel":
            job.cancel.set()
            with job.cv:
                job.cv.notify_all()
            return handler._json(200, {"cancelled": True})
        return job.subscribe(handler, cursor)
