"""The HIP runtime's dialect of the batch protocol: the ids ride on every GEN/BGEN line, no held prompts.

`serve/engine/rdna3.py` sets `prompt_handles = False`: the runtime never sees PROMPT/PMATCH/PFREE, and what a slot
already holds is its own business. The fake engine refuses a held prompt in this mode, so a request that tried to
hold one fails here instead of on a GPU."""
import threading
import time

from serve.tests.test_parallel import ParallelCase


class InlineSlots(ParallelCase):
    def start(self, slots, **kw):
        super().start(slots, inline=True, **kw)
        self.engine.prompt_handles = False        # what HipEngine carries

    def wait_free(self, seconds=20):
        deadline = time.monotonic() + seconds
        while any(self.engine.slot_busy) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(any(self.engine.slot_busy), self.engine.slot_busy)

    def test_four_requests_share_four_slots(self):
        self.start(4)
        out, err = {}, []

        def go(k):
            try:
                out[k] = self.chat(f"question {k} LONGREPLY", max_tokens=200)["choices"][0]["message"]["content"]
            except Exception as e:                # a held-prompt line the engine refused shows up here
                err.append(e)

        threads = [threading.Thread(target=go, args=(k,)) for k in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(err, [], err)
        self.assertEqual(len(out), 4, out)
        self.assertEqual(set(out.values()), {"ok, " + "la " * 15 + "done."}, out)
        admitted = [x.split() for x in self.log.read_text().splitlines() if x.startswith("BGEN")]
        self.assertEqual(len(admitted), 4, admitted)
        self.assertEqual(sorted(int(a[1]) for a in admitted), [0, 1, 2, 3], admitted)
        self.assertTrue(all(int(a[2]) > 0 for a in admitted), admitted)   # ids on the line, not a handle
        self.wait_free()

    def test_a_second_turn_rides_the_same_slot(self):
        """No PMATCH to point at the slot: the ids go again and the engine's own state decides what it re-reads."""
        self.start(2)
        first = self.chat("first turn LONGREPLY", max_tokens=200)["choices"][0]["message"]["content"]
        self.wait_free()
        again = {"model": "basalt", "reasoning_effort": "none", "max_tokens": 200,
                 "messages": [{"role": "user", "content": "first turn LONGREPLY"},
                              {"role": "assistant", "content": first},
                              {"role": "user", "content": "and again"}]}
        import json
        import urllib.request
        with urllib.request.urlopen(urllib.request.Request(f"{self.base}/v1/chat/completions",
                                                           json.dumps(again).encode(),
                                                           {"Content-Type": "application/json"}), timeout=60) as r:
            second = json.load(r)["choices"][0]["message"]["content"]
        self.assertEqual(second[:4], "ok, ", second)
        self.wait_free()
        lines = [x.split() for x in self.log.read_text().splitlines() if x.startswith(("GEN", "BGEN"))]
        self.assertEqual(len(lines), 2, lines)
        self.assertGreater(int(lines[1][2]), int(lines[0][2]), lines)   # the second line carries the whole conversation
