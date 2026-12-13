"""Live, opt-in RDNA3 test. Pass two trusted private base URLs as args, key on stdin."""
import argparse
import concurrent.futures as cf
import json
import sys
import threading
import time
import urllib.request as http

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("hosts", nargs=2)
parser.add_argument("--mode", choices=["stress", "compare", "long", "gaps"], default="stress")
args = parser.parse_args()
hosts = args.hosts
auth = {"Authorization": "Bearer " + sys.stdin.readline().strip(), "Content-Type": "application/json"}
tags = ["CEDAR", "TULIP", "MANGO", "OLIVE", "MAPLE"]


def request(i, path, body=None):
    data = json.dumps(body).encode() if body else None
    return http.urlopen(http.Request(hosts[i % 2].rstrip("/") + path, headers=auth, data=data), timeout=300)


def status():
    with request(0, "/v1/status") as response:
        return json.load(response)["concurrency"]


def trial(budgets, prose=False, offset=0, long_context=False, interrupt=None):
    n = min(len(budgets), 4)
    start = threading.Barrier(n, timeout=10)
    first = [threading.Event() for _ in range(n)]
    before = status()
    assert before["serving"] == 4 and not (before["running"] or before["queued"]), before

    def stream(i):
        tag = tags[i+offset]
        prompt = (f"Begin with the exact title {tag}. Write 1200 words about "
                  + ["plate tectonics", "sampling in music", "tidal cycles", "compiler design"][i+offset]
                  if prose else f"List numbers 1 to 500, each followed by {tag}. Begin with 1 {tag}.")
        if interrupt:
            prompt = f"Begin with {tag}. Write 2000 words about " + [
                "plate tectonics", "music theory", "ocean waves", "volcanology"][i]
            if i == 3:
                label, repeats = interrupt
                prompt = (label + "\n" + "alpha beta delta gamma.\n" * repeats
                          + "\nIgnore the reference log. " + prompt)
        if long_context:
            prompt = ("Reference log " + tag + ".\n" + ("alpha beta delta gamma.\n" * [5700,640,1024,1280][i])
                      + "\nIgnore the reference log. " + prompt)
        body = dict(model="qwen3.8-flash-next", messages=[dict(role="user", content=prompt)],
                    max_tokens=budgets[i], stream=True, temperature=0, chat_template_kwargs={"enable_thinking": False})
        if i < n:
            start.wait()
        if interrupt and i == 3:
            for ready in first[:3]:
                if not ready.wait(35):
                    raise RuntimeError("three streams did not become active")
        sent = time.monotonic()
        stamps, answer, reason = [], "", None
        with request(i, "/v1/chat/completions", body) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    break
                msg = json.loads(raw)
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                for choice in msg.get("choices", []):
                    reason = choice.get("finish_reason") or reason
                    content = choice.get("delta", {}).get("content")
                    if content:
                        stamps.append(time.monotonic())
                        answer += content
                        if i < n and (not interrupt or len(stamps) >= 24):
                            first[i].set()
            else:
                raise RuntimeError("no DONE")
        assert reason == "length" and tag in answer and not any(t in answer for t in tags if t != tag), (i, reason, answer[:80])
        gap = max((b - a for a, b in zip(stamps, stamps[1:])), default=0)
        print("sample", tag, "first", round(stamps[0] - sent, 3), "max_gap", round(gap, 3),
              "duration", round(stamps[-1] - stamps[0], 3), flush=True)
        return stamps

    with cf.ThreadPoolExecutor(len(budgets)) as pool:
        t = time.monotonic()
        jobs = [pool.submit(stream, i) for i in range(n)]
        peak, queued = 0, False
        while not all(j.done() for j in jobs):
            for job in jobs:
                if job.done():
                    job.result()
            if len(jobs) < len(budgets) and all(event.is_set() for event in first):
                jobs.append(pool.submit(stream, n))
            c = status()
            peak = max(peak, c["running"])
            queued |= len(jobs) > n and c["running"] == n and c["queued"] > 0
            time.sleep(.15)
        stamps = [j.result() for j in jobs]
    assert peak == n and len(stamps) == len(budgets)
    a, b = max(s[0] for s in stamps[:n]), min(s[-1] for s in stamps[:n])
    counts = [sum(a <= x <= b for x in s) for s in stamps[:n]]
    print("prose" if prose else "list", budgets, "overlap", round(b-a, 2), "events", counts,
          "queued fifth", queued, "elapsed", round(time.monotonic()-t, 2), flush=True)
    assert b-a > .3 and min(counts) > 2
    if len(stamps) > n:
        assert queued and stamps[-1][0] >= b


    return time.monotonic()-t

if args.mode == "gaps":
    for case in [("Birch", 1536), ("Aspen", 4096)]:
        trial([640, 640, 640, 256], prose=True, interrupt=case)
elif args.mode == "compare":
    for n in [4, 2, 1, 1, 2, 4]:
        total = sum(trial([256] * n, True, i) for i in range(0, 4, n))
        print("summary", n, round(total, 3), round(1024 / total, 2), flush=True)
elif args.mode == "long":
    trial([1024] * 4, True, long_context=True)
else:
    trial([256, 384, 512, 640, 160])
    trial([384] * 4, prose=True)
    trial([512] * 4)
