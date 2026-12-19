"""Exercise the worker process against a deterministic fake llama library, not a model."""
import os
import select
import subprocess
import sys
import time


def read_line(proc, timeout=5):
    end = time.monotonic() + timeout
    result = bytearray()
    while True:
        left = end - time.monotonic()
        if left <= 0 or not select.select([proc.stdout], [], [], left)[0]:
            raise RuntimeError("worker stopped responding")
        ch = os.read(proc.stdout.fileno(), 1)
        if not ch:
            raise RuntimeError("worker exited")
        if ch == b"\n":
            return result.decode()
        result.extend(ch)


def send(proc, text):
    proc.stdin.write((text + "\n").encode())
    proc.stdin.flush()


def main(executable):
    p = subprocess.Popen([executable, "--model", "fake", "--max-context", "4096", "--gpu-layers", "0"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    try:
        assert read_line(p) == "READY 4096 stop"
        send(p, "GEN 8 1,3")
        assert read_line(p).startswith("PP 2 2 ")
        assert read_line(p) == "T 7"
        assert read_line(p) == "T 2"  # end-of-generation must reach the server
        assert read_line(p).split()[1:3] == ["2", "2"]
        send(p, 'GEN 8 grammar={} 1,3')
        assert read_line(p).startswith("ERR ")
        send(p, "GEN 200 9")
        assert read_line(p).startswith("PP 1 1 ")
        assert read_line(p) == "T 7"
        send(p, "STOP")
        for _ in range(10):
            line = read_line(p)
            if line.startswith("DONE "):
                assert line.endswith(" stop"), line
                break
        else:
            raise AssertionError("STOP was not honored")
        send(p, "QUIT")
        assert p.wait(timeout=5) == 0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=5)


def speculative(executable):
    p = subprocess.Popen([executable, "--model", "fake", "--lookup-draft", "4"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    try:
        assert read_line(p) == "READY 4096 stop"
        send(p, "GEN 12 temperature=0.7 seed=42 reply=3 9,7,7,7,7,7,7,7")
        assert read_line(p).startswith("PP 8 8 ")
        tokens = []
        while True:
            line = read_line(p)
            if line.startswith("T "):
                tokens.append(int(line.split()[1]))
            elif line.startswith("DONE "):
                break
            else:
                raise AssertionError(line)
        assert tokens == [7] * 12, tokens
        send(p, "QUIT")
        assert p.wait(timeout=5) == 0
        stats = p.stderr.read().decode()
        assert "lookup proposed=" in stats and "accepted=0" not in stats, stats
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=5)


def tokens_until_done(p):
    tokens = []
    while True:
        line = read_line(p)
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        elif line.startswith("DONE "):
            return tokens, line
        else:
            raise AssertionError(line)


def dflash(executable):
    # full acceptance: the fake sampler agrees with every drafted token
    p = subprocess.Popen([executable, "--model", "fake", "--draft-model", "dflash.gguf", "--spec-draft-n-max", "3"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    try:
        assert read_line(p) == "READY 4096 stop"
        send(p, "GEN 10 9,7")
        assert read_line(p).startswith("PP 2 2 ")
        tokens, done = tokens_until_done(p)
        assert tokens == [7] * 10, tokens
        assert done.split()[1] == "10" and done.endswith("length"), done
        send(p, "QUIT")
        assert p.wait(timeout=5) == 0
        stats = p.stderr.read().decode()
        assert "spec proposed=7 accepted=7" in stats, stats
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=5)

    # partial acceptance: a mismatched draft token ends the batch and an
    # end-of-turn token in the accepted run stops generation
    p = subprocess.Popen([executable, "--model", "fake", "--draft-model", "dflash.gguf", "--spec-draft-n-max", "3"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    try:
        assert read_line(p) == "READY 4096 stop"
        send(p, "GEN 10 5,6,7")
        assert read_line(p).startswith("PP 3 3 ")
        tokens, done = tokens_until_done(p)
        assert tokens == [7, 2], tokens
        assert done.endswith(" stop"), done
        send(p, "QUIT")
        assert p.wait(timeout=5) == 0
        stats = p.stderr.read().decode()
        assert "spec proposed=3 accepted=1" in stats, stats
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=5)

    # refusal paths: unusable draft model, and lookup+draft combination
    p = subprocess.Popen([executable, "--model", "fake", "--draft-model", "missing.gguf"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    assert p.wait(timeout=5) == 1
    assert b"speculative decoding unavailable" in p.stderr.read()
    p = subprocess.Popen([executable, "--model", "fake", "--draft-model", "d", "--lookup-draft", "4"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    assert p.wait(timeout=5) == 2
    assert b"cannot be combined" in p.stderr.read()


if __name__ == "__main__":
    main(sys.argv[1])
    speculative(sys.argv[1])
    dflash(sys.argv[1])
