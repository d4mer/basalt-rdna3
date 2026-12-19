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


if __name__ == "__main__":
    main(sys.argv[1])
