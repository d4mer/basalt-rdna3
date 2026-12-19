"""Authenticated loopback checks with a scripted pipe worker, never model inference."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from serve.server import tokenizer_of


class GGUFServerPipeTest(unittest.TestCase):
    def test_both_model_profiles_over_authenticated_http(self):
        root = os.environ.get("BASALT_MODEL_DEV_ROOT")
        if not root:
            self.skipTest("set BASALT_MODEL_DEV_ROOT to the staged GGUF directory")
        root = Path(root)
        models = [
            ("muse", root / "muse-glimmer/Muse-Glimmer-1.5-30B-Q8_0.gguf", root / "muse-glimmer/tokenizer",
             " to=user<|message|>Hello<|eot|>"),
            ("nemo", root / "nemochonk/UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf",
             root / "nemochonk/tokenizer", "[THINK]private[/THINK]Hello</s>"),
        ]
        for alias, model, tokenizer, reply in models:
            with self.subTest(model=alias), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                files = {p.name: p.read_bytes() for p in tokenizer.iterdir() if p.is_file()}
                ids = tokenizer_of(files).encode(reply, parse_special=True)
                worker = tmp / "worker"
                worker.write_text(f'''#!{sys.executable}\nimport sys\nprint("READY 4096", flush=True)\nfor line in sys.stdin:\n if line.strip() == "QUIT": break\n if line.startswith("GEN "):\n  for token in {ids!r}: print("T", token, flush=True)\n  print("DONE {len(ids)} 1 1 1 stop", flush=True)\n''')
                worker.chmod(0o755)
                profile = tmp / "profile.json"
                profile.write_text(json.dumps({"backend": "gguf", "weights": str(model), "tokenizer": str(tokenizer),
                                               "args": ["--max-context", "4096", "--gpu-layers", "0"]}))
                key = "pipe-test-key"
                keyfile = tmp / "key"
                keyfile.write_text(key)
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                base = f"http://127.0.0.1:{port}"
                proc = subprocess.Popen([sys.executable, "-m", "serve.server", "--rdna3", "--model", str(profile),
                                         "--alias", alias, "--engine-bin", str(worker), "--host", "127.0.0.1",
                                         "--port", str(port), "--api-key-file", str(keyfile), "--no-grammar"],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    for _ in range(300):
                        if proc.poll() is not None:
                            self.fail(f"server exited with {proc.returncode}")
                        try:
                            with urlopen(base + "/", timeout=1) as r:
                                if r.status == 200:
                                    break
                        except (URLError, TimeoutError):
                            time.sleep(.1)
                    else:
                        self.fail("server did not start")
                    with self.assertRaises(HTTPError) as err:
                        urlopen(base + "/v1/models")
                    self.assertEqual(err.exception.code, 401)
                    err.exception.close()
                    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
                    body = {"model": alias, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 30}
                    req = Request(base + "/v1/chat/completions", json.dumps(body).encode(), headers)
                    with urlopen(req, timeout=30) as r:
                        result = json.load(r)
                    self.assertEqual(result["choices"][0]["message"]["content"], "Hello")
                    self.assertEqual(result["choices"][0]["finish_reason"], "stop")
                    body["response_format"] = {"type": "json_object"}
                    req = Request(base + "/v1/chat/completions", json.dumps(body).encode(), headers)
                    with self.assertRaises(HTTPError) as err:
                        urlopen(req, timeout=30)
                    self.assertEqual(err.exception.code, 400)
                    err.exception.close()
                    body["response_format"] = {"type": "json_schema", "json_schema": {
                        "name": "x", "strict": True, "schema": {"type": "object"}}}
                    req = Request(base + "/v1/chat/completions", json.dumps(body).encode(), headers)
                    with self.assertRaises(HTTPError) as err:
                        urlopen(req, timeout=30)
                    self.assertEqual(err.exception.code, 400)
                    err.exception.close()
                    del body["response_format"]
                    body["tools"] = [{"type": "function", "function": {"name": "f", "strict": True,
                                      "parameters": {"type": "object", "properties": {}}}}]
                    req = Request(base + "/v1/chat/completions", json.dumps(body).encode(), headers)
                    with self.assertRaises(HTTPError) as err:
                        urlopen(req, timeout=30)
                    self.assertEqual(err.exception.code, 400)
                    err.exception.close()
                finally:
                    proc.terminate()
                    proc.wait(timeout=20)


if __name__ == "__main__":
    unittest.main()
