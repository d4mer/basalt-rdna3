"""Loopback HTTP test. The child checks the pipe protocol; it is NOT inference."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from serve.engine.rdna3 import model_config


class TestServer(unittest.TestCase):
    def test_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = Path(tmp) / "model.json"
            args = "--pack pack --native first.gguf --max-context 4096 --tensor-parallel 2 --layer-split 24".split()
            (profile.parent / "first.gguf").touch()
            profile.write_text(json.dumps(dict(args=args)))
            self.assertEqual(model_config(profile, sys.executable, "example")["model_name"], "example")
            for more in (["--slots", "4"], ["--slots", "4", "--batch-mtp"]):   # batch slots: the ids ride on each line
                profile.write_text(json.dumps(dict(args=args + more)))
                config = model_config(profile, sys.executable, "example")
                self.assertNotIn("--tensor-parallel", config["args"])
                self.assertIn("--layer-split", config["args"])
                self.assertIn("--slots", config["args"])
            for bad in (dict(args=args, env={"LD_PRELOAD": "bad"}), dict(args=args + ["--batch", "9"]),
                        dict(args=args + ["--slots", "4", "--batch", "2"]), dict(args=args + ["--slots", "x"]),
                        dict(args=args + ["--batch-mtp"]), dict(args=args + ["--serve"]),
                        dict(args=args[:-1]), dict(args=args, exe="other"), dict(args=args+["--native", "other"])):
                profile.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    model_config(profile, sys.executable, None)

    @unittest.skipUnless(os.getenv("QWEN_PROFILE"), "pass a real profile for tokenizer and template checks")
    def test_protocol(self):
        self.check_protocol("QWEN_PROFILE", 9419)

    @unittest.skipUnless(os.getenv("MAYA_PROFILE"), "pass the local Maya-M profile")
    def test_maya_protocol(self):
        self.check_protocol("MAYA_PROFILE", 9703)

    def check_protocol(self, profile_var, hello):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Path(tmp) / "pipe"
            engine.write_text(f"""#!{sys.executable}
import sys
assert sys.argv[1] == "--serve"
print("READY 262144 stop hold holdb", flush=True)
for command in sys.stdin:
    if command.startswith("QUIT"):
        break
    if command.startswith("STOP"):
        continue
    assert command.startswith("GEN "), command.split()[0]
    n = len(command.split()[-1].split(","))
    print("T {hello}")
    print(f"DONE 1 {{n}} 1.0 2.0 length 0 0 0 0 0 0 0 0.0 {{n}} 0 chunk=1 experts_streamed=0", flush=True)
""")
            engine.chmod(0o700)
            profile = os.environ[profile_var]
            if profile_var == "MAYA_PROFILE":
                config = model_config(profile, None, "example")
                self.assertEqual(config["arch"], "glm5next")
                obj = json.loads(Path(profile).read_text())
                obj["maya_bin"] = str(engine)
                pos = obj["args"].index("--glm-pack") + 1
                obj["args"][pos] = str(Path(profile).resolve().parent / obj["args"][pos])
                profile = Path(tmp) / "maya.json"
                profile.write_text(json.dumps(obj))
                for flag in ("--slots", "--parallel", "--batch"):
                    profile.write_text(json.dumps(dict(obj, args=obj["args"] + [flag, "4"])))
                    with self.assertRaises(ValueError):
                        model_config(profile, None, None)
                profile.write_text(json.dumps(obj))
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            base = f"http://127.0.0.1:{port}"
            key = os.urandom(16).hex()
            keyfile = Path(tmp) / "key"
            keyfile.write_text(key)
            proc = subprocess.Popen([sys.executable, "-m", "serve.server", "--rdna3", "--model",
                                     str(profile), "--alias", "example", "--engine-bin", str(engine),
                                     "--host", "127.0.0.1", "--port", str(port), "--api-key-file", str(keyfile)])
            try:
                for _ in range(100):
                    self.assertIsNone(proc.poll())
                    try:
                        with urlopen(base, timeout=2) as r:
                            self.assertEqual(r.status, 200)
                        break
                    except URLError:
                        time.sleep(.1)
                with self.assertRaises(HTTPError) as err:
                    urlopen(base + "/v1/models")
                self.assertEqual(err.exception.code, 401)
                err.exception.close()
                for i in range(2):
                    body = dict(model="example", messages=[dict(role="user", content=f"Hi {i}")],
                                max_tokens=1, chat_template_kwargs={"enable_thinking": False})
                    req = Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                  {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
                    with urlopen(req, timeout=15) as r:
                        self.assertEqual(json.load(r)["choices"][0]["message"]["content"], "Hello")
            finally:
                proc.terminate()
                proc.wait(timeout=10)
