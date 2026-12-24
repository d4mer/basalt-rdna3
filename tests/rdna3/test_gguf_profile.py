import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

from serve.engine.rdna3 import model_config
from serve.service_load import ServiceLoad
from serve.server import ModelError, check_model


class GGUFProfileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "model.gguf").touch()
        tok = self.root / "tokenizer"
        tok.mkdir()
        (tok / "vocab.json").write_text(json.dumps({"a": 0, "b": 1}))
        (tok / "token_type.json").write_text(json.dumps([1, 3]))
        (tok / "merges.txt").write_text("a b")
        (tok / "tokenizer.json").write_text(json.dumps({"pre": "tekken-num3", "vocab_size": 2}))
        (tok / "chat_template.jinja").write_text("{{ messages }}")
        self.metadata = {"general.architecture": "nemochonk", "tokenizer.ggml.pre": "tekken-num3",
                         "tokenizer.ggml.tokens": ["a", "b"], "tokenizer.ggml.token_type": [1, 3],
                         "tokenizer.ggml.merges": ["a b"], "tokenizer.chat_template": "{{ messages }}"}
        self.profile = {"backend": "gguf", "weights": "model.gguf", "tokenizer": "tokenizer",
                        "args": ["--max-context", "4096", "--gpu-layers", "0"]}
        self.path = self.root / "profile.json"

    def config(self, vision="off"):
        self.path.write_text(json.dumps(self.profile))
        with patch("tools.gguf_reader.GGUFFile") as reader:
            reader.return_value.metadata = self.metadata
            return model_config(self.path, sys.executable, "test", vision=vision)

    def test_explicit_profile(self):
        cfg = self.config()
        self.assertEqual(cfg["arch"], "nemochonk")
        self.assertEqual(cfg["model_name"], "test")
        self.assertIn("--model", cfg["args"])
        self.assertTrue(cfg["experimental_gguf"])

    def test_refuses_unsupported_vision_and_flags(self):
        with self.assertRaises(ValueError):
            self.config(vision="cpu")
        self.profile["args"] += ["--slots", "4"]
        with self.assertRaises(ValueError):
            self.config()

    def test_refuses_mismatched_tokenizer(self):
        self.metadata["tokenizer.ggml.pre"] = "llama4"
        with self.assertRaises(ValueError):
            self.config()

    def test_refuses_missing_shard(self):
        self.metadata.update({"split.count": 2, "split.no": 0})
        with self.assertRaises(ValueError):
            self.config()

    def test_nemochonk_peer_card(self):
        self.profile["backend"] = "nemochonk"
        base = ["--ctx", "4096", "--gpus", "1", "--gpu-ids", "0"]
        self.profile["args"] = base + ["--peer-device", "1", "--peer-direct", "0"]
        args = self.config()["args"]
        self.assertEqual(args[args.index("--peer-device") + 1], "1")
        for bad in (base + ["--peer-device", "0"], base + ["--peer-device", "1", "--peer-direct", "1"],
                    base + ["--peer-direct", "0"], ["--ctx", "4096", "--gpus", "2", "--peer-device", "1"],
                    ["--ctx", "4096", "--gpus", "1", "--gpu-ids", "0,1", "--peer-device", "2"]):
            self.profile["args"] = bad
            with self.assertRaises(ValueError, msg=bad):
                self.config()

    def test_strict_requests_cannot_silently_bypass_constraints(self):
        svc = object.__new__(ServiceLoad)
        svc.experimental_gguf, svc.grammar, svc.grammar_engine = True, False, False
        for fmt in ({"type": "json_object"}, {"type": "json_schema", "json_schema": {
                "strict": True, "schema": {"type": "object"}}}):
            with self.assertRaises(ValueError):
                svc.require_grammar(fmt)
        tool = {"type": "function", "function": {"name": "f", "strict": True,
                "parameters": {"type": "object"}}}
        with self.assertRaises(ValueError):
            svc.grammar_for([tool], None, [tool], None)

    def test_server_allows_global_grammar_with_gguf(self):
        a = SimpleNamespace(rdna3=True, mock_engine=False, vision="off", model_cache_mib=0, idle_sleep=0,
                            gpu_mode=None, gpu_share=None, gpu=None, model=str(self.path), config=None,
                            engine_bin=sys.executable, alias="test", vision_exe=None, grammar=True)
        with patch("serve.engine.rdna3.model_config", return_value={"experimental_gguf": True}):
            self.assertTrue(check_model(a, [], [], [], None, None)["experimental_gguf"])
            a.grammar = False
            self.assertTrue(check_model(a, [], [], [], None, None)["experimental_gguf"])


if __name__ == "__main__":
    unittest.main()
