"""Small Linux tests for the HIP pack's section and path contracts."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

from serve.engine.hip_pack import build, ModelFile, PACK, shards, Views
from serve.engine.hip_gguf import header
from serve.engine.rdna3 import model_config


class Pack(unittest.TestCase):
    def test_bad_shards(self):
        for name in ("../m-00001-of-00002.gguf", "/m-00001-of-00002.gguf",
                     "m-00001-of-00000.gguf", "m-00001-of-99999.gguf"):
            with self.assertRaises(ValueError):
                shards(name)

    def test_directory(self):
        names = ["token_embd.weight", "per_layer_token_embd.weight", "output.weight"]
        meta = {"gguf_kv": {"general.architecture": "qwen4exp", "qwen4exp.ple.layer_multipliers": [2**40]},
                "tensors": {n: dict(shape=[1024], offset=4096*i, bytes=4096, type_id=0)
                            for i, n in enumerate(names)}}
        data = header(meta, 12288)
        self.assertEqual(struct.unpack_from("<4sIQQ", data), (b"GGUF", 3, 3, 3))
        self.assertEqual(len(data) % 4096, 0)
        with self.assertRaises(ValueError):
            header(meta, 12287)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp).resolve()
            first = "test-00001-of-00002.gguf"
            for n in shards(first):
                (root / n).write_bytes(n.encode())
            (root / "image.gguf").write_bytes(b"GGUFprojector")
            tok = root / "pack/tokenizer"
            tok.mkdir(parents=True)
            (tok / "vocab.json").write_bytes(b"{}")
            for n in PACK:
                (tok.parent / n).write_bytes(n.encode())
            path = root / "fixture.basalt"
            profile = root / "run.json"
            args = ["--max-context", "4096", "--tensor-parallel", "2", "--layer-split", "24"]
            profile.write_text(json.dumps(dict(args=args+["--pack", "pack", "--native", first],
                                               projector="image.gguf")))
            cfg = model_config(profile, sys.executable, None, "cpu", sys.executable)
            self.assertTrue(cfg["vision"]["raw_projector"])
            build(profile, path)
            with self.assertRaises(FileExistsError):
                build(profile, path)
            mf = ModelFile(path)
            self.assertTrue(all(mf.verify(name) for name in mf.names()))
            profile.write_text(json.dumps(dict(args=args, weights=path.name)))
            cfg = model_config(profile, sys.executable, None, "cpu", sys.executable)
            self.assertFalse(cfg["vision"]["raw_projector"])
            self.assertIn("--vision", cfg["args"])
            views = cfg["hip_views"]
            self.addCleanup(views.tmp.cleanup)
            self.assertEqual(views.paths["--native"].read_bytes(), first.encode())
            with path.open("r+b") as f:
                f.seek(mf.section("meta")[0])
                f.write(b"!")
            with self.assertRaises(ValueError):
                Views(path)
