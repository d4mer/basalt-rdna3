"""Basalt v2 with native split GGUF sections for the gfx1100 backend.

The runtime consumes whole files. Linux FICLONERANGE gives it private views
of aligned sections without copying the weights or trusting archive filenames.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile

from serve.engine.modelfile import TOKENIZER_SECTIONS
from model_file import ModelFile, ModelWriter, SECTION_ALIGN

LAYOUT = "qwen4exp-hip-gguf-v1"
PACK = ("dense.bin", "index.txt", "native_experts.txt")
MTP = ("dense.bin", "dense.txt", "experts.bin", "draft_vocab.bin")
ASSETS = {"--expert-profile": "expert-profile.bin", "--mtp-draft-vocab": "draft-vocab.bin"}


def shards(first):
    m = re.fullmatch(r"([a-zA-Z0-9_][a-zA-Z0-9_.-]*)-00001-of-([0-9]{5})\.gguf", first)
    if not m or not 1 <= int(m[2]) <= 400:
        raise ValueError("expected first numbered GGUF shard")
    return [f"{m[1]}-{i:05d}-of-{m[2]}.gguf" for i in range(1, int(m[2])+1)]


def clone(src, dst, start, end, size):
    import fcntl
    # FICLONERANGE with length 0 would clone through EOF, not zero bytes.
    aligned = size // 65536 * 65536
    dst.flush()
    if aligned:
        fcntl.ioctl(dst, getattr(fcntl, "FICLONERANGE", 0x4020940D),
                    struct.pack("=qQQQ", src.fileno(), start, aligned, end))
    dst.seek(end + aligned)
    src.seek(start + aligned)
    tail = src.read(size - aligned)
    if len(tail) != size - aligned:
        raise OSError("short read in section tail")
    dst.write(tail)


def add_shared(writer, name, path):
    with path.open("rb") as src:
        before = os.fstat(src.fileno())
        size = before.st_size
        offset = writer._start(name)
        clone(src, writer.f, 0, offset, size)
        src.seek(0)
        digest = hashlib.file_digest(src, "sha256").digest()
        if before.st_mtime_ns != os.fstat(src.fileno()).st_mtime_ns:
            raise OSError(f"{path} changed while packing")
        writer.entries.append((name, offset, size, digest))


def build(profile, output):
    cfg = json.loads(profile.read_text())
    args = cfg["args"]

    def asset(key):
        return profile.parent / args[args.index(key)+1]

    pack, first = asset("--pack"), asset("--native")
    files = {f"pack/{n}": pack / n for n in PACK}
    files.update({f"tokenizer/{n}": pack / "tokenizer" / n for n in TOKENIZER_SECTIONS
                  if (pack / "tokenizer" / n).is_file()})
    if "--mtp" in args:
        files.update({f"mtp/{n}": asset("--mtp") / n for n in MTP})
    for key, name in ASSETS.items():
        if key in args:
            files[name] = asset(key)
    if cfg.get("projector"):
        projector = profile.parent / cfg["projector"]
        with projector.open("rb") as p:
            if p.read(4) != b"GGUF":
                raise ValueError("pack from the raw GGUF projector")
        files["vision/mmproj"] = projector
    for i, name in enumerate(shards(first.name)):
        files[f"hip/gguf/{i}"] = first.parent / name
    meta = dict(hip_layout=LAYOUT, first=first.name, gguf_kv={"general.architecture": "qwen4exp"})
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        partial = Path(tmp) / "pack"
        writer = ModelWriter(partial, exclusive=True)
        try:
            writer.add_bytes("meta", json.dumps(meta).encode())
            for name, path in files.items():
                print(name, path.stat().st_size, flush=True)
                add_shared(writer, name, path)
            writer.close()
            os.link(partial, output)  # never replace an existing pack
        finally:
            writer.f.close()


class Views:
    def __init__(self, path):
        mf = ModelFile(path)
        if "meta" not in mf.sections or mf.section("meta")[1] > 32 << 20 or not mf.verify("meta"):
            raise ValueError("bad HIP pack metadata")
        meta = json.loads(mf.read("meta"))
        if not isinstance(meta, dict):
            raise ValueError("expected model metadata")
        self.tmp = tempfile.TemporaryDirectory(prefix=".hip-", dir=path.parent)
        root = Path(self.tmp.name)
        self.paths = {"--pack": root / "pack"}
        prefix = b""
        if meta.get("hip_layout") == LAYOUT:
            names = shards(meta["first"])
            self.paths["--native"] = root / names[0]
            files = {f"hip/gguf/{i}": root / name for i, name in enumerate(names)}
            files.update({f"pack/{n}": root / "pack" / n for n in PACK})
            if "mtp/dense.bin" in mf.sections:
                self.paths["--mtp"] = root / "mtp"
                files.update({f"mtp/{n}": root / "mtp" / n for n in MTP})
            for key, name in ASSETS.items():
                if name in mf.sections:
                    self.paths[key] = files[name] = root / name
        else:
            from serve.engine.hip_gguf import header
            pack = root / "pack"
            if not {"gguf", "dense", "dense.index", "experts", "experts.layout"} <= mf.sections.keys():
                raise ValueError("expected a Basalt GGUF v2 pack with interleaved experts")
            if mf.section("experts.layout")[1] > 65536 or not mf.read("experts.layout").startswith(b"# experts v5:"):
                raise ValueError("expected Basalt v5 interleaved expert records")
            prefix = header(meta, mf.section("gguf")[1])
            self.paths["--native"] = root / "model.gguf"
            files = {"gguf": self.paths["--native"], "dense": pack / "dense.bin",
                     "dense.index": pack / "index.txt", "experts": pack / "experts.bin",
                     "experts.layout": pack / "native_experts.txt"}
            if "mtp/dense" in mf.sections:
                self.paths["--mtp"] = root / "mtp"
                for key, name in zip(("dense", "dense.index", "experts", "draft_vocab"),
                                     ("dense.bin", "dense.txt", "experts.bin", "draft_vocab.bin")):
                    files[f"mtp/{key}"] = root / "mtp" / name
        with path.open("rb") as src:
            total = os.fstat(src.fileno()).st_size
            for key, dst in files.items():
                if key not in mf.sections:
                    raise ValueError(f"missing section: {key}")
                off, size = mf.section(key)
                if off < SECTION_ALIGN or off % SECTION_ALIGN or size == 0 or off + size > total:
                    raise ValueError(f"invalid section bounds: {key}")
                dst.parent.mkdir(exist_ok=True)
                with dst.open("xb") as f:
                    if key == "gguf":
                        f.write(prefix)
                    clone(src, f, off, f.tell(), size)
        self.model = mf


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    build(options.profile.resolve(), options.output.absolute())
