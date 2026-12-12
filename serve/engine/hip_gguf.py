"""Reconstruct the GGUF directory omitted from a Basalt v2 Qwen pack."""
from __future__ import annotations

import struct


def string(value):
    data = value.encode("utf8")
    return struct.pack("<Q", len(data)) + data


def field(v):
    if isinstance(v, str):
        return 8, string(v)
    if isinstance(v, float):
        return 6, struct.pack("<f", v)
    if isinstance(v, int) and 0 <= v < 2**32:
        return 4, struct.pack("<I", v)
    if isinstance(v, list) and all(isinstance(n, int) and 0 <= n < 2**64 for n in v):
        wide = any(n >= 2**32 for n in v)
        return 9, struct.pack("<IQ", 10 if wide else 4, len(v)) + struct.pack(
            "<" + ("Q" if wide else "I") * len(v), *v)
    raise ValueError("unsupported Qwen metadata value")


def header(meta, size):
    kv = meta.get("gguf_kv", {})
    tensors = meta.get("tensors", {})
    if not isinstance(kv, dict) or kv.get("general.architecture") != "qwen4exp" or not isinstance(tensors, dict):
        raise ValueError("expected GGUF-based Qwen Flash-Next")
    if not {"output.weight", "per_layer_token_embd.weight", "token_embd.weight"} <= tensors.keys():
        raise ValueError("missing Qwen tensors")
    fields = {k: v for k, v in kv.items() if k.startswith("qwen4exp.") or k == "general.architecture"}
    fields["general.alignment"] = 4096
    out = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(fields)))
    for k, v in fields.items():
        kind, data = field(v)
        out += string(k) + struct.pack("<I", kind) + data
    for name, info in tensors.items():
        shape, off, n = info["shape"], info["offset"], info["bytes"]
        if not (1 <= len(shape) <= 4 and all(0 < x < 2**63 for x in shape)
                and off >= 0 and not off % 4096 and n > 0 and off + n <= size):
            raise ValueError(f"invalid GGUF span: {name}")
        out += string(name) + struct.pack("<I", len(shape))
        out += struct.pack("<" + "Q"*len(shape) + "IQ", *shape, info["type_id"], off)
    # The first tensor starts on a filesystem block boundary.
    out += bytes(-len(out) % 4096)
    return out
