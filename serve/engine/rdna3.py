"""Qwen Flash-Next HIP backend. Model profiles are trusted local configuration."""
from pathlib import Path
import json
import os

from serve.engine.modelfile import TOKENIZER_SECTIONS
from serve.engine.process import ProcessEngine


class HipEngine(ProcessEngine):
    console_stats = False

    def _parse_done(self, line):
        # The HIP runtime has no windows column. Chain counters and key=value
        # diagnostics after offloaded are not Basalt window counts.
        super()._parse_done(" ".join(line.split()[:16]))


def model_config(path, engine_bin, alias):
    profile = Path(path).resolve()
    obj = json.loads(profile.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or set(obj) - {"args", "sampling", "env"}:
        raise ValueError("expected an RDNA3 profile with args and optional sampling and env")
    args = obj.get("args")
    if not isinstance(args, list) or not all(isinstance(s, str) and s and "\0" not in s for s in args):
        raise ValueError("args must be an array of nonempty strings")
    if any(w in args for w in ("--serve", "--batch", "--no-ple")):
        raise ValueError("expected native single-slot engine options")
    for flag in ("--pack", "--native", "--max-context", "--tensor-parallel", "--layer-split"):
        if args.count(flag) != 1 or args.index(flag) + 1 == len(args) or args[args.index(flag)+1].startswith("--"):
            raise ValueError(f"expected exactly one {flag} with a value")
    if args[args.index("--tensor-parallel")+1] != "2":
        raise ValueError("this profile requires --tensor-parallel 2")
    env = obj.get("env", {})
    if not isinstance(env, dict) or not all(
        (k.startswith("STRATA_") or k == "GPU_MAX_HW_QUEUES") and "=" not in k and isinstance(v, str)
        and "\0" not in k + v for k, v in env.items()
    ):
        raise ValueError("invalid HIP tuning environment")
    sampling = obj.get("sampling", {})
    if not isinstance(sampling, dict):
        raise ValueError("sampling must be an object")
    if not Path(engine_bin).is_file() or not os.access(engine_bin, os.X_OK):
        raise ValueError("expected an executable --engine-bin")
    pack = profile.parent / args[args.index("--pack")+1]
    if not (profile.parent / args[args.index("--native")+1]).is_file():
        raise ValueError("missing native GGUF")
    tok = pack / "tokenizer"
    files = {n: (tok / n).read_bytes() for n in TOKENIZER_SECTIONS if (tok / n).is_file()}
    return dict(engine_bin=os.path.abspath(engine_bin), args=args, cwd=str(profile.parent),
                model_name=alias or "qwen3.8-flash-next", arch="qwen4exp", gpu_smi=[0, 1],
                tokenizer=files, sampling=sampling, hip_env=env, items=[], start_lines=[])
