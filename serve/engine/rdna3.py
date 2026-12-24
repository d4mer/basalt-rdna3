"""Qwen Flash-Next and Maya-M HIP backend. Model profiles are trusted local configuration."""
from pathlib import Path
import json
import os
import re

from serve.engine.modelfile import TOKENIZER_SECTIONS
from serve.engine.process import ProcessEngine


class HipEngine(ProcessEngine):
    console_stats = False
    prompt_handles = False        # the HIP runtime takes the ids on each GEN/BGEN line and matches its own slots

    def _parse_done(self, line):
        # The HIP runtime has no windows column. Chain counters and key=value
        # diagnostics after offloaded are not Basalt window counts.
        super()._parse_done(" ".join(line.split()[:16]))


def model_config(path, engine_bin, alias, vision="off", vision_exe=None):
    profile = Path(path).resolve()
    obj = json.loads(profile.read_text(encoding="utf-8"))
    if isinstance(obj, dict) and obj.get("backend") == "gguf":
        return gguf_config(profile, obj, engine_bin, alias, vision)
    if isinstance(obj, dict) and obj.get("backend") == "nemochonk":
        return nemochonk_config(profile, obj, engine_bin, alias, vision)
    if isinstance(obj, dict) and obj.get("backend") == "glimmer":
        return glimmer_config(profile, obj, engine_bin, alias, vision)
    if not isinstance(obj, dict) or set(obj) - {"args", "sampling", "env", "projector", "weights", "maya_bin"}:
        raise ValueError("expected an RDNA3 profile with args and optional sampling, env, weights and projector")
    args = obj.get("args")
    if not isinstance(args, list) or not all(isinstance(s, str) and s and "\0" not in s for s in args):
        raise ValueError("args must be an array of nonempty strings")
    if any(w in args for w in ("--serve", "--no-ple", "--vision")):
        raise ValueError("expected native engine options, not the server's own")
    if "maya_bin" in obj or "--glm-pack" in args:
        return maya_config(profile, obj, alias, vision)
    if "--batch" in args and "--slots" in args:
        raise ValueError("--slots and --batch are the same flag here, name it once")
    slots = 1
    for flag in ("--slots", "--batch"):
        if flag in args:
            at = args.index(flag)
            if args.count(flag) != 1 or at + 1 == len(args) or not args[at + 1].isdigit() or not 1 <= int(args[at + 1]) <= 8:
                raise ValueError(f"{flag} is one count of 1..8 (the engine's batch slots)")
            slots = int(args[at + 1])
    if "--batch-mtp" in args and slots < 2:
        raise ValueError("--batch-mtp asks for --slots 2 or more")
    views = None
    if "weights" in obj:
        from serve.engine.hip_pack import Views, ASSETS
        if not isinstance(obj["weights"], str) or not obj["weights"]:
            raise ValueError("weights must be a .basalt path")
        if any(f in args for f in ("--pack", "--native", "--mtp", *ASSETS)):
            raise ValueError("a weights file replaces all individual asset flags")
        views = Views(profile.parent / obj["weights"])
        for flag, value in views.paths.items():
            args.extend((flag, str(value)))
    for flag in ("--pack", "--native", "--max-context", "--tensor-parallel", "--layer-split"):
        if args.count(flag) != 1 or args.index(flag) + 1 == len(args) or args[args.index(flag)+1].startswith("--"):
            raise ValueError(f"expected exactly one {flag} with a value")
    if args[args.index("--tensor-parallel")+1] != "2":
        raise ValueError("this profile requires --tensor-parallel 2")
    # Flash-Next generate.cpp gates TP and DP on batch == 0. Keep the two
    # layer stages, but do not advertise TP or force solo pipeline windows.
    if slots > 1:
        for option in ("--tensor-parallel", "--pipeline-windows"):
            if option in args:
                i = args.index(option)
                if args.count(option) != 1 or i + 1 == len(args) or not args[i+1].isdigit():
                    raise ValueError(f"expected one numeric {option}")
                del args[i:i+2]
        env = obj.get("env", {}).copy() if isinstance(obj.get("env", {}), dict) else None
        if env is not None:
            env.update(STRATA_DP_PREFILL="0", STRATA_TP_PREFILL="0")
    else:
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
    if views is None:
        files = {n: (tok / n).read_bytes() for n in TOKENIZER_SECTIONS if (tok / n).is_file()}
    else:
        from serve.engine.modelfile import tokenizer_files
        files = tokenizer_files(views.model)
    encoder = None
    if vision == "cpu":
        name = obj.get("projector", obj.get("weights"))
        if not isinstance(name, str) or not name:
            raise ValueError("--vision cpu requires a projector path in the profile")
        source = profile.parent / name
        side = Path(vision_exe).resolve() if vision_exe else Path(engine_bin).resolve().with_name("basalt-vision")
        if not source.is_file() or not side.is_file() or not os.access(side, os.X_OK):
            raise ValueError("missing projector or basalt-vision executable")
        with source.open("rb") as f:
            magic = f.read(8)
        if magic != b"BASALTMF" and not magic.startswith(b"GGUF"):
            raise ValueError("expected GGUF or Basalt vision projector")
        encoder = dict(vision_bin=str(side), mode="cpu", model=str(source), raw_projector=magic.startswith(b"GGUF"))
        args.append("--vision")
    return dict(hip_views=views, vision=encoder, engine_bin=os.path.abspath(engine_bin), args=args, cwd=str(profile.parent),
                model_name=alias or "qwen3.8-flash-next", arch="qwen4exp", gpu_smi=[0, 1],
                tokenizer=files, sampling=sampling, hip_env=env, items=[], start_lines=[])


def _gguf_shards(weights, meta):
    """The first-shard and sibling-shard layout of a (possibly split) GGUF, from its metadata."""
    splits = meta.get("split.count", 1)
    if not isinstance(splits, int) or not 1 <= splits <= 99999 or meta.get("split.no", 0) != 0:
        raise ValueError("expected the first GGUF shard")
    if splits > 1:
        match = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", weights.name)
        if not match or int(match.group(2)) != splits or any(
                not (weights.parent / f"{match.group(1)}-{i:05d}-of-{splits:05d}.gguf").is_file()
                for i in range(1, splits + 1)):
            raise ValueError("missing or incorrectly named GGUF shard")


def _gguf_tokenizer(tok, meta, pres):
    """The HF tokenizer assets, verified against the GGUF's own metadata."""
    tok = Path(tok).resolve()
    required = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja")
    files = {name: (tok / name).read_bytes() for name in required}
    config = json.loads(files["tokenizer.json"])
    vocab = json.loads(files["vocab.json"])
    types = json.loads(files["token_type.json"])
    tokens = meta.get("tokenizer.ggml.tokens")
    merges = meta.get("tokenizer.ggml.merges")
    if (not isinstance(tokens, list) or not isinstance(merges, list) or not isinstance(vocab, dict)
            or config.get("pre") not in pres or config.get("vocab_size") != len(tokens) or len(vocab) != len(tokens)
            or any(vocab.get(t) != i for i, t in enumerate(tokens))
            or types != meta.get("tokenizer.ggml.token_type")
            or files["merges.txt"].decode("utf-8").splitlines() != merges
            or files["chat_template.jinja"].decode("utf-8") != meta.get("tokenizer.chat_template")):
        raise ValueError("tokenizer assets do not match GGUF metadata")
    return files


def _profile_engine(obj, engine_bin):
    """A profile's own engine binary (the maya_bin convention): wins over the server's --engine-bin, absolute and executable."""
    exe = obj.get("engine_bin", engine_bin)
    if not isinstance(exe, str) or not Path(exe).is_file() or not os.access(exe, os.X_OK):
        raise ValueError("expected an executable --engine-bin")
    return exe


def gguf_config(profile, obj, engine_bin, alias, vision):
    """Explicit experimental text-only GGUF worker; unsupported features are refused."""
    from tools.gguf_reader import GGUFFile

    if set(obj) - {"backend", "weights", "tokenizer", "args", "sampling", "engine_bin"} or vision != "off":
        raise ValueError("experimental GGUF profiles support text only and no extra profile options")
    engine_bin = _profile_engine(obj, engine_bin)
    if not all(isinstance(obj.get(k), str) and obj[k] for k in ("weights", "tokenizer")):
        raise ValueError("GGUF profiles require weights and tokenizer paths")
    weights = (profile.parent / obj["weights"]).resolve()
    if not weights.is_file():
        raise ValueError("missing GGUF weights")
    args = obj.get("args")
    numeric = {"--max-context": (1, 1048576), "--gpu-layers": (0, 10000), "--lookup-draft": (0, 16),
               "--draft-gpu-layers": (0, 10000), "--spec-draft-n-max": (1, 32), "--n-cpu-moe": (1, 256), "--moe-cache-mib": (128, 65536)}
    if not isinstance(args, list) or not all(isinstance(v, str) and v and "\0" not in v for v in args) or len(args) % 2:
        raise ValueError("GGUF args must be flag-and-value pairs")
    opts = dict(zip(args[::2], args[1::2]))
    if len(opts) != len(args) // 2:
        raise ValueError("duplicate GGUF worker options")
    if not {"--max-context", "--gpu-layers"} <= set(opts):
        raise ValueError("GGUF args require --max-context and --gpu-layers")
    for flag, value in opts.items():
        if flag == "--draft-model":
            if value.startswith("-") or not (profile.parent / value).is_file():
                raise ValueError("--draft-model must be an existing draft model file")
        elif flag == "--cpu-moe-blks":
            if not re.fullmatch(r"\d+(,\d+)*", value):
                raise ValueError("--cpu-moe-blks must be comma-separated block numbers")
        elif flag in numeric:
            if not value.isdigit() or not numeric[flag][0] <= int(value) <= numeric[flag][1]:
                raise ValueError("invalid or unsupported GGUF worker options")
        else:
            raise ValueError("invalid or unsupported GGUF worker options")
    if "--draft-model" in opts and "--lookup-draft" in opts:
        raise ValueError("--lookup-draft and --draft-model cannot be combined")
    meta = GGUFFile(weights).metadata
    arch = meta.get("general.architecture")
    pres = {"muse-glimmer": {"llama4", "inkling2"}, "nemochonk": {"tekken-num3"}}.get(arch)
    if pres is None or meta.get("tokenizer.ggml.pre") not in pres:
        raise ValueError("unsupported GGUF architecture or tokenizer")
    trained = meta.get(arch + ".context_length")
    if isinstance(trained, int) and int(opts["--max-context"]) > trained:
        raise ValueError("requested context exceeds model context")
    _gguf_shards(weights, meta)
    files = _gguf_tokenizer(profile.parent / obj["tokenizer"], meta, pres)
    sampling = obj.get("sampling", {})
    if not isinstance(sampling, dict) or set(sampling) - {"temperature", "top_p", "top_k", "min_p", "seed"}:
        raise ValueError("unsupported GGUF sampling defaults")
    return dict(hip_views=None, vision=None, engine_bin=os.path.abspath(engine_bin),
                args=["--model", str(weights), *args], cwd=str(profile.parent),
                model_name=alias or weights.stem, arch=arch, gpu_smi=[0, 1], tokenizer=files,
                sampling=sampling, hip_env={}, items=[], start_lines=[], experimental_gguf=True)


NC_NUMERIC = {"--ctx": (1, 1048576), "--chunk": (64, 8192), "--promote": (0, 4096), "--elastic": (0, 1),
              "--kv-init": (1, 1048576), "--lookup": (0, 16), "--cpu-threads": (1, 512), "--gpus": (1, 8),
              "--mtp": (0, 1), "--mtp-depth": (1, 5), "--mtp-adaptive": (0, 1), "--mtp-sample": (0, 1),
              "--cuda-graph": (0, 1), "--peer-device": (0, 7),
              "--peer-direct": (0, 0)}   # 1 can hang an AMD card: its bounded wait needs a timer HIP reports as 0
NC_FLOAT = {"--vram-experts-gb", "--vram-reserve-gb"}
NC_KV = {"bf16", "q8_0", "q4_0"}
NC_PATH = {"--mtp-gguf": "file", "--mtp-dir": "dir", "--mmproj": "file"}
NC_ENUM_PATH = {"--expert-profile": ("auto", "off")}  # the token or a profile file


def nemochonk_config(profile, obj, engine_bin, alias, vision):
    """strata-nemochonk: the native NemoChonk engine behind the same --serve line protocol, loading GGUF weights
    directly (the engine's own Tekken tokenizer; the HF assets stay serve's copy for counting and refusal)."""
    from tools.gguf_reader import GGUFFile

    if set(obj) - {"backend", "weights", "tokenizer", "args", "sampling", "engine_bin"} or vision != "off":
        raise ValueError("nemochonk profiles support text only and no extra profile options")
    engine_bin = _profile_engine(obj, engine_bin)
    if not all(isinstance(obj.get(k), str) and obj[k] for k in ("weights", "tokenizer")):
        raise ValueError("nemochonk profiles require weights and tokenizer paths")
    weights = (profile.parent / obj["weights"]).resolve()
    if not weights.is_file():
        raise ValueError("missing GGUF weights")
    meta = GGUFFile(weights).metadata
    if meta.get("general.architecture") != "nemochonk":
        raise ValueError("nemochonk profiles require nemochonk GGUF weights")
    if meta.get("tokenizer.ggml.pre") != "tekken-num3":
        raise ValueError("unsupported nemochonk tokenizer")
    _gguf_shards(weights, meta)
    args = obj.get("args")
    if not isinstance(args, list) or not all(isinstance(v, str) and v and "\0" not in v for v in args) or len(args) % 2:
        raise ValueError("nemochonk args must be flag-and-value pairs")
    opts = dict(zip(args[::2], args[1::2]))
    if len(opts) != len(args) // 2 or "--ctx" not in opts:
        raise ValueError("nemochonk args must be unique and carry --ctx")
    for flag, value in opts.items():
        if flag in NC_NUMERIC:
            if not value.isdigit() or not NC_NUMERIC[flag][0] <= int(value) <= NC_NUMERIC[flag][1]:
                raise ValueError("invalid or unsupported nemochonk engine option")
        elif flag in NC_FLOAT:
            if not re.fullmatch(r"\d+(\.\d+)?", value):
                raise ValueError("invalid or unsupported nemochonk engine option")
        elif flag == "--kv":
            if value not in NC_KV:
                raise ValueError("--kv must be bf16, q8_0 or q4_0")
        elif flag == "--gpu-ids":
            if not re.fullmatch(r"\d+(,\d+)*", value):
                raise ValueError("--gpu-ids must be comma-separated device numbers")
        elif flag in NC_ENUM_PATH:
            if value in NC_ENUM_PATH[flag]:
                continue
            target = profile.parent / value
            if value.startswith("-") or not target.is_file():
                raise ValueError(f"{flag} must be auto, off or an existing profile file")
            opts[flag] = str(target.resolve())
        elif flag in NC_PATH:
            target = profile.parent / value
            if value.startswith("-") or (NC_PATH[flag] == "file" and not target.is_file()) \
                    or (NC_PATH[flag] == "dir" and not target.is_dir()):
                raise ValueError(f"{flag} must be an existing path")
            opts[flag] = str(target.resolve())
        else:
            raise ValueError("invalid or unsupported nemochonk engine option")
    if "--peer-device" in opts:              # one card runs the layers and holds the KV, the peer computes experts
        if opts.get("--gpus") != "1" or opts.get("--gpu-ids", "0") in (opts["--peer-device"], "") \
                or "," in opts.get("--gpu-ids", "0"):
            raise ValueError("--peer-device needs --gpus 1 and another card than --gpu-ids")
    elif "--peer-direct" in opts:
        raise ValueError("--peer-direct needs --peer-device")
    trained = meta.get("nemochonk.context_length")
    if isinstance(trained, int) and int(opts["--ctx"]) > trained:
        raise ValueError("requested context exceeds model context")
    files = _gguf_tokenizer(profile.parent / obj["tokenizer"], meta, {"tekken-num3"})
    sampling = obj.get("sampling", {})
    if not isinstance(sampling, dict) or set(sampling) - {"temperature", "top_p", "top_k", "min_p", "seed"}:
        raise ValueError("unsupported nemochonk sampling defaults")
    flat = [item for flag, value in opts.items() for item in (flag, value)]
    return dict(hip_views=None, vision=None, engine_bin=os.path.abspath(engine_bin),
                args=["--model", str(weights), *flat], cwd=str(profile.parent),
                model_name=alias or "nemochonk-nano-95b", arch="nemochonk", gpu_smi=[0, 1], tokenizer=files,
                sampling=sampling, hip_env={}, items=[], start_lines=[], experimental_gguf=True)


GLIMMER_NUMERIC = {"--ctx": (64, 1048576), "--gpus": (1, 2), "--split-layer": (1, 1024), "--prefill-chunk": (64, 4096)}
GLIMMER_CHOICE = {"--draft-k": ("4", "8", "15"), "--suffix": ("auto", "0", "1"), "--kv-swa": ("auto", "fp16", "q8_0"),
                  "--kv": ("auto", "fp16", "q8_0", "q5_0", "q4_0", "q4_1")}


def glimmer_config(profile, obj, engine_bin, alias, vision):
    """strata-glimmer: the native Muse-Glimmer engine behind the same --serve line protocol. swa_rewind (tokens) sizes
    the sliding-window cache so a turn that drops the last reply's reasoning keeps the conversation it shares.
    conversations keeps that many of them, the idle ones in system RAM; requests still run one at a time."""
    from tools.gguf_reader import GGUFFile

    if set(obj) - {"backend", "weights", "draft", "tokenizer", "args", "sampling", "engine_bin", "swa_rewind",
                       "conversations"} \
            or vision != "off":
        raise ValueError("glimmer profiles support text only and no extra profile options")
    engine_bin = _profile_engine(obj, engine_bin)
    if not all(isinstance(obj.get(k), str) and obj[k] for k in ("weights", "tokenizer")):
        raise ValueError("glimmer profiles require weights and tokenizer paths")
    weights = (profile.parent / obj["weights"]).resolve()
    if not weights.is_file():
        raise ValueError("missing GGUF weights")
    meta = GGUFFile(weights).metadata
    if meta.get("general.architecture") != "muse-glimmer":
        raise ValueError("glimmer profiles require muse-glimmer GGUF weights")
    pres = {"llama4", "inkling2"}
    if meta.get("tokenizer.ggml.pre") not in pres:
        raise ValueError("unsupported glimmer tokenizer")
    _gguf_shards(weights, meta)
    args = obj.get("args")
    if not isinstance(args, list) or not all(isinstance(v, str) and v for v in args) or len(args) % 2:
        raise ValueError("glimmer args must be flag-and-value pairs")
    opts = dict(zip(args[::2], args[1::2]))
    if len(opts) != len(args) // 2 or "--ctx" not in opts:
        raise ValueError("glimmer args must be unique and carry --ctx")
    for flag, value in opts.items():
        low, high = GLIMMER_NUMERIC.get(flag, (1, 0))
        if value not in GLIMMER_CHOICE.get(flag, ()) and not (value.isdigit() and low <= int(value) <= high):
            raise ValueError("invalid or unsupported glimmer engine option")
    trained = meta.get("muse-glimmer.context_length")
    if isinstance(trained, int) and int(opts["--ctx"]) > trained:
        raise ValueError("requested context exceeds model context")
    draft = []
    if "draft" in obj:
        path = (profile.parent / obj["draft"]).resolve() if isinstance(obj["draft"], str) and obj["draft"] else None
        if path is None or not path.is_file():
            raise ValueError("draft must be an existing draft model file")
        draft = ["--draft", str(path)]
    rewind = obj.get("swa_rewind", 0)
    if type(rewind) is not int or not 0 <= rewind <= 65536:
        raise ValueError("swa_rewind must be 0 to 65536 tokens")
    conversations = obj.get("conversations", 1)
    if type(conversations) is not int or not 1 <= conversations <= 16:
        raise ValueError("conversations must be 1 to 16")
    env = {"GLIMMER_SWA_REWIND": str(rewind)} if rewind else {}
    if conversations > 1:
        env["GLIMMER_PARK_SLOTS"] = str(conversations - 1)
    sampling = obj.get("sampling", {})
    if not isinstance(sampling, dict) or set(sampling) - {"temperature", "top_p", "top_k", "min_p", "seed"}:
        raise ValueError("unsupported glimmer sampling defaults")
    return dict(hip_views=None, vision=None, engine_bin=os.path.abspath(engine_bin),
                args=["--model", str(weights), *draft, *args], cwd=str(profile.parent),
                model_name=alias or "muse-glimmer-30b", arch="muse-glimmer", gpu_smi=[0, 1],
                tokenizer=_gguf_tokenizer(profile.parent / obj["tokenizer"], meta, pres), sampling=sampling,
                hip_env=env, items=[], start_lines=[],
                experimental_gguf=True)


def maya_config(profile, obj, alias, vision):
    """Trusted local text-only GLM profile. Maya multi=N is not BGEN."""
    exe = obj.get("maya_bin")
    if not isinstance(exe, str) or not Path(exe).is_absolute() or not Path(exe).is_file() or not os.access(exe, os.X_OK):
        raise ValueError("maya_bin must be an absolute executable path")
    if vision != "off" or "weights" in obj or "projector" in obj:
        raise ValueError("Maya-M requires a text-only --glm-pack profile")
    args = obj["args"]
    flags = {"--glm-pack", "--max-context", "--expert-cache", "--prefill", "--kv-streaming",
             "--expert-profile", "--vram-reserve-mib", "--vram-reserve-later-mib"}
    opts = dict(zip(args[::2], args[1::2]))
    if (2 * len(opts) != len(args) or opts.keys() - flags or any(v.startswith("-") for v in opts.values())
            or "--glm-pack" not in opts or not opts.get("--max-context", "").isdigit()
            or int(opts["--max-context"]) < 1):
        raise ValueError("expected single-session Maya-M flags including --glm-pack and --max-context")
    pack = profile.parent / opts["--glm-pack"]
    for name in ("index.txt", "native_experts.txt", "dense.bin"):
        if not (pack / name).is_file():
            raise ValueError(f"missing Maya-M pack file: {name}")
    files = {n: (pack / "tokenizer" / n).read_bytes() for n in TOKENIZER_SECTIONS}
    meta = json.loads(files["tokenizer.json"])
    if meta.get("pre") != "glm4" or meta.get("vocab_size") != 154880:
        raise ValueError("expected GLM-5.3-Flash tokenizer")
    env, sampling = obj.get("env", {}), obj.get("sampling", {})
    if not isinstance(env, dict) or not all(
        (k.startswith("MAYA_GLM_") or k == "MAYA_HIPBLASLT_TUNING") and "=" not in k
        and isinstance(v, str) and "\0" not in k + v for k, v in env.items()
    ) or not isinstance(sampling, dict):
        raise ValueError("invalid Maya-M environment or sampling")
    return dict(hip_views=None, vision=None, engine_bin=exe, args=args, cwd=str(profile.parent),
                model_name=alias or "glm-5.3-flash-m", arch="glm5next", gpu_smi=[0, 1],
                tokenizer=files, sampling=sampling, hip_env=env, items=[], start_lines=[])
