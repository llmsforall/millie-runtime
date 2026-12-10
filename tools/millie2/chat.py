#!/usr/bin/env python3
"""Start the packaged local chat server with Millie 2 release assets."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile


def cache_root(system):
    if system == "Windows":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home()/"AppData"/"Local")
    elif system == "Darwin":
        return Path.home()/"Library"/"Caches"
    else:
        return Path(os.environ.get("XDG_CACHE_HOME") or Path.home()/".cache")


def tokenizer_tables(model_dir, assets, system):
    tokenizer = model_dir / "tokenizer.json"
    digest = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    if digest != "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3":
        raise ValueError("tokenizer.json differs from the Millie 2 release tokenizer.")
    target = cache_root(system) / "millie-runtime" / "tokenizers" / ("v1-" + digest)
    names = ("demo-tokenizer.json", "vocab-bytes.json")
    if all((target/name).is_file() for name in names):
        return target
    target.mkdir(parents=True, exist_ok=True)
    # Concurrent servers can produce identical immutable tables. Publish each file atomically.
    with tempfile.TemporaryDirectory(dir=target) as staging:
        subprocess.run([sys.executable, assets/"export_tokenizer.py", tokenizer, staging], check=True)
        for name in names:
            destination = target/name
            try:
                os.replace(Path(staging)/name, destination)
            except PermissionError:
                # Windows can deny replacement while another server reads the
                # identical file it just published.
                if system != "Windows" or not destination.is_file():
                    raise
    return target


def main():
    system = platform.system()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="directory containing the release GGUF, manifest, chat template and model assets")
    parser.add_argument("--port", type=int, default=28297, help="localhost port (default 28297)")
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--runtime-dir", type=Path, default=root, help="extracted Millie Runtime directory")
    parser.add_argument("--yarn-factor", type=int, choices=(1, 2, 4), default=1)
    if system in ("Darwin", "Linux", "Windows"):
        parser.add_argument("--attention", choices=("streamed", "native"),
                            default="streamed" if system == "Darwin" else "native")
        parser.add_argument("--resident-tokens", type=int, help="per-layer streamed KV capacity")
        parser.add_argument("--bias-std", type=float, help="residency bias in score standard deviations")
    if system == "Darwin":
        parser.add_argument("--flash-hc", choices=("q8", "bf16"), help="Flash hyperconnection precision (default Q8_0)")
        parser.add_argument("--resident-experts", type=int, help="resident experts per layer (Q3 32, Ternary 48, Flash 64)")
        parser.add_argument("--expert-bias", type=float, default=None, help="expert admission bias (Q3 and Ternary 1.5, Flash 0.5)")
    if system in ("Linux", "Windows"):
        parser.add_argument("--expert-cache-mib", type=int, help="GPU memory for caching host-backed Flash experts, in MiB")
        parser.add_argument("--threads", type=int, help="Flash CPU compute threads (default up to 8)")
        parser.add_argument("--n-cpu-moe", type=int, help="Flash layers whose routed expert weights stay on CPU (0..40)")
        parser.add_argument("--gpu-layers", type=int, help="Flash layers to place on the GPU (0 for CPU, default automatic)")
        parser.add_argument("--device", type=int, default=0, help="Vulkan device index")
        parser.add_argument("--context", type=int, help="context limit (Q3/Ternary default 32768, Flash default 1048576)")
        parser.add_argument("--experts", choices=("disk", "ram"), help="backing for streamed experts")
        parser.add_argument("--kv", choices=("host", "gpu"), help="backing for target keys and values")
        parser.add_argument("--gpu-budget-mib", type=int, help="Vulkan allocation budget in MiB")
    elif system != "Darwin":
        parser.error("The packaged chat server supports macOS, Linux and Windows.")
    parser.add_argument("--cors-origin", help="allow a browser client from this exact HTTP or HTTPS origin")
    args = parser.parse_args()
    if args.cors_origin is not None:
        from urllib.parse import urlsplit
        origin = args.cors_origin
        try:
            url = urlsplit(origin)
            port = url.port
            if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                    or origin != f"{url.scheme}://{url.netloc}" or not origin.isascii()
                    or any(ord(c) <= 32 or ord(c) == 127 or c in "*\\," for c in origin)):
                raise ValueError()
        except ValueError:
            parser.error("--cors-origin requires one HTTP or HTTPS origin, such as http://localhost:3000")
        os.environ["MILLIE_CORS_ORIGIN"] = origin
    model_dir = args.model_dir.resolve()
    first = model_dir / "Millie-2-Flash-preview-00001-of-00008.gguf"
    if first.is_file() or (model_dir / "flash-router.bin").is_file() or any(model_dir.glob("Millie-2-Flash-preview-*-of-00008.gguf")):
        if system == "Darwin":
            if args.yarn_factor != 1 or args.attention != "streamed" or args.resident_tokens not in (None,65536) or args.bias_std not in (None,0.5) or args.resident_experts not in (None,64) or args.expert_bias not in (None,0.5):
                parser.error("Flash uses streamed attention, 65536 resident KV positions, 64 experts and biases of 0.5 on Metal.")
        else:
            if args.yarn_factor != 1 or args.attention != "native" or any(value is not None for value in (args.resident_tokens,args.bias_std,args.kv,args.experts)):
                parser.error("The desktop Flash backend uses native attention and automatic weight placement.")
            if args.gpu_budget_mib is not None and (args.gpu_budget_mib < 1 or
                    any(value is not None for value in (args.gpu_layers, args.n_cpu_moe, args.expert_cache_mib))):
                parser.error("Use a positive --gpu-budget-mib for automatic placement, or specify the Flash placement directly.")
            if args.expert_cache_mib is not None and (args.expert_cache_mib < 0 or args.expert_cache_mib and (not args.n_cpu_moe or args.gpu_layers == 0)):
                parser.error("A positive Flash expert cache requires host-backed experts and GPU layers.")
            if args.threads is not None and not 1 <= args.threads <= 1024:
                parser.error("Flash CPU threads must be in 1..1024.")
            if args.n_cpu_moe is not None and not 0 <= args.n_cpu_moe <= 40:
                parser.error("Flash CPU expert layer count must be in 0..40.")
            if args.gpu_layers is not None and not 0 <= args.gpu_layers <= 41:
                parser.error("Flash GPU layer count must be in 0..41.")
            if args.device < 0 or args.context is not None and not 1 <= args.context <= 1048576:
                parser.error("Flash requires a nonnegative device index and context in 1..1048576.")
        if not 1 <= args.port <= 65535:
            parser.error("Port must be in 1..65535.")
        parts = [model_dir / f"Millie-2-Flash-preview-{i:05d}-of-00008.gguf" for i in range(1,9)]
        router = model_dir / "flash-router.bin"
        identity = hashlib.sha256()
        for part in [*parts, router]:
            if not part.is_file():
                parser.error(f"Missing {part.name}")
            stat = part.stat()
            identity.update(f"{part.name}:{stat.st_size}:{stat.st_mtime_ns}:{stat.st_ino}\n".encode())
        runtime = args.runtime_dir.resolve()
        server = runtime / "bin" / ("millie-serve-flash.exe" if system == "Windows" else "millie-serve-flash")
        settings = runtime / "share/millie2/flash/metal-profile.json"
        if not server.is_file() or system == "Darwin" and not settings.is_file():
            parser.error("Install the Flash-capable runtime for this platform.")
        cache = cache_root(system) / "millie-runtime/flash/v1" / identity.hexdigest()
        cache.mkdir(parents=True, exist_ok=True)
        fingerprint = hashlib.sha256()
        with first.open("rb") as shard:
            for block in iter(lambda: shard.read(1024 * 1024), b""):
                fingerprint.update(block)
        digest = fingerprint.hexdigest()
        if system == "Darwin":
            command = list(map(str, [server, first, settings, cache, args.port, digest]))
            if args.flash_hc is not None:
                command.append(args.flash_hc)
            os.execv(server, command)
        env = os.environ.copy()
        env["GGML_VK_VISIBLE_DEVICES"] = str(args.device)
        manual = any(option is not None for option in (args.gpu_layers, args.n_cpu_moe, args.expert_cache_mib))
        layers = args.gpu_layers
        if layers is None:
            layers = 41 if manual else -1
        cache = cache / "native-q8-v2" / str(args.device)
        command = list(map(str, [server, first, cache, args.port, digest, layers, args.context or 1048576,
                                 args.n_cpu_moe or 0, args.threads or 0, args.expert_cache_mib or 0,
                                 args.gpu_budget_mib or 0]))
        if system == "Windows":
            try:
                return subprocess.call(command, env=env)
            except KeyboardInterrupt:
                return 130
        os.execve(server, command, env)
    if system in ("Linux","Windows"):
        if any(option is not None for option in (args.n_cpu_moe, args.gpu_layers, args.threads, args.expert_cache_mib)):
            parser.error("--n-cpu-moe, --gpu-layers and --threads require a Flash preview model.")
        if args.context is None:
            args.context = 32768
        if args.experts is None:
            args.experts = "disk"
        if args.kv is None:
            args.kv = "host"
    if system == "Darwin" and args.flash_hc is not None:
        parser.error("--flash-hc requires a Flash preview model.")
    if system == "Darwin" and args.expert_bias is None:
        args.expert_bias = 1.5
    profile = []
    if args.attention == "streamed":
        resident = args.resident_tokens if args.resident_tokens is not None else 4096
        bias = args.bias_std if args.bias_std is not None else 2
        if system != "Darwin":
            if args.kv != "host":
                parser.error("Streamed attention needs --kv host for cold K/V.")
            if not 2048 <= resident <= 262144 or resident % 4 or not 0 <= bias <= 8:
                parser.error("Use a resident multiple of four in 2048..262144 and a finite bias in 0..8.")
        profile = [resident, bias]
    elif args.resident_tokens is not None or args.bias_std is not None:
        parser.error("A KV profile requires --attention streamed.")
    model_dir = args.model_dir.resolve()
    variants = [name for name in ("Q3", "Ternary") if (model_dir / f"Millie-2-{name}.gguf").is_file()]
    if len(variants) != 1:
        parser.error("Select a release directory containing one Millie-2-Q3.gguf or Millie-2-Ternary.gguf.")
    variant = variants[0]
    weights = model_dir / f"Millie-2-{variant}.gguf"
    share = args.runtime_dir.resolve() / "share"
    assets = share / "millie2"
    server = args.runtime_dir.resolve() / "bin" / ("millie-serve.exe" if system == "Windows" else "millie-serve")
    template = model_dir / "chat_template.jinja"
    for file in (server, template, model_dir/"tokenizer.json", assets/"export_tokenizer.py"):
        if not file.is_file():
            parser.error(f"Missing {file}")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be 1..65535")
    try:
        tokenizer = tokenizer_tables(model_dir, assets, system)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    if system in ("Linux", "Windows"):
        q3 = variant == "Q3"
        # Measured settings for the normal CLI prompt. Smaller prompts can use larger batches.
        batch = 512 if q3 else 1024
        # The base profiles include a 32K context with host-backed target K/V.
        # Every extra token needs pooled reference keys for 12 attention layers
        # and the draft head, plus the draft head's own Q8 K/V. GPU-backed
        # target K/V reserves an additional 1,088 bytes per layer and token.
        kv_bytes_per_token = 2 * 2 * 272  # keys and values, two heads each
        index_bytes_per_token = 13 * 64  # one 128-coordinate BF16 key per four tokens
        growth = max(0, args.context - 32768) * (index_bytes_per_token + kv_bytes_per_token)
        if args.kv == "gpu":
            growth += args.context * 12 * kv_bytes_per_token
        context_budget = (growth + 1048575) // 1048576
        if profile and args.context > 4096:
            blocks = min(resident // 4, (args.context - 1) // 4)
            score_pitch = ((args.context + 4095) // 4096) * 1024
            reservation = (12 * blocks * 4352 + 12 * 5 * 640 * 4
                           + 10 * score_pitch * 4 + 5 * (2 * blocks + 2051) * 4)
            context_budget += (reservation + 1048575) // 1048576
        base_budget = 7424 if q3 else 12288
        budget = args.gpu_budget_mib if args.gpu_budget_mib is not None else base_budget + context_budget
        if args.device < 0 or args.context < 1 or args.context > min(1000000, 262144 * args.yarn_factor) or budget < 1:
            parser.error("Invalid device, context or GPU budget.")
        for file in (model_dir/"manifest.json", model_dir/"mtp/manifest.json", model_dir/"mtp/weights.bin"):
            if not file.is_file():
                parser.error(f"Missing {file}")
        settings = dict(GPU_BUDGET_MIB=budget, HOT_EXPERTS=32 if q3 else 48, ROUTING="early",
                        ADMISSION_BIAS=1.5, SHARED_EXPERT_BANK=1, HOST_KV=int(args.kv == "host"),
                        HOST_DRAFT_EXPERTS=1, SCRATCH_MIB=298 if q3 else 512)
        # Preserve the logical 32/48-expert residency policy. A smaller budget
        # places some physical expert slots in host memory. Decode can use the
        # shared prefill bank for those slots between turns.
        expert_budget = budget - context_budget
        if expert_budget < 7424:
            at_six_gib, at_five_gib = (24, 44) if q3 else (12, 40)
            if expert_budget >= 6144:
                host_layers = ((7424 - expert_budget) * at_six_gib + 1279) // 1280
            else:
                extra = ((6144 - expert_budget) * (at_five_gib - at_six_gib) + 1023) // 1024
                host_layers = min(48, at_six_gib + extra)
            settings.update(HOST_HOT_LAYERS=host_layers, DECODE_HOT_POOL=1)
            batch = 512
            if not q3 and expert_budget < 6144:
                settings["SCRATCH_MIB"] = 384
        if args.experts == "disk":
            settings.update(DISK_CACHE_MIB=1024, DISK_EMBEDDING_CACHE_MIB=128,
                            HOST_EXPERT_BACKING=1, EXPERT_BACKING_SLOTS=64)
        else:
            settings.update(HOST_EXPERT_BACKING=0, EXPERT_BACKING_SLOTS=0)
        env = os.environ.copy()
        env["MILLIE_YARN_FACTOR"] = str(args.yarn_factor)
        if args.experts == "ram":
            for option in ("DISK_CACHE_MIB", "DISK_EMBEDDING_CACHE_MIB", "DISK_BLOCK_KIB", "DISK_TRANSFER_MIB"):
                env.pop("MILLIE_VULKAN_" + option, None)
        # Explicit launcher choices own these settings. Direct binary users can set each independently.
        env.update({"MILLIE_VULKAN_"+key: str(value) for key, value in settings.items()})
        policy = assets / ("release-sampling-policy.json" if q3 else "ternary-sampling-policy.json")
        command = [server, args.device, weights, model_dir, share/"shaders", tokenizer, template,
                   policy, args.context, batch, 2, args.port, *profile]
        if system == "Windows":
            try:
                return subprocess.call(list(map(str, command)), env=env)
            except KeyboardInterrupt:
                return 130
        os.execve(server, list(map(str, command)), env)
    if args.resident_tokens is None and args.bias_std is None:
        profile = []  # Let the Apple engine choose its normal profile.
    residents = args.resident_experts if args.resident_experts is not None else (32 if variant == "Q3" else 48)
    if not 10 <= residents <= 512 or not math.isfinite(args.expert_bias) or args.expert_bias < 0:
        parser.error("Use 10..512 resident experts and a finite, nonnegative expert bias.")
    with tempfile.TemporaryDirectory(prefix="millie-chat-") as scratch:
        command = [server, weights, assets, tokenizer, template, scratch, variant.lower(),
                   args.yarn_factor, args.port, args.attention, *profile, "--expert-profile", residents, args.expert_bias]
        child = subprocess.Popen(list(map(str, command)))
        def terminate(signum, frame):
            child.terminate()
        signal.signal(signal.SIGTERM, terminate)
        try:
            return child.wait()
        except KeyboardInterrupt:
            child.terminate()
            return child.wait()


if __name__ == "__main__":
    raise SystemExit(main())
