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


def tokenizer_tables(model_dir, assets, system):
    tokenizer = model_dir / "tokenizer.json"
    digest = hashlib.sha256(tokenizer.read_bytes()).hexdigest()
    if digest != "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3":
        raise ValueError("tokenizer.json differs from the Millie 2 release tokenizer.")
    if system == "Windows":
        cache_root = Path(os.environ.get("LOCALAPPDATA") or Path.home()/"AppData"/"Local")
    elif system == "Darwin":
        cache_root = Path.home()/"Library"/"Caches"
    else:
        cache_root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home()/".cache")
    target = cache_root / "millie-runtime" / "tokenizers" / ("v1-" + digest)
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
        parser.add_argument("--resident-experts", type=int, help="expert slots per layer (Q3 32, Ternary 48)")
        parser.add_argument("--expert-bias", type=float, default=1.5, help="expert admission bias (default 1.5)")
    if system in ("Linux", "Windows"):
        parser.add_argument("--device", type=int, default=0, help="Vulkan device index")
        parser.add_argument("--context", type=int, default=32768, help="allocated context length (default 32768)")
        parser.add_argument("--experts", choices=("disk", "ram"), default="disk", help="backing for streamed experts")
        parser.add_argument("--kv", choices=("host", "gpu"), default="host", help="backing for target keys and values")
        parser.add_argument("--gpu-budget-mib", type=int, help="Vulkan allocation budget in MiB")
    elif system != "Darwin":
        parser.error("The packaged chat server supports macOS, Linux and Windows.")
    args = parser.parse_args()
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
