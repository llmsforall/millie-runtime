"""Run the optimized Mac Millie 2 engine with a recorded sampling profile."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--quant", choices=["q3", "ternary"], default="q3")
    parser.add_argument("--yarn-factor", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--profile", choices=["baseline", "optimized"], default="optimized")
    parser.add_argument("--fixture", type=Path, default=root / "assets/smoke-prompt.json")
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--output", type=Path, help="Report path prefix")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--hot", type=int, help="Resident experts per layer")
    parser.add_argument("--bias", type=float, help="Resident expert bias")
    parser.add_argument("--chunk", type=int, help="Prefill chunk size")
    parser.add_argument("--mode", choices=["sampled", "forced"], default="sampled")
    parser.add_argument("--wire-gpu", action="store_true")
    parser.add_argument("--teacher-logits", type=Path, help="Teacher NPY for fixed-history replay")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--capture", action="store_true", help="Write full-vocabulary FP32 logits")
    parser.add_argument("--state-hash", action="store_true")
    args = parser.parse_args()

    if args.teacher_logits and (args.mode != "forced" or not args.teacher_logits.is_file()):
        parser.error("--teacher-logits requires --mode forced and an existing NPY")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be a uint32")
    if not 1 <= args.steps <= 4096:
        parser.error("--steps must be between 1 and 4096")

    ternary = args.quant == "ternary"
    assets = args.assets or root / ("assets-ternary" if ternary else "assets")
    policy = root / ("ternary-sampling-policy.json" if ternary else "release-sampling-policy.json")
    profile = "mac-optimized-profile.json" if args.profile == "optimized" and not ternary else "phone-validated-profile.json"
    config = json.loads((root / profile).read_text())
    hot = args.hot if args.hot is not None else (48 if ternary else config["hot"])
    bias = args.bias if args.bias is not None else config["bias"]
    chunk = args.chunk if args.chunk is not None else config["prefill_chunk"]
    if not 10 <= hot <= 512 or not 1 <= chunk <= 4096 or not math.isfinite(bias) or bias < 0:
        parser.error("Invalid resident expert count, bias, or prefill chunk")
    for path in (args.runner, args.model, args.fixture, assets / "manifest.json"):
        if not path.is_file():
            parser.error(f"Missing {path}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.output or Path.cwd() / "results" / f"run-{stamp}").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if any(Path(f"{output}{suffix}").exists() for suffix in [".json", ".stdout", ".log", ".f32"]):
        parser.error("Output prefix already exists")

    experiment_prefixes = (
        "Q3_", "MAC_", "BENCH_", "SWE_", "VERIFY_", "LAYER_", "MLX_", "MILLIE_", "KV_", "NATIVE_",
    )
    environment = {key: value for key, value in os.environ.items() if not key.startswith(experiment_prefixes)}
    environment.update(
        (key, value) for key, value in config["environment"].items() if not ternary or not key.startswith("Q3_")
    )
    environment["MILLIE_YARN_FACTOR"] = str(args.yarn_factor)
    if args.wire_gpu:
        environment["MAC_GPU_WIRED_LIMIT"] = "auto"
    if args.teacher_logits:
        environment["MAC_TEACHER_LOGITS"] = str(args.teacher_logits.resolve())
    if args.capture:
        environment["MAC_CAPTURE"] = "1"
    if args.state_hash:
        environment["MAC_STATE_HASH"] = "1"

    command = [
        args.runner.resolve(), args.model.resolve(), assets.resolve(), args.fixture.resolve(),
        output, args.steps, chunk, hot, bias, args.mode, policy, args.seed,
    ]
    print(f"Running {args.quant} with {hot} resident experts, bias {bias}, chunk {chunk}, {args.mode}", flush=True)
    log = Path(f"{output}.log")
    with log.open("x") as stderr, Path(f"{output}.stdout").open("x") as stdout:
        result = subprocess.run(list(map(str, command)), env=environment, stdout=stdout, stderr=stderr)
    if result.returncode:
        print(log.read_text()[-6000:], file=sys.stderr)
        raise SystemExit(result.returncode)

    report_path = Path(f"{output}.json")
    report = json.loads(report_path.read_text())
    keys = [
        "model_sha256", "prompt_tokens", "prefill_seconds", "prefill_tps",
        "completed_decode_tokens", "decode_tps", "warm_decode_tps", "peak_sampled_footprint_bytes",
    ]
    print(json.dumps({key: report[key] for key in keys if key in report}, indent=2))
    print("Report:", report_path)


if __name__ == "__main__":
    main()
