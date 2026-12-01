"""Run Millie 2 on an adb-connected RedMagic with model assets staged on-device."""

import argparse
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--device", help="adb device serial")
    parser.add_argument("--remote-model", required=True)
    parser.add_argument("--remote-manifest", required=True)
    parser.add_argument("--remote-libraries", required=True)
    parser.add_argument("--quant", choices=["q3", "ternary"], default="q3")
    parser.add_argument("--remote-prepack", required=True)
    parser.add_argument("--remote-mtp-assets")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", type=Path)
    parser.add_argument("--stream-attention", action="store_true")
    parser.add_argument("--yarn-factor", type=int, choices=(1, 2, 4), default=1,
                        help="RoPE scaling factor, independent of streamed attention")
    prefix = parser.add_mutually_exclusive_group()
    prefix.add_argument("--remote-prefix", help="An imported iPhone streaming prefix on the device")
    prefix.add_argument("--remote-native-prefix", help="A RedMagic Q3 prefix created with --save-native-prefix")
    parser.add_argument("--save-native-prefix", help="Destination for a new RedMagic Q3 prefix")
    parser.add_argument("--remote-decode-gate", type=PurePosixPath,
                        help="Pause timed Q3 decoding until this device file exists")
    parser.add_argument("--redmagic-fast-selectors", action="store_true",
                        help="Pin imported Q3 prefix selection to cores 3–7 on the NX819J")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    prompt = args.prompt or root.parent / "apple/assets/smoke-prompt.json"
    if (args.remote_prefix or args.remote_native_prefix) and not args.prompt:
        parser.error("Prefix reuse requires a matching full --prompt fixture")
    if args.quant == "ternary" and (args.remote_native_prefix or args.save_native_prefix):
        parser.error("Native prefix save and restore require Q3")
    if args.remote_decode_gate and (args.quant != "q3" or not args.remote_decode_gate.is_absolute()):
        parser.error("The decode gate requires Q3 and an absolute device path")
    if args.redmagic_fast_selectors and (args.quant != "q3" or not args.remote_prefix):
        parser.error("Fast selectors require Q3 and an imported streaming prefix")
    if not args.runner.is_file() or not prompt.is_file():
        parser.error("The runner and prompt fixture must exist")
    if args.output.exists():
        parser.error("The output file already exists")
    max_steps = 512 if args.quant == "ternary" else 4096
    if not 1 <= args.steps <= max_steps:
        parser.error(f"--steps must be between 1 and {max_steps}")

    adb = [args.adb]
    if args.device:
        adb += ["-s", args.device]

    remote = PurePosixPath("/data/local/tmp") / f"millie2-{uuid4().hex}"
    profile = json.loads((root / f"{args.quant}-profile.json").read_text())
    profile.update(
        MILLIE_YARN_FACTOR=str(args.yarn_factor),
        LD_LIBRARY_PATH=args.remote_libraries,
        ADSP_LIBRARY_PATH=args.remote_libraries,
        MILLIE_HEXAGON_DISK_KV_DIR=str(remote / "kv"),
    )
    prepack_flag = "MILLIE_HEXAGON_PREPACKED_EXPERTS" if args.quant == "ternary" else "MILLIE_Q3_NATIVE_PREPACK"
    profile[prepack_flag] = args.remote_prepack
    if (args.stream_attention or args.remote_prefix or args.remote_native_prefix or args.save_native_prefix) and args.quant == "q3":
        overrides = json.loads((root / "q3-streaming-overrides.json").read_text())
        profile.update(overrides)
    if args.remote_prefix:
        profile["MILLIE_IPHONE_PREFIX"] = args.remote_prefix
        if args.quant == "q3":
            # Imported Q3 prefixes use the three-layer early-selection path
            # exercised by the REDMAGIC million-token benchmark.
            profile.pop("MILLIE_Q3_SOURCE_KV", None)
            profile.update(
                MILLIE_KV_PREFETCH_LEAD="3",
                MILLIE_KV_GPU_RESIDENT_SCORES="1",
                MILLIE_KV_AIO_DEPTH="32",
                MILLIE_KV_AIO_STRATEGY="rolling",
                MILLIE_DISK_KV_IO_THREADS="4",
                MILLIE_Q3_GREEDY_PREFILL_CHUNK="1",
            )
            if args.redmagic_fast_selectors:
                profile.update(MILLIE_KV_SELECTOR_THREADS="5", MILLIE_KV_SELECTOR_POOL_MASK="f8")
        elif args.remote_mtp_assets:
            # Match the draft head used for the Ternary million-token benchmark.
            profile["MILLIE_MTP_VOCAB_PREFIX"] = "131072"
    if args.remote_native_prefix:
        profile["MILLIE_Q3_DISK_PREFIX_LOAD"] = args.remote_native_prefix
    if args.save_native_prefix:
        profile["MILLIE_Q3_DISK_PREFIX_SAVE"] = args.save_native_prefix
    if args.remote_decode_gate:
        profile["MILLIE_BENCH_DECODE_GATE"] = str(args.remote_decode_gate)
    if args.remote_mtp_assets:
        profile.pop("MILLIE_Q3_DIRECT_SERIAL", None)

    def shell(*command):
        subprocess.run([*adb, "shell", shlex.join(map(str, command))], check=True)

    shell("mkdir", remote)
    try:
        shell("mkdir", remote / "kv")
        subprocess.run([*adb, "push", str(args.runner), str(remote / "millie-run")], check=True)
        subprocess.run([*adb, "push", str(prompt), str(remote / "prompt.json")], check=True)
        shell("chmod", "755", remote / "millie-run")
        shell(
            "env",
            *(f"{key}={value}" for key, value in profile.items()),
            remote / "millie-run",
            args.remote_model,
            args.remote_manifest,
            args.remote_mtp_assets or "-",
            remote / "prompt.json",
            "1.5",
            args.steps,
            "mtp" if args.remote_mtp_assets else "serial",
            remote / "result.json",
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([*adb, "pull", str(remote / "result.json"), str(args.output)], check=True)
    finally:
        try:
            shell("rm", "-rf", remote)
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"Could not remove device scratch {remote}: {error}", file=sys.stderr)



if __name__ == "__main__":
    main()
