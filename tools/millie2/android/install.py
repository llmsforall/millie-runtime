"""Install a compact Millie 2 model in a new shell-readable directory on REDMAGIC."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, help="NX819J adb serial")
    parser.add_argument("--adb", default="adb")
    parser.add_argument("--quant", required=True, choices=["q3", "ternary"])
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--remote", required=True, help="New directory directly under /data/local/tmp")
    args = parser.parse_args()
    if not re.fullmatch(r"/data/local/tmp/[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.remote):
        parser.error("--remote must name a new directory directly under /data/local/tmp")
    root = Path(__file__).resolve().parent
    package = root.parents[2]
    release = json.loads((root / "install-models.json").read_text())[args.quant]
    sources = {
        "model.gguf": args.model_dir / release["filename"],
        "manifest.json": args.model_dir / "manifest.json",
        "mtp/manifest.json": args.model_dir / "mtp/manifest.json",
        "mtp/weights.bin": args.model_dir / "mtp/weights.bin",
        "prepack": package / "bin" / ("millie-prepack-" + args.quant),
        "compact": package / "bin/millie-compact",
    }
    for file in sources.values():
        if not file.is_file():
            parser.error(f"Missing {file}")
    manifest = sources["manifest.json"].read_bytes()
    if hashlib.sha256(manifest).hexdigest() != release["download_sha256"]["manifest.json"]:
        parser.error("The manifest does not match the selected release model")
    if sources["model.gguf"].stat().st_size != json.loads(manifest)["file_bytes"]:
        parser.error("The downloaded GGUF has the wrong size")
    adb = [args.adb, "-s", args.device]

    def shell(*args, capture=False, data=None):
        return subprocess.run([*adb, "shell", "-T", shlex.join(map(str, args))],
                              input=data, text=True, check=True,
                              stdout=subprocess.PIPE if capture else None).stdout

    if shell("getprop", "ro.product.model", capture=True).strip() != "NX819J":
        parser.error("Select the REDMAGIC NX819J")
    if shell("sh", "-c", f"if [ -e {args.remote} ] || [ -L {args.remote} ]; then echo exists; fi", capture=True).strip():
        parser.error("Destination already exists. Reuse the installed model or choose a new directory")
    stage = PurePosixPath("/data/local/tmp") / ("millie-install-" + uuid4().hex)
    free = int(shell("df", "-k", "/data/local/tmp", capture=True).splitlines()[-1].split()[-3]) * 1024
    required = sum(p.stat().st_size for p in sources.values()) + release["prepack_bytes"]
    required += sum(p.stat().st_size for p in (package / "lib").iterdir() if p.is_file())
    if free < required:
        parser.error(f"Installation needs {required:,} bytes before compaction; {free:,} available")

    def verify(checksums):
        checks = "".join(f"{digest}  {name}\n" for name, digest in checksums.items())
        shell("sh", "-c", f"cd {stage} && sha256sum -c -", data=checks)

    print(f"Staging in {stage}", flush=True)
    shell("mkdir", "-m", "700", stage)
    try:
        shell("mkdir", stage / "mtp", stage / "lib")
        for name, file in sources.items():
            subprocess.run([*adb, "push", str(file), str(stage / name)], check=True)
        subprocess.run([*adb, "push", str(package / "lib") + "/.", str(stage / "lib") + "/"], check=True)
        print("Verifying the model, manifest and MTP head on the phone...", flush=True)
        verify(release["download_sha256"])
        shell("chmod", "755", stage / "prepack", stage / "compact")
        print("Converting experts for Hexagon...", flush=True)
        shell("env", f"LD_LIBRARY_PATH={stage}/lib", f"ADSP_LIBRARY_PATH={stage}/lib",
              stage / "prepack", stage / "model.gguf", stage / "manifest.json", stage / "experts")
        print("Verifying the complete Hexagon expert pack...", flush=True)
        verify({"experts.bin": release["prepack_sha256"]})
        print("Reclaiming duplicate expert blocks and verifying the compact model...", flush=True)
        shell("sh", "-c", f"cd {stage} && ./compact")
        verify({"model.gguf": release["compact_sha256"]})
        shell("rm", stage / "compact", stage / "prepack")
        shell("mv", "-nT", stage, args.remote)
        shell("test", "!", "-e", stage)
    finally:
        try:
            shell("rm", "-rf", stage)
        except (OSError, subprocess.CalledProcessError):
            print(f"Reconnect the device and remove the incomplete staging directory {stage}", file=sys.stderr)
    print("Installed at", args.remote)
    shell("du", "-sk", args.remote)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Installation failed: {error}")
