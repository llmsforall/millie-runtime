#!/usr/bin/env python3
"""Create an iPhone example manifest from a public Hugging Face model repo."""
import argparse
import json
import re
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repo", help="Hugging Face repository as owner/model")
parser.add_argument("--backend", required=True, choices=("q3", "ternary", "flash"))
parser.add_argument("--entry", required=True, help="GGUF to open, or the first GGUF shard")
parser.add_argument("--draft", help="Compatible Flash draft model in the same repository")
parser.add_argument("--hyperconnections", choices=("bf16", "q8"))
args = parser.parse_args()
if args.backend != "flash" and (args.draft or args.hyperconnections):
    parser.error("Draft models and hyperconnection precision require the Flash backend")
repo = args.repo.removeprefix("https://huggingface.co/").rstrip("/")
if not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", repo, re.ASCII):
    parser.error("Expected one public Hugging Face repository")
with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=30) as response:
    source = json.load(response)

files = [args.entry]
if args.backend == "flash":
    shard = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", args.entry)
    if shard:
        prefix, total = shard.groups()
        files = [f"{prefix}-{part:05d}-of-{total}.gguf" for part in range(1, int(total) + 1)]
    files.append("flash-router.bin")
artifacts = {item["rfilename"]: item for item in source["siblings"]}
manifest = {"repo": source["id"], "revision": source["sha"],
            "backend": args.backend, "entry": args.entry, "files": []}
if args.draft:
    if args.draft in files:
        parser.error("The draft must be a separate model file")
    files.append(args.draft)
    manifest["draft"] = args.draft
if args.hyperconnections:
    manifest["hyperconnections"] = args.hyperconnections
for name in files:
    file = artifacts.get(name)
    if not file or not file.get("lfs", {}).get("sha256") or not file.get("size"):
        parser.error(f"Missing a pinned file or its SHA-256: {name}")
    manifest["files"].append({"name": name, "bytes": file["size"], "sha256": file["lfs"]["sha256"]})
print(json.dumps(manifest, indent=2))
