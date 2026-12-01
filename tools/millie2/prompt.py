"""Prepare a Millie 2 token fixture or decode a runner's token report."""

import argparse
import hashlib
import json
from pathlib import Path

TOKENIZER_SHA256 = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    subparsers = parser.add_subparsers(dest="command", required=True)
    encode = subparsers.add_parser("encode")
    encode.add_argument("input", type=Path, help="UTF-8 prompt text file")
    encode.add_argument("output", type=Path)
    encode.add_argument("--chat-template", type=Path, help="Apply the model's Jinja chat template")
    encode.add_argument("--no-thinking", action="store_true")
    decode = subparsers.add_parser("decode")
    decode.add_argument("report", type=Path)
    args = parser.parse_args()

    if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != TOKENIZER_SHA256:
        parser.error("Use the verified Millie 2 tokenizer.json")
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if args.command == "decode":
        report = json.loads(args.report.read_text(encoding="utf-8"))
        report = report.get("case", report)
        tokens = report.get("output", report.get("tokens", report.get("generated")))
        if not isinstance(tokens, list):
            parser.error("The report has no generated token IDs")
        print(tokenizer.decode(tokens, skip_special_tokens=False), end="")
        return

    prompt = args.input.read_text(encoding="utf-8")
    if not prompt.strip():
        parser.error("The prompt is empty")
    if args.no_thinking and args.chat_template is None:
        parser.error("--no-thinking requires --chat-template")
    if args.chat_template:
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(message):
            raise ValueError(message)

        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        template = environment.from_string(args.chat_template.read_text(encoding="utf-8"))
        prompt = template.render(
            messages=[{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=not args.no_thinking,
            tools=None,
            raise_exception=raise_exception,
        )
    tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
    with args.output.open("x", encoding="utf-8") as destination:
        json.dump({"prompt_ids": tokens}, destination)
        destination.write("\n")


if __name__ == "__main__":
    main()
