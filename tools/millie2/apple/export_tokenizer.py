"""Build the chat server's BPE tables from the release tokenizer."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.tokenizer.read_text(encoding="utf-8"))
    model = config["model"]
    pretokenizers = config["pre_tokenizer"]["pretokenizers"]
    if model["type"] != "BPE" or pretokenizers[-1]["type"] != "ByteLevel":
        parser.error("Expected the Millie ByteLevel BPE tokenizer")

    # ByteLevel maps byte values to printable code points for the BPE merges.
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    byte_order = printable + [value for value in range(256) if value not in printable]
    codepoints = printable + list(range(256, 256 + 256 - len(printable)))
    symbols = dict(zip(byte_order, map(chr, codepoints)))
    inverse_symbols = {symbol: value for value, symbol in symbols.items()}
    vocab = model["vocab"]
    merges = []
    for pair in model["merges"]:
        left, right = pair.split(" ") if isinstance(pair, str) else pair
        merges.append([vocab[left], vocab[right], vocab[left + right]])
    specials = {token["content"]: token["id"] for token in config["added_tokens"]}
    token_ids = vocab | specials
    pieces = [""] * (max(token_ids.values()) + 1)
    for piece, token_id in token_ids.items():
        raw = (bytes(inverse_symbols[char] for char in piece)
               if all(char in inverse_symbols for char in piece) else piece.encode())
        pieces[token_id] = raw.hex()

    args.output.mkdir(parents=True, exist_ok=True)
    tables = {
        "pattern": pretokenizers[0]["pattern"]["Regex"],
        "bytes": [vocab[symbols[byte]] for byte in range(256)],
        "merges": merges,
        "specials": specials,
    }
    (args.output / "demo-tokenizer.json").write_text(json.dumps(tables, separators=(",", ":")), encoding="utf-8")
    (args.output / "vocab-bytes.json").write_text(json.dumps(pieces, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
