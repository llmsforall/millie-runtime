#!/usr/bin/env python3
"""Exercise the iPhone Serve API against an installed model."""
import argparse
import json
import urllib.request
import uuid

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base_url", help="Serve URL ending in /v1")
parser.add_argument("key", help="Temporary API key shown on the iPhone")
parser.add_argument("--short", action="store_true", help="Use a short prompt for a quick smoke test")
args = parser.parse_args()
base = args.base_url.rstrip("/")
headers = {"Authorization": "Bearer " + args.key, "Content-Type": "application/json"}


def request(path, body=None, method=None):
    data = None if body is None else json.dumps(body).encode()
    return urllib.request.urlopen(urllib.request.Request(base + path, data, headers, method=method), timeout=720)


def generate(history, **settings):
    body = {"model": model, "messages": history, "tools": tools, "stream": True,
            "conversation_id": chat, "max_tokens": 12, "seed": 921, **settings}
    with request("/chat/completions", body) as response:
        usage = None
        done = False
        for line in response:
            if not line.startswith(b"data: "):
                continue
            item = line[6:].strip()
            if item == b"[DONE]":
                done = True
                break
            event = json.loads(item)
            if "usage" in event:
                usage = event["usage"]
    if not done or usage is None:
        raise RuntimeError("Generation ended without final usage")
    return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]


def report(label, usage):
    print(f"{label}: {usage[1]} of {usage[0]} prompt tokens cached", flush=True)


with request("/models") as response:
    model = json.load(response)["data"][0]["id"]
chat = "tutorial-check-" + uuid.uuid4().hex
tools = [{"type": "function", "function": {"name": "read_sensor",
          "parameters": {"type": "object", "properties": {"room": {"type": "string"}}}}}]
cases = 4 if args.short else 360
rows = "\n".join(
    f"Record {i}: Room {i % 19 + 1} reported {18 + i % 7} degrees. "
    f"The technician inspected zone {i % 13 + 1} and logged batch {i * 103 + 7}."
    for i in range(cases)
)
messages = [{"role": "system", "content": "Give concise answers grounded in the facility report."},
            {"role": "user", "content": "Review the facility report.\n" + rows}]
try:
    cold = generate(messages)
    report("Cold request", cold)
    for index in range(3):
        call_id = f"call_{index}"
        messages.extend([
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": call_id, "type": "function",
                            "function": {"name": "read_sensor", "arguments": json.dumps({"room": f"Zone {index}"})}}]},
            {"role": "tool", "tool_call_id": call_id, "content": f"Zone {index} measures {20 + index} degrees."}
        ])
        warm = generate(messages)
        report(f"Tool result {index + 1}", warm)
        assert warm[1] >= cold[0] - 16, "Long prefix was lost during tool calls"
    messages.extend([{"role": "assistant", "content": "I reviewed the readings."},
                     {"role": "user", "content": "Summarize the most recent sensor readings."}])
    bypass = generate(messages, cache_control="off")
    report("Bypass", bypass)
    assert bypass[1] == 0
    retained = generate(messages)
    report("After bypass", retained)
    assert retained[1] >= warm[1]
    refreshed = generate(messages, cache_control="refresh")
    report("Refresh", refreshed)
    assert refreshed[1] == 0
    messages.extend([{"role": "assistant", "content": "The readings are stable."},
                     {"role": "user", "content": "Give me the temperature range."}])
    after_refresh = generate(messages)
    report("After refresh", after_refresh)
    assert after_refresh[1] >= cold[0] - 16
    with request("/conversations/" + chat, method="DELETE") as response:
        assert json.load(response)["deleted"]
    with request("/conversations/" + chat) as response:
        assert not json.load(response)["cached"]
    cleared = generate(messages)
    report("After deletion", cleared)
    assert cleared[1] < cold[0] - 16 or (args.short and cleared[1] < warm[1])
finally:
    with request("/conversations/" + chat, method="DELETE"):
        pass
