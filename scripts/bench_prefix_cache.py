#!/usr/bin/env python3
"""Measure cold prompts and one-token extensions on a local Qwen4 HTTP server."""

import argparse
import json
from urllib.request import Request, urlopen


def document(count):
    topics = ("storage", "network", "compute", "logging", "memory", "rendering", "database")
    lines = [f"Report {count} on service performance."]
    for i in range(count):
        topic = topics[(i + count) % len(topics)]
        latency = (73 * i + count) % 200 + 1
        load = (13 * i + count) % 90 + 10
        lines.append(
            f"At sample {i}, the {topic} service recorded a median latency of {latency} ms "
            f"at {load}% utilization. The team checked queue depth and compared this "
            "measurement with the previous release under the same load."
        )
    lines.append("Summarize the performance trends and recommend three further experiments.\n\nSummary\n")
    return "\n".join(lines)


def measure(port):
    url = f"http://127.0.0.1:{port}/v1"

    def complete(prompt):
        payload = dict(prompt=prompt, max_tokens=96, temperature=0.7, top_p=0.8,
                       top_k=20, presence_penalty=1.5, use_prefix_cache=True, seed=42)
        request = Request(url + "/completions", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=180) as response:
            return json.load(response)

    complete(document(24))  # Warm up the engine before measuring cold prefixes.
    for count in (11, 23, 47, 96, 184, 370, 744):
        prompt = document(count)
        first, repeat = complete(prompt), complete(prompt + "The")
        cold, warm = first["timings"], repeat["timings"]
        n = first["usage"]["prompt_tokens"]
        if (cold["prefilled_tokens"] != n or warm["prefilled_tokens"] != 1
                or repeat["usage"]["prompt_tokens_details"]["cached_tokens"] != n):
            raise RuntimeError("Expected a cold prefix and a full cache hit. Use a fresh server.")
        yield dict(tokens=n, cold_ms=cold["ttft_ms"], warm_ms=warm["ttft_ms"],
                   decode_tps=cold["decode_tok_s"], tier=warm["cache_tier"])
    with urlopen(url + "/metrics", timeout=10) as response:
        metrics = json.load(response)
    yield dict(restore_ms=metrics["prefix_cache"]["avg_restore_ms"],
               engram_hit_pct=metrics["engram_cache"]["hit_rate_pct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    for row in measure(parser.parse_args().port):
        print(json.dumps(row), flush=True)
