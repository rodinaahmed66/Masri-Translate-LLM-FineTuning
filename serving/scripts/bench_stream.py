"""Measure vLLM time to first token and time between tokens.

Run it where vLLM is running, for example inside the Kaggle notebook:

    python serving/scripts/bench_stream.py
    python serving/scripts/bench_stream.py --runs 5 --text "The weather is nice today."

The script calls /v1/chat/completions with stream=true and reports, for each
run, the time to first token (TTFT), the mean gap between tokens, and tokens
per second. It uses the same prompt as the API gateway.
"""

import argparse
import json
import statistics
import time

import requests

INSTRUCTION = "Translate the following English text into Egyptian Arabic"


def stream_once(url: str, model: str, text: str, max_tokens: int):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"{INSTRUCTION}\n{text}"}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
    }

    t0 = time.perf_counter()
    first_at = None
    last_at = None
    gaps = []
    tokens = 0

    with requests.post(url, json=payload, stream=True, timeout=120) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue

            data = line[6:].strip()
            if data == "[DONE]":
                break

            try:
                delta = json.loads(data)["choices"][0]["delta"].get("content")
            except (KeyError, IndexError, TypeError, ValueError):
                continue

            if not delta:
                continue

            now = time.perf_counter()
            if first_at is None:
                first_at = now
            else:
                gaps.append(now - last_at)
            last_at = now
            tokens += 1

    total = time.perf_counter() - t0
    ttft = first_at - t0 if first_at is not None else float("nan")
    gap = statistics.mean(gaps) if gaps else float("nan")
    speed = (tokens - 1) / (last_at - first_at) if tokens > 1 else float("nan")
    return ttft, gap, speed, total, tokens


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = round(q / 100 * (len(ordered) - 1))
    return ordered[index]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default="http://localhost:8080/v1/chat/completions",
        help="vLLM chat completions endpoint",
    )
    parser.add_argument("--model", default="masri", help="served model name")
    parser.add_argument(
        "--text",
        default="Where is the nearest pharmacy?",
        help="English text to translate",
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    ttfts = []
    gaps = []
    speeds = []

    for run in range(1, args.runs + 1):
        ttft, gap, speed, total, tokens = stream_once(
            args.url, args.model, args.text, args.max_tokens
        )
        ttfts.append(ttft)
        gaps.append(gap)
        speeds.append(speed)
        print(
            f"run {run}: ttft={ttft * 1000:6.0f} ms  "
            f"gap={gap * 1000:5.1f} ms  "
            f"speed={speed:5.1f} tok/s  "
            f"total={total:4.2f} s  tokens={tokens}"
        )

    print()
    print(f"TTFT p50={percentile(ttfts, 50) * 1000:.0f} ms")
    print(f"TTFT p95={percentile(ttfts, 95) * 1000:.0f} ms")
    print(f"time between tokens p50={percentile(gaps, 50) * 1000:.1f} ms")
    print(f"time between tokens p95={percentile(gaps, 95) * 1000:.1f} ms")
    print(f"mean speed={statistics.mean(speeds):.1f} tok/s")


if __name__ == "__main__":
    main()
