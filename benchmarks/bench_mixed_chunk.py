"""Reproducible HTTP benchmark for mixed prefill/decode scheduling.

Launches one wave of long-output requests, waits for them to enter decode,
then launches a wave of longer-prompt short-output requests so later prefill
steps overlap with running decodes.  Works against any OpenAI-compatible
Zipage endpoint (run once with --enable-mixed-chunk and once without).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request


def _http_json(base: str, method: str, path: str, body: dict | None = None, timeout: float = 600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        base + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode())


def _wait_running(base: str, minimum: int, timeout: float) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        _, stats = _http_json(base, "GET", "/stats", timeout=10)
        if int((stats.get("scheduler") or {}).get("running_seqs", 0)) >= minimum:
            return
        time.sleep(0.02)


def _stream_chat(base: str, body: dict, timeout: float):
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if obj.get("error"):
                raise RuntimeError(str(obj["error"]))
            choices = obj.get("choices") or []
            if not choices:
                continue
            content = (choices[0].get("delta") or {}).get("content")
            if content:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks += 1
    elapsed = time.perf_counter() - t0
    return resp.status, ttft, chunks, elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen3.5-9B")
    parser.add_argument("--long-requests", type=int, default=4)
    parser.add_argument("--short-requests", type=int, default=24)
    parser.add_argument("--long-prompt-repeats", type=int, default=20)
    parser.add_argument("--short-prompt-repeats", type=int, default=80)
    parser.add_argument("--long-max-tokens", type=int, default=256)
    parser.add_argument("--short-max-tokens", type=int, default=32)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    sentence = "The quick brown fox jumps over the lazy dog. "

    def ask(i: int, repeat: int, max_tokens: int):
        body = {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": f"Request {i}: " + sentence * repeat,
                }
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
            "ignore_eos": True,
            "stream": args.stream,
        }
        if args.stream:
            status, ttft, chunks, elapsed = _stream_chat(base, body, timeout=900)
            return {
                "status": status,
                "latency_s": elapsed,
                "ttft_s": ttft,
                "chunks": chunks,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
        t0 = time.perf_counter()
        status, payload = _http_json(
            base, "POST", "/v1/chat/completions", body, timeout=900
        )
        elapsed = time.perf_counter() - t0
        usage = payload.get("usage") or {}
        return {
            "status": status,
            "latency_s": elapsed,
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(
                usage.get("completion_tokens", 0) or 0
            ),
        }

    # Warm up kernels, then clear all request/cache state.
    ask(-1, 1, 2)
    _http_json(base, "POST", "/reset", {})
    _, before = _http_json(base, "GET", "/stats")
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.long_requests + args.short_requests + 4
    ) as pool:
        long_futs = [
            pool.submit(
                ask,
                i,
                args.long_prompt_repeats,
                args.long_max_tokens,
            )
            for i in range(args.long_requests)
        ]
        _wait_running(base, min(2, args.long_requests), timeout=120)
        short_futs = [
            pool.submit(
                ask,
                1000 + i,
                args.short_prompt_repeats,
                args.short_max_tokens,
            )
            for i in range(args.short_requests)
        ]
        results = [f.result() for f in long_futs + short_futs]
    wall = time.perf_counter() - started
    _, after = _http_json(base, "GET", "/stats")
    timings = after.get("timings") or {}
    statuses = [r["status"] for r in results]
    latency_stats = after.get("latency") or {}
    if args.stream:
        output_tokens = int(latency_stats.get("generation_tokens_total", 0) or 0)
        input_tokens = int(latency_stats.get("prompt_tokens_total", 0) or 0)
    else:
        output_tokens = sum(r["completion_tokens"] for r in results)
        input_tokens = sum(r["prompt_tokens"] for r in results)
    latencies = sorted(r["latency_s"] for r in results)
    ttfts = sorted(
        r["ttft_s"] for r in results if r.get("ttft_s") is not None
    )
    summary = {
        "workload": {
            "long_requests": args.long_requests,
            "short_requests": args.short_requests,
            "long_prompt_repeats": args.long_prompt_repeats,
            "short_prompt_repeats": args.short_prompt_repeats,
            "long_max_tokens": args.long_max_tokens,
            "short_max_tokens": args.short_max_tokens,
        },
        "statuses": statuses,
        "all_ok": all(s == 200 for s in statuses),
        "wall_s": wall,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_tok_s": input_tokens / wall if wall else 0,
        "output_tok_s": output_tokens / wall if wall else 0,
        "latency_p50_s": latencies[len(latencies) // 2],
        "latency_p95_s": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))],
        "max_latency_s": latencies[-1],
        "ttft_p50_s": ttfts[len(ttfts) // 2] if ttfts else None,
        "ttft_p95_s": (
            ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))] if ttfts else None
        ),
        "ttft_max_s": ttfts[-1] if ttfts else None,
        "server_ttft": latency_stats.get("ttft"),
        "mixed_steps": int(timings.get("mixed_steps", 0) or 0),
        "mixed_tokens": int(timings.get("mixed_tokens", 0) or 0),
        "server_timings": {
            k: timings.get(k)
            for k in (
                "mixed_steps",
                "mixed_tokens",
                "decode_sum",
                "prefill_sum",
                "prefill",
                "compress_sum",
            )
            if k in timings
        },
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
