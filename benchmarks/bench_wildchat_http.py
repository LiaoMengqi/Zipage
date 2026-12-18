"""WildChat HTTP serving benchmark for Zipage (OpenAI-compatible).

Reads a local WildChat parquet shard, selects first-turn user prompts, and
runs two staggered waves so later prefill steps overlap running decodes.
Use with/without --enable-mixed-chunk to compare mixed scheduling.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import time
import urllib.request

import pyarrow.parquet as pq


def _http(base, method, path, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        base + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode())


def _wait_running(base, minimum, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        _, stats = _http(base, "GET", "/stats", timeout=10)
        if int((stats.get("scheduler") or {}).get("running_seqs", 0)) >= minimum:
            return
        time.sleep(0.02)


def _stream_chat(base, body, timeout=900):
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


def load_prompts(path, count):
    parquet = pq.ParquetFile(path)
    prompts = []
    for batch in parquet.iter_batches(batch_size=256, columns=["conversation"]):
        for conv in batch.to_pydict()["conversation"]:
            if not conv or len(prompts) >= count:
                continue
            turn = conv[0]
            if turn.get("role") != "user":
                continue
            if turn.get("language") not in ("English", "Chinese"):
                continue
            if bool(turn.get("redacted")) or bool(turn.get("toxic")):
                continue
            text = (turn.get("content") or "").strip()
            if text:
                prompts.append(text)
        if len(prompts) >= count:
            break
    random.Random(0).shuffle(prompts)
    # Use the longest prompts first so the prefill workload is representative.
    prompts.sort(key=len, reverse=True)
    return prompts[:count]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="benchmarks/data/wildchat-train-00000-of-00086.parquet",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen3.5-9B")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--wave", type=int, default=4)
    parser.add_argument("--wave-max-tokens", type=int, default=256)
    parser.add_argument("--rest-max-tokens", type=int, default=64)
    parser.add_argument("--ignore-eos", action="store_true", default=True)
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    prompts = load_prompts(args.dataset, args.requests)
    if len(prompts) < args.requests:
        raise SystemExit(f"only found {len(prompts)} prompts")

    def ask(i, text, max_tokens):
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "ignore_eos": args.ignore_eos,
            "stream": args.stream,
        }
        if args.stream:
            status, ttft, chunks, elapsed = _stream_chat(base, body)
            return {
                "status": status,
                "latency_s": elapsed,
                "ttft_s": ttft,
                "chunks": chunks,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
        t0 = time.perf_counter()
        status, payload = _http(base, "POST", "/v1/chat/completions", body)
        elapsed = time.perf_counter() - t0
        usage = payload.get("usage") or {}
        return {
            "status": status,
            "latency_s": elapsed,
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        }

    ask(-1, "hello", 2)
    _http(base, "POST", "/reset", {})
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(args.requests, 32) + 4
    ) as pool:
        first = [
            pool.submit(ask, i, prompts[i], args.wave_max_tokens)
            for i in range(args.wave)
        ]
        _wait_running(base, min(2, args.wave), 120)
        rest = [
            pool.submit(ask, i, prompts[i], args.rest_max_tokens)
            for i in range(args.wave, args.requests)
        ]
        results = [f.result() for f in first + rest]
    wall = time.perf_counter() - started
    _, after = _http(base, "GET", "/stats")
    timings = after.get("timings") or {}
    statuses = [r["status"] for r in results]
    latencies = sorted(r["latency_s"] for r in results)
    latency_stats = after.get("latency") or {}
    if args.stream:
        output_tokens = int(latency_stats.get("generation_tokens_total", 0) or 0)
        input_tokens = int(latency_stats.get("prompt_tokens_total", 0) or 0)
    else:
        output_tokens = sum(r["completion_tokens"] for r in results)
        input_tokens = sum(r["prompt_tokens"] for r in results)
    ttfts = sorted(
        r["ttft_s"] for r in results if r.get("ttft_s") is not None
    )
    summary = {
        "workload": {
            "dataset": args.dataset,
            "requests": args.requests,
            "wave": args.wave,
            "wave_max_tokens": args.wave_max_tokens,
            "rest_max_tokens": args.rest_max_tokens,
            "ignore_eos": args.ignore_eos,
            "prompt_chars_min": min(len(p) for p in prompts),
            "prompt_chars_median": sorted(len(p) for p in prompts)[len(prompts) // 2],
            "prompt_chars_max": max(len(p) for p in prompts),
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
