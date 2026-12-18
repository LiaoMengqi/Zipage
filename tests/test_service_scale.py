"""Opt-in service-level scale tests.

These start a real ``zipage-serve`` subprocess, drive it through HTTP and are
therefore slow (model load + several requests).  They are skipped by default.

Run them explicitly, e.g. from WSL::

    ZIPAGE_RUN_SCALE_TESTS=1 ZIPAGE_TEST_MODEL=/mnt/e/models/Qwen3.5-9B \
        pytest -q -s tests/test_service_scale.py

Optional environment variables:
    ZIPAGE_SCALE_REQUESTS       concurrent request count (default 24)
    ZIPAGE_SCALE_STARTUP_TIMEOUT  seconds to wait for /health (default 600)
    ZIPAGE_TEST_EXTRA_ARGS      extra arguments appended to zipage-serve
"""

from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ZIPAGE_RUN_SCALE_TESTS") != "1",
    reason=(
        "long-running service-level tests; set ZIPAGE_RUN_SCALE_TESTS=1 "
        "and optionally ZIPAGE_TEST_MODEL to enable"
    ),
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _model_path() -> str | None:
    explicit = os.environ.get("ZIPAGE_TEST_MODEL")
    if explicit:
        return explicit if os.path.isdir(explicit) else None
    for candidate in (
        "/mnt/e/models/Qwen3.5-9B",
        "/mnt/e/models/Qwen3.5-4B",
        "/mnt/e/models/Qwen3-0.6B",
    ):
        if os.path.isdir(candidate):
            return candidate
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http(base: str, method: str, path: str, body: dict | None = None, timeout: float = 300):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(
        base + path, data=data, method=method, headers=headers
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8", errors="replace")
            try:
                return response.status, json.loads(payload)
            except Exception:
                return response.status, payload
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def _stats(base: str) -> dict:
    status, payload = _http(base, "GET", "/stats", timeout=10)
    assert status == 200, payload
    assert isinstance(payload, dict)
    return payload


def _reset(base: str) -> None:
    status, payload = _http(base, "POST", "/reset", {}, timeout=30)
    assert status == 200, payload
    assert isinstance(payload, dict) and payload.get("reset") is True


@pytest.fixture(scope="module")
def zipage_service(tmp_path_factory):
    model = _model_path()
    if not model:
        pytest.skip("set ZIPAGE_TEST_MODEL to a local model directory")
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    log_dir = tmp_path_factory.mktemp("zipage-scale")
    server_log = log_dir / "server.log"
    args = [
        sys.executable,
        "-m",
        "zipage.serve_cli",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--cuda-graph",
        "--mtp",
        "--enable-prefix-cache",
    ]
    extra = os.environ.get("ZIPAGE_TEST_EXTRA_ARGS")
    if extra:
        args.extend(shlex.split(extra))
    log_handle = open(server_log, "w", encoding="utf-8")
    proc = subprocess.Popen(
        args,
        cwd=str(_REPO_ROOT),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    timeout = float(os.environ.get("ZIPAGE_SCALE_STARTUP_TIMEOUT", "600"))
    deadline = time.time() + timeout
    try:
        while time.time() < deadline:
            if proc.poll() is not None:
                log_handle.flush()
                tail = server_log.read_text(errors="replace")[-4000:]
                pytest.fail(
                    f"zipage-serve exited during startup (code {proc.returncode}):\n{tail}"
                )
            try:
                status, payload = _http(base, "GET", "/health", timeout=2)
                if status == 200 and isinstance(payload, dict) and payload.get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            pytest.fail(
                f"zipage-serve did not become healthy in {timeout:.0f}s; "
                f"log:\n{server_log.read_text(errors='replace')[-4000:]}"
            )
        yield {"base": base, "model": model}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
        log_handle.close()


def test_service_prefix_cache_reset_and_reuse(zipage_service):
    base = zipage_service["base"]
    model = zipage_service["model"]
    _reset(base)

    system = "You are a concise assistant. " * 40
    tools = [
        {
            "name": "read_file",
            "description": "Read a file from disk.",
            "input_schema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        }
    ]

    def ask(user: str) -> dict:
        status, payload = _http(
            base,
            "POST",
            "/v1/messages",
            {
                "model": model,
                "system": system,
                "tools": tools,
                "messages": [{"role": "user", "content": user}],
                "max_tokens": 4,
                "temperature": 0,
                "stream": False,
            },
            timeout=300,
        )
        assert status == 200, payload
        return payload

    first = ask("Reply with: ALPHA")
    assert isinstance(first, dict) and first.get("content")
    second = ask("Reply with: BETA")
    assert isinstance(second, dict) and second.get("content")
    deadline = time.time() + 30
    while time.time() < deadline:
        memory = (_stats(base).get("memory") or {})
        if int(memory.get("cpu_entries", 0) or 0) >= 1:
            break
        time.sleep(0.25)
    memory = (_stats(base).get("memory") or {})
    assert int(memory.get("cpu_entries", 0) or 0) >= 1, memory
    assert int(memory.get("cpu_used_bytes", 0) or 0) > 0
    assert int(memory.get("cpu_used_bytes", 0) or 0) <= int(memory.get("cpu_budget_bytes", 0) or 0)

    third = ask("Reply with: GAMMA")
    assert isinstance(third, dict) and third.get("content")
    stats = _stats(base)
    timings = stats.get("timings") or {}
    assert int(timings.get("prefix_cache_hits", 0) or 0) >= 1, timings
    assert int(stats.get("latency", {}).get("completed_requests", 0) or 0) >= 3

    _reset(base)
    clean = _stats(base)
    assert int(clean.get("latency", {}).get("completed_requests", 0) or 0) == 0
    assert int(clean.get("scheduler", {}).get("sessions", 0) or 0) == 0
    assert int(clean.get("kv_cache", {}).get("used_pages", 0) or 0) == 0
    assert int((clean.get("memory") or {}).get("cpu_used_bytes", 0) or 0) == 0


def test_service_concurrent_requests_and_health_under_load(zipage_service):
    base = zipage_service["base"]
    model = zipage_service["model"]
    _reset(base)
    count = int(os.environ.get("ZIPAGE_SCALE_REQUESTS", "24"))

    def one(i: int):
        return _http(
            base,
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [
                    {"role": "user", "content": f"Reply with only OK. ({i})"}
                ],
                "max_tokens": 4,
                "temperature": 0,
                "stream": False,
            },
            timeout=600,
        )

    workers = min(max(count, 1), 32)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, range(count)))
    statuses = [status for status, _ in results]
    assert all(status in (200, 429) for status in statuses), statuses
    assert any(status == 200 for status in statuses), statuses

    health_status, health = _http(base, "GET", "/health", timeout=10)
    assert health_status == 200, health
    assert isinstance(health, dict) and health.get("status") == "ok"
    assert health.get("serve_thread_alive") is True
    stats = _stats(base)
    assert stats.get("status") == "ok"
    assert int(stats.get("latency", {}).get("completed_requests", 0) or 0) >= 1
    _reset(base)


@pytest.mark.skipif(
    os.environ.get("ZIPAGE_SCALE_MIXED") != "1",
    reason="set ZIPAGE_SCALE_MIXED=1 and pass --enable-mixed-chunk to test mixed batches",
)
def test_service_mixed_chunk_under_concurrent_load(zipage_service):
    base = zipage_service["base"]
    model = zipage_service["model"]
    _reset(base)
    count = int(os.environ.get("ZIPAGE_SCALE_MIXED_REQUESTS", "32"))
    wave = min(4, count)

    def one(i: int):
        return _http(
            base,
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [
                    {"role": "user", "content": f"Write a short paragraph about topic {i}."}
                ],
                "max_tokens": 48,
                "temperature": 0,
                "stream": False,
            },
            timeout=600,
        )

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(max(count, 1), 32)
    ) as pool:
        first = [pool.submit(one, i) for i in range(wave)]
        deadline = time.time() + 30
        while time.time() < deadline:
            sc = _stats(base).get("scheduler") or {}
            if int(sc.get("running_seqs", 0) or 0) >= 2:
                break
            time.sleep(0.05)
        rest = [pool.submit(one, wave + i) for i in range(count - wave)]
        results = [f.result() for f in first + rest]
    statuses = [status for status, _ in results]
    assert all(status == 200 for status in statuses), statuses
    stats = _stats(base)
    timings = stats.get("timings") or {}
    assert int(timings.get("mixed_steps", 0) or 0) >= 1, timings
    assert int(timings.get("mixed_tokens", 0) or 0) >= 1, timings
    health_status, health = _http(base, "GET", "/health", timeout=10)
    assert health_status == 200, health
    assert isinstance(health, dict) and health.get("status") == "ok"
    _reset(base)
