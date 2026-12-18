"""Monitoring endpoints for Zipage HTTP servers.

Registers:
    GET /stats    JSON snapshot of engine, KV cache, scheduler and active requests
    GET /monitor  Alias of /stats
    GET /metrics  Prometheus text exposition format
"""

from __future__ import annotations

import asyncio
import time

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response


def engine_health(llm) -> dict:
    """Liveness snapshot: an engine whose serve thread died is not healthy."""
    error = getattr(llm, "_serve_error", None)
    thread = getattr(llm, "_serve_thread", None)
    alive = bool(thread is not None and thread.is_alive())
    healthy = bool(error is None and alive)
    return {
        "status": "ok" if healthy else "error",
        "serve_thread_alive": alive,
        "serve_error": str(error) if error else None,
    }


def _safe_list_len(value) -> int:
    try:
        return len(value)
    except Exception:
        return 0


def collect_stats(
    llm,
    model_name: str,
    started_at: float | None = None,
) -> dict:
    """Build a JSON-serializable snapshot of the engine state."""
    if started_at is None:
        started_at = time.time()
    scheduler = getattr(llm, "scheduler", None)
    bm = getattr(scheduler, "block_manager", None)
    model_runner = getattr(llm, "model_runner", None)
    config = getattr(model_runner, "config", None)
    serve_error = getattr(llm, "_serve_error", None)
    serve_thread = getattr(llm, "_serve_thread", None)

    total_pages = _safe_list_len(getattr(bm, "blocks", ()))
    used_pages = _safe_list_len(getattr(bm, "used_block_ids", ()))
    free_pages = _safe_list_len(getattr(bm, "free_block_ids", ()))
    block_size = getattr(bm, "block_size", 0)
    occupancy = (
        round(used_pages / (used_pages + free_pages), 6)
        if (used_pages + free_pages)
        else 0.0
    )

    waiting = getattr(scheduler, "waiting", ())
    running = getattr(scheduler, "running", ())
    request_handles = getattr(llm, "_request_handles", {}) or {}
    sessions = getattr(llm, "_sessions", {}) or {}
    session_active = getattr(llm, "_session_active", {}) or {}
    pending_commands = getattr(llm, "_pending_commands", ()) or ()

    def page_limit(seq):
        if bm is None:
            return None
        try:
            return bm.max_pages_for(seq)
        except Exception:
            return None

    requests_snapshot: list[dict] = []
    try:
        handle_items = list(request_handles.items())
    except Exception:
        handle_items = []
    live_timing = getattr(llm, "live_request_timing", None)
    for request_id, handle in handle_items:
        seq = getattr(handle, "seq", None)
        if seq is None:
            continue
        timing = live_timing(seq) if live_timing is not None else {}
        requests_snapshot.append(
            {
                "request_id": request_id,
                "status": (
                    seq.status.name
                    if hasattr(getattr(seq, "status", None), "name")
                    else str(getattr(seq, "status", ""))
                ),
                "tokens": getattr(seq, "num_tokens", None),
                "prompt_tokens": getattr(seq, "num_prompt_tokens", None),
                "completion_tokens": getattr(seq, "num_completion_tokens", None),
                "kv_len": getattr(seq, "kv_len", None),
                "prefill_pos": getattr(seq, "prefill_pos", None),
                "allocated_pages": len(getattr(seq, "block_table", ()) or ()),
                "page_limit": page_limit(seq),
                "compressed": bool(getattr(seq, "compressed", False)),
                "max_tokens": getattr(seq, "max_tokens", None),
                "session_id": getattr(seq, "session_id", None),
                "ttft_ms": timing.get("ttft_ms"),
                "tpot_ms": timing.get("tpot_ms"),
                "elapsed_ms": timing.get("elapsed_ms"),
            }
        )

    sessions_snapshot: list[dict] = []
    try:
        session_items = list(sessions.items())
    except Exception:
        session_items = []
    for session_id, seq in session_items:
        sessions_snapshot.append(
            {
                "session_id": session_id,
                "active_request_id": session_active.get(session_id),
                "tokens": getattr(seq, "num_tokens", None),
                "kv_len": getattr(seq, "kv_len", None),
                "prefill_pos": getattr(seq, "prefill_pos", None),
                "allocated_pages": len(getattr(seq, "block_table", ()) or ()),
                "page_limit": page_limit(seq),
                "compressed": bool(getattr(seq, "compressed", False)),
            }
        )

    config_snapshot = {}
    if config is not None:
        for field in (
            "max_model_len",
            "kvcache_block_size",
            "num_kvcache_blocks",
            "max_concurrency",
            "max_num_seqs",
            "max_num_batched_tokens",
            "max_cache_blocks_per_seq",
            "dynamic_cache_ratio",
            "min_cache_pages",
            "gpu_memory_utilization",
            "enable_prefix_cache",
            "is_hybrid",
            "fp8_weights",
            "enforce_eager",
            "speculative_tokens",
            "draft_model",
            "use_mtp",
        ):
            if hasattr(config, field):
                value = getattr(config, field)
                if isinstance(value, (int, float, bool, str)) or value is None:
                    config_snapshot[field] = value
        compression = getattr(config, "compression", None)
        if compression is not None:
            for field in (
                "score_window_tokens",
                "use_global_score",
                "use_redundancy",
                "enable_pooling",
                "use_attention_sink",
                "layer_stride",
            ):
                value = getattr(compression, field, None)
                if isinstance(value, (int, float, bool, str)) or value is None:
                    config_snapshot[field] = value

    time_record = getattr(llm, "time_record", {}) or {}
    timings = {}
    try:
        for key, value in dict(time_record).items():
            if isinstance(value, (int, float)):
                timings[str(key)] = value
    except Exception:
        timings = {}

    active_session_turns = sum(
        1 for active in session_active.values() if active is not None
    )
    try:
        pending_count = len(pending_commands)
    except Exception:
        pending_count = 0
    serve_alive = bool(serve_thread is not None and serve_thread.is_alive())

    recent_requests = []
    try:
        for item in list(getattr(llm, "_recent_request_log", []) or []):
            recent_requests.append(dict(item))
    except Exception:
        recent_requests = []

    monitor_metrics = {}
    get_monitor_metrics = getattr(llm, "get_monitor_metrics", None)
    if get_monitor_metrics is not None:
        try:
            monitor_metrics = get_monitor_metrics() or {}
        except Exception:
            monitor_metrics = {}
    request_metrics = monitor_metrics.pop("recent", [])
    latency = monitor_metrics
    metrics_by_request = {}
    try:
        for item in request_metrics or []:
            rid = item.get("request_id")
            if rid is not None:
                metrics_by_request[rid] = item
    except Exception:
        metrics_by_request = {}
    for item in recent_requests:
        match = metrics_by_request.get(item.get("request_id"))
        if match is not None:
            item.setdefault("ttft_ms", match.get("ttft_ms"))
            item.setdefault("tpot_ms", match.get("tpot_ms"))
            item.setdefault("total_ms", match.get("total_ms"))

    memory = {}
    memory_manager = getattr(llm, "memory_manager", None) or getattr(
        model_runner, "memory_manager", None
    )
    if memory_manager is not None:
        try:
            memory = memory_manager.stats()
        except Exception:
            memory = {}

    return {
        "status": "error" if serve_error else "ok",
        "model": model_name,
        "uptime_seconds": round(time.time() - started_at, 3),
        "serve_error": str(serve_error) if serve_error else None,
        "engine": {
            "serve_thread_alive": serve_alive,
            **config_snapshot,
        },
        "kv_cache": {
            "total_pages": total_pages,
            "used_pages": used_pages,
            "free_pages": free_pages,
            "occupancy": occupancy,
            "block_size": block_size,
            "total_tokens_capacity": total_pages * block_size,
            "used_tokens_capacity": used_pages * block_size,
        },
        "scheduler": {
            "waiting_seqs": _safe_list_len(waiting),
            "running_seqs": _safe_list_len(running),
            "max_num_seqs": int(getattr(scheduler, "max_num_seqs", 0) or 0),
            "active_requests": len(requests_snapshot),
            "pending_commands": pending_count,
            "sessions": len(sessions_snapshot),
            "active_session_turns": active_session_turns,
            "preemptions": int(getattr(scheduler, "preempt_count", 0) or 0),
        },
        "timings": timings,
        "memory": memory,
        "latency": latency,
        "requests": requests_snapshot,
        "sessions": sessions_snapshot,
        "recent_requests": recent_requests,
        "request_metrics": request_metrics,
    }


def _prometheus_text(stats: dict) -> str:
    kv = stats["kv_cache"]
    sched = stats["scheduler"]
    engine = stats["engine"]
    lines = [
        "# HELP zipage_up Whether the Zipage engine is healthy.",
        "# TYPE zipage_up gauge",
        f"zipage_up {0 if stats['status'] != 'ok' else 1}",
        "# HELP zipage_uptime_seconds Server uptime in seconds.",
        "# TYPE zipage_uptime_seconds gauge",
        f"zipage_uptime_seconds {stats['uptime_seconds']}",
        "# HELP zipage_kv_cache_total_pages Total allocated KV cache pages.",
        "# TYPE zipage_kv_cache_total_pages gauge",
        f"zipage_kv_cache_total_pages {kv['total_pages']}",
        "# HELP zipage_kv_cache_used_pages Allocated KV cache pages in use.",
        "# TYPE zipage_kv_cache_used_pages gauge",
        f"zipage_kv_cache_used_pages {kv['used_pages']}",
        "# HELP zipage_kv_cache_free_pages Free KV cache pages.",
        "# TYPE zipage_kv_cache_free_pages gauge",
        f"zipage_kv_cache_free_pages {kv['free_pages']}",
        "# HELP zipage_kv_cache_occupancy Fraction of KV cache pages in use.",
        "# TYPE zipage_kv_cache_occupancy gauge",
        f"zipage_kv_cache_occupancy {kv['occupancy']}",
        "# HELP zipage_scheduler_waiting_sequences Sequences waiting to be scheduled.",
        "# TYPE zipage_scheduler_waiting_sequences gauge",
        f"zipage_scheduler_waiting_sequences {sched['waiting_seqs']}",
        "# HELP zipage_scheduler_running_sequences Sequences currently running.",
        "# TYPE zipage_scheduler_running_sequences gauge",
        f"zipage_scheduler_running_sequences {sched['running_seqs']}",
        "# HELP zipage_requests_active Active request handles.",
        "# TYPE zipage_requests_active gauge",
        f"zipage_requests_active {sched['active_requests']}",
        "# HELP zipage_preemptions_total Running sequences preempted by the scheduler.",
        "# TYPE zipage_preemptions_total counter",
        f"zipage_preemptions_total {sched.get('preemptions', 0)}",
        "# HELP zipage_sessions_total Cached persistent conversation sessions.",
        "# TYPE zipage_sessions_total gauge",
        f"zipage_sessions_total {sched['sessions']}",
        "# HELP zipage_sessions_active Persistent sessions with an active turn.",
        "# TYPE zipage_sessions_active gauge",
        f"zipage_sessions_active {sched['active_session_turns']}",
    ]
    if "max_concurrency" in engine:
        lines.extend(
            [
                "# HELP zipage_max_concurrency Configured max concurrent sequences.",
                "# TYPE zipage_max_concurrency gauge",
                f"zipage_max_concurrency {engine['max_concurrency']}",
            ]
        )
    memory = stats.get("memory") or {}
    if memory:
        lines.extend(
            [
                "# HELP zipage_cpu_offload_bytes CPU bytes used by offloaded prefix snapshots.",
                "# TYPE zipage_cpu_offload_bytes gauge",
                f"zipage_cpu_offload_bytes {int(memory.get('cpu_used_bytes', 0) or 0)}",
                "# HELP zipage_cpu_offload_budget_bytes CPU budget for offloaded prefix snapshots.",
                "# TYPE zipage_cpu_offload_budget_bytes gauge",
                f"zipage_cpu_offload_budget_bytes {int(memory.get('cpu_budget_bytes', 0) or 0)}",
                "# HELP zipage_gpu_transient_bytes GPU bytes held by in-flight prefix snapshots.",
                "# TYPE zipage_gpu_transient_bytes gauge",
                f"zipage_gpu_transient_bytes {int(memory.get('gpu_transient_used_bytes', 0) or 0)}",
                "# HELP zipage_cpu_offload_evictions_total Prefix snapshots evicted for CPU budget.",
                "# TYPE zipage_cpu_offload_evictions_total counter",
                f"zipage_cpu_offload_evictions_total {int(memory.get('evictions', 0) or 0)}",
            ]
        )
    latency = stats.get("latency") or {}
    lines.extend(
        [
            "# HELP zipage_requests_completed_total Completed requests.",
            "# TYPE zipage_requests_completed_total counter",
            f"zipage_requests_completed_total {int(latency.get('completed_requests', 0) or 0)}",
            "# HELP zipage_prompt_tokens_total Total prompt tokens of completed requests.",
            "# TYPE zipage_prompt_tokens_total counter",
            f"zipage_prompt_tokens_total {int(latency.get('prompt_tokens_total', 0) or 0)}",
            "# HELP zipage_prefill_tokens_total Prompt tokens actually prefilled (excludes reused prefixes).",
            "# TYPE zipage_prefill_tokens_total counter",
            f"zipage_prefill_tokens_total {int(latency.get('prefill_tokens_total', 0) or 0)}",
            "# HELP zipage_reused_prompt_tokens_total Prompt tokens served from reused/cached prefixes.",
            "# TYPE zipage_reused_prompt_tokens_total counter",
            f"zipage_reused_prompt_tokens_total {int(latency.get('reused_prompt_tokens_total', 0) or 0)}",
            "# HELP zipage_generation_tokens_total Total generated tokens of completed requests.",
            "# TYPE zipage_generation_tokens_total counter",
            f"zipage_generation_tokens_total {int(latency.get('generation_tokens_total', 0) or 0)}",
        ]
    )

    def add_histogram(metric_name: str, help_text: str, block: dict):
        lines.extend(
            [
                f"# HELP {metric_name} {help_text}",
                f"# TYPE {metric_name} histogram",
            ]
        )
        count = int(block.get("count", 0) or 0)
        if not block:
            total = 0
            sum_seconds = 0.0
            buckets = []
        else:
            total = count
            sum_seconds = float(block.get("sum_ms", 0.0) or 0.0) / 1000.0
            buckets = block.get("buckets", []) or []
        for item in buckets:
            le = item.get("le")
            if le is None:
                continue
            lines.append(
                f'{metric_name}_bucket{{le="{le}"}} {int(item.get("count", 0))}'
            )
        lines.append(f'{metric_name}_bucket{{le="+Inf"}} {total}')
        lines.append(f"{metric_name}_sum {sum_seconds:.6f}")
        lines.append(f"{metric_name}_count {total}")

    add_histogram(
        "zipage_ttft_seconds",
        "Time from request arrival to first generated token in seconds.",
        latency.get("ttft", {}),
    )
    add_histogram(
        "zipage_tpot_seconds",
        "Time per output token after the first token (seconds).",
        latency.get("tpot", {}),
    )
    add_histogram(
        "zipage_request_duration_seconds",
        "End-to-end request latency from arrival to completion (seconds).",
        latency.get("request_duration", {}),
    )
    return "\n".join(lines) + "\n"


def register_monitoring_routes(
    app: FastAPI,
    llm,
    model_name: str,
    started_at: float | None = None,
) -> None:
    if started_at is None:
        started_at = time.time()

    @app.get("/stats")
    async def stats():
        return collect_stats(llm, model_name, started_at)

    @app.get("/monitor")
    async def monitor():
        return collect_stats(llm, model_name, started_at)

    @app.post("/reset")
    @app.post("/admin/reset")
    async def reset_engine():
        reset = getattr(llm, "reset", None)
        if reset is None:
            return JSONResponse(
                {"status": "error", "error": "engine does not support reset"},
                status_code=501,
            )
        try:
            await asyncio.to_thread(reset)
        except Exception as exc:
            return JSONResponse(
                {"status": "error", "error": str(exc)}, status_code=500
            )
        return {"status": "ok", "reset": True}

    @app.get("/metrics")
    async def metrics():
        payload = collect_stats(llm, model_name, started_at)
        return Response(
            _prometheus_text(payload),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )
