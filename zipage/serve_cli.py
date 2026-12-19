"""HTTP serving CLI for Zipage.

Usage:
    zipage-serve Qwen3.5-9B --port 8000

Both APIs are served automatically on the same port: Anthropic Messages
(``/v1/messages``, for Claude Code) and OpenAI-compatible
(``/v1/chat/completions``, ``/v1/completions``). Requests are dispatched by
endpoint path, so no protocol option is needed.
"""

from __future__ import annotations

import argparse
import os
import time

from zipage.cli import model_has_mtp, resolve_model_path
from zipage.cli_args import compression_from_args
from zipage.llm import ZipLLM


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipage-serve",
        description=(
            "Start a Zipage HTTP server. Serves Anthropic Messages API "
            "(/v1/messages, for Claude Code) and OpenAI-compatible API "
            "(/v1/chat/completions, /v1/completions) on the same port."
        ),
    )
    parser.add_argument(
        "model",
        help=(
            "Model name (searched in ./models, /mnt/e/models, ~/models, "
            "ZIPAGE_MODEL_DIR) or path"
        ),
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--kv-budget", type=int, default=4864)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument(
        "--max-cache-blocks-per-seq",
        type=int,
        default=None,
        help="Override compressed KV block budget directly (default: kv-budget / block-size)",
    )
    parser.add_argument(
        "--kv-ratio",
        type=float,
        default=0.2,
        help=(
            "Dynamic KV page budget ratio: total pages = max(min-pages, "
            "floor(L * ratio / block_size)); 0 disables dynamic budget (default: 0.2)"
        ),
    )
    parser.add_argument(
        "--min-pages",
        type=int,
        default=None,
        help="Minimum total KV pages per sequence (default: max_cache_blocks + 1 = 20)",
    )
    parser.add_argument(
        "--max-cache-pages",
        type=int,
        default=0,
        help="Maximum KV pages per sequence for dynamic KV budget (0: physical capacity)",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Maximum sequence length (default: model max_position_embeddings)",
    )
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--priority-preemption-threshold", type=int, default=0)
    parser.add_argument("--max-preemptions-per-request", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Default temperature when a request does not set one (default: 0.7)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Default max_tokens when a request does not set one (default: 4096)",
    )
    parser.add_argument(
        "--fp8-weights",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Quantize Qwen3.5 linear layers to FP8 E4M3 (default: disabled)",
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Capture decode forward with CUDA graphs (default: eager)",
    )
    parser.add_argument(
        "--draft-model",
        default=None,
        help=(
            "Path to a smaller same-family draft model (e.g. Qwen3.5-0.8B) "
            "for speculative decoding. Enables speculative decoding "
            "automatically with --speculative-tokens default 4 for draft models."
        ),
    )
    parser.add_argument(
        "--draft-max-context",
        type=int,
        default=4096,
        help="Maximum context length cached by the external draft model",
    )
    parser.add_argument(
        "--speculative-tokens",
        type=int,
        default=0,
        help=(
            "Number of draft tokens verified per step (0 disables; default 0, "
            "or 4 when a draft model is given). Without a draft model uses "
            "n-gram lookup drafting when >0."
        ),
    )
    parser.add_argument(
        "--speculative-max-batch",
        type=int,
        default=4,
        help=(
            "Maximum concurrent sequences verified together in one batched "
            "speculative step (default: 4; MTP draft source only)."
        ),
    )
    parser.add_argument(
        "--speculative-adaptive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Dynamically choose the per-step draft length up to "
            "--speculative-tokens from observed acceptance (default: enabled; "
            "MTP draft source only)."
        ),
    )
    parser.add_argument(
        "--speculative-stochastic",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For temperature>0 decoding, sample draft tokens at the target "
            "temperature and verify with lossless speculative accept/residual "
            "sampling (default: enabled; MTP draft source only)."
        ),
    )
    parser.add_argument(
        "--speculative-draft-vocab",
        type=int,
        default=16384,
        help=(
            "Restrict the MTP draft lm_head to N candidate rows (a static "
            "prefix plus recent context tokens) to cut draft weight traffic "
            "(default 16384; 0 = full vocabulary). Target verification still "
            "uses the full vocabulary, so outputs remain lossless."
        ),
    )
    parser.add_argument(
        "--speculative-draft-window",
        type=int,
        default=4096,
        help=(
            "Recent-token window scanned for dynamic candidate draft vocabulary "
            "tokens (default: 4096)."
        ),
    )
    parser.add_argument(
        "--speculative-draft-cjk",
        type=int,
        default=8192,
        help=(
            "Reserve this many static candidate draft-vocabulary slots for "
            "CJK tokens (high token ids; default: 8192)."
        ),
    )
    parser.add_argument(
        "--replayssm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use ReplaySSM checkpoint+ring state for GatedDeltaNet layers "
            "(default: enabled; fp32 checkpoint, bf16 ring inputs, no "
            "quantization)."
        ),
    )
    parser.add_argument(
        "--replayssm-buffer-len",
        type=int,
        default=16,
        help="ReplaySSM ring window length between checkpoint flushes (default 16).",
    )
    parser.add_argument(
        "--auto-draft-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For larger Qwen3.5 models (e.g. 9B), automatically use a sibling "
            "Qwen3.5-0.8B directory as the speculative draft model when present "
            "and no built-in MTP head is used (default: enabled). Disable with "
            "--no-auto-draft-model."
        ),
    )
    parser.add_argument(
        "--mtp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use Qwen3.5's built-in MTP head (mtp.* weights in the checkpoint) "
            "as the speculative draft head (default: enabled when present). "
            "Disable with --no-mtp to fall back to a draft model or n-gram."
        ),
    )
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--enable-async-compress", action="store_true")
    from zipage.cli_args import add_prefix_cache_args, add_score_window_arg

    add_prefix_cache_args(parser)
    parser.add_argument("--enable-mixed-chunk", action="store_true")
    parser.add_argument(
        "--use-global-score",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Carry attention scores across compressions with decay "
             "(default: enabled)",
    )
    parser.add_argument("--decay-factor", type=float, default=0.5)
    parser.add_argument("--max-norm", action="store_true")
    parser.add_argument(
        "--use-redundancy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable redundancy scoring for compression (default: enabled)",
    )
    parser.add_argument(
        "--linear-redundancy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use threshold-free DSA linear cosine redundancy (default: enabled)",
    )
    parser.add_argument(
        "--lightning-redundancy",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use the legacy lightning redundancy kernel (default: disabled)",
    )
    parser.add_argument("--redundancy-lambda", type=float, default=0.2)
    parser.add_argument("--redundancy-temperature", type=float, default=0.4)
    parser.add_argument(
        "--redundancy-block-size",
        type=int,
        default=0,
        help="Local cosine-sum block size for linear redundancy "
             "(0=global; >0 must divide block-size)",
    )
    parser.add_argument("--enable-pooling", action="store_true")
    parser.add_argument("--continues-pooling", action="store_true")
    parser.add_argument("--use-attention-sink", action="store_true")
    parser.add_argument("--sink-len", type=int, default=4)
    add_score_window_arg(parser)
    parser.add_argument("--layer-stride", type=int, default=8)
    parser.add_argument("--max-compress-blocks", type=int, default=600)
    parser.add_argument(
        "--prefix-cache-cpu-mb",
        type=int,
        default=2048,
        help="CPU memory budget for offloaded hybrid prefix snapshots (default: 2048 MB)",
    )
    parser.add_argument(
        "--prefix-cache-gpu-mb",
        type=int,
        default=512,
        help="GPU budget for temporary prefix snapshot clones (default: 512 MB)",
    )
    parser.add_argument(
        "--thinking-mode",
        choices=("auto", "on", "off"),
        default="auto",
        help=(
            "Qwen3.5 thinking mode: auto (enable only when the Anthropic "
            "request sets thinking=enabled), on (always), off (never) "
            "(default: auto)"
        ),
    )
    parser.add_argument(
        "--request-log",
        nargs="?",
        const=os.path.expanduser("~/.cache/zipage/anthropic_requests.jsonl"),
        default=None,
        metavar="PATH",
        help=(
            "Enable detailed Anthropic request/session diagnostics. Writes "
            "JSONL to PATH, or to ~/.cache/zipage/anthropic_requests.jsonl "
            "when PATH is omitted. Disabled by default."
        ),
    )
    parser.add_argument(
        "--max-conversations",
        type=int,
        default=256,
        help="Max cached Anthropic conversation sessions (anthropic API only)",
    )
    parser.add_argument(
        "--session-idle-timeout",
        type=float,
        default=3600.0,
        help="Seconds before idle Anthropic sessions are evicted",
    )
    parser.add_argument(
        "--log-requests",
        action="store_true",
        help="Print per-request session/token summaries (anthropic API only)",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.kv_budget <= 0 or args.block_size <= 0:
        raise SystemExit("--kv-budget and --block-size must be positive")
    if args.block_size % 256 != 0:
        raise SystemExit("--block-size must be a multiple of 256")
    if not (0.0 <= args.kv_ratio <= 1.0):
        raise SystemExit("--kv-ratio must be between 0 and 1")
    if args.max_cache_blocks_per_seq is not None:
        max_cache_blocks = args.max_cache_blocks_per_seq
    else:
        max_cache_blocks = max(1, args.kv_budget // args.block_size)
    min_pages = (
        args.min_pages
        if args.min_pages is not None
        else max(2, max_cache_blocks + 1)
    )
    if min_pages < 2:
        raise SystemExit(
            "--min-pages must be >= 2 (one active page + at least one cache page)"
        )

    model_path = resolve_model_path(args.model)
    draft_model = args.draft_model
    if draft_model is not None:
        draft_model = resolve_model_path(draft_model)
    speculative_tokens = args.speculative_tokens
    use_mtp = bool(args.mtp) and model_has_mtp(model_path)
    if draft_model is None and speculative_tokens == 0:
        if use_mtp:
            speculative_tokens = 6
        elif getattr(args, "auto_draft_model", True):
            model_norm = os.path.normpath(model_path)
            base_name = os.path.basename(model_norm)
            if "Qwen3.5" in base_name and "0.8B" not in base_name:
                candidate = os.path.join(
                    os.path.dirname(model_norm), "Qwen3.5-0.8B"
                )
                if os.path.isdir(candidate):
                    draft_model = candidate
                    print(
                        f"[zipage] auto-detected draft model {candidate} "
                        f"for speculative decoding (--no-auto-draft-model to disable)",
                        flush=True,
                    )
    if draft_model is not None:
        use_mtp = False
        if speculative_tokens == 0:
            speculative_tokens = 4
    if use_mtp:
        print("[zipage] using built-in MTP head for speculative decoding", flush=True)
    use_cuda_graph = args.cuda_graph or speculative_tokens > 0 or draft_model is not None
    print(f"Loading model from {model_path} ...", flush=True)
    load_start = time.perf_counter()
    llm = ZipLLM(
        model_path,
        max_cache_blocks_per_seq=max_cache_blocks,
        dynamic_cache_ratio=args.kv_ratio,
        max_cache_pages=args.max_cache_pages,
        min_cache_pages=min_pages,
        kvcache_block_size=args.block_size,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        priority_preemption_threshold=args.priority_preemption_threshold,
        max_preemptions_per_request=args.max_preemptions_per_request,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        repetition_penalty=args.repetition_penalty,
        fp8_weights=args.fp8_weights,
        enforce_eager=not use_cuda_graph,
        enable_async_compress=args.enable_async_compress,
        enable_prefix_cache=args.enable_prefix_cache,
        enable_compressed_prefix_cache=args.enable_compressed_prefix_cache,
        enable_mixed_chunk=args.enable_mixed_chunk,
        prefix_cache_cpu_mb=args.prefix_cache_cpu_mb,
        prefix_cache_gpu_mb=args.prefix_cache_gpu_mb,
        compression=compression_from_args(args),
        max_compress_blocks=args.max_compress_blocks,
        draft_model=draft_model,
        draft_max_context=args.draft_max_context,
        speculative_tokens=speculative_tokens,
        speculative_max_batch=args.speculative_max_batch,
        speculative_adaptive=args.speculative_adaptive,
        speculative_stochastic=args.speculative_stochastic,
        speculative_draft_vocab=args.speculative_draft_vocab,
        speculative_draft_window=args.speculative_draft_window,
        speculative_draft_cjk=args.speculative_draft_cjk,
        use_mtp=use_mtp,
        use_replayssm=getattr(args, "replayssm", True),
        replayssm_buffer_len=getattr(args, "replayssm_buffer_len", 16),
    )
    print(
        f"Model loaded in {time.perf_counter() - load_start:.1f}s: {model_path}",
        flush=True,
    )
    llm.start()

    from zipage.servers.combined import build_app

    app = build_app(
        llm,
        args.model,
        default_temperature=args.temperature,
        default_max_tokens=args.max_tokens,
        max_conversations=args.max_conversations,
        session_idle_timeout=args.session_idle_timeout,
        log_requests=args.log_requests,
        thinking_mode=args.thinking_mode,
        request_log_path=args.request_log,
    )
    server_kind = "Anthropic + OpenAI compatible API"
    extra_help = (
        "Claude Code:\n"
        f"  export ANTHROPIC_BASE_URL=http://127.0.0.1:{args.port}\n"
        "  export ANTHROPIC_AUTH_TOKEN=sk-zipage\n"
        f"  export ANTHROPIC_MODEL={args.model}\n"
        "  claude\n"
        f"OpenAI base URL: http://127.0.0.1:{args.port}/v1\n"
        f"Monitor: http://127.0.0.1:{args.port}/stats (JSON), "
        f"/metrics (Prometheus)"
    )
    print(
        f"Zipage {server_kind} server ready: model={args.model} "
        f"http://{args.host}:{args.port}",
        flush=True,
    )
    print(extra_help, flush=True)
    try:
        import uvicorn

        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        llm.stop()
        llm.exit()


if __name__ == "__main__":
    main()
