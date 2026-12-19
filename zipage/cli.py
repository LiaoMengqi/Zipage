"""Terminal chat CLI for Zipage.

Usage:
    zipage-chat Qwen3.5-0.8B
    zipage-chat /path/to/model --kv-budget 2048 --max-tokens 1024
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path

from zipage.engine.detokenizer import IncrementalDetokenizer
from zipage.cli_args import compression_from_args
from zipage.llm import ZipLLM
from zipage.sampling_params import SamplingParams


COLORS = {
    "reset": "0",
    "bold": "1",
    "dim": "2",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
    "white": "37",
    "bright_red": "91",
    "bright_green": "92",
    "bright_yellow": "93",
    "bright_blue": "94",
    "bright_magenta": "95",
    "bright_cyan": "96",
    "bright_white": "97",
    "gray": "90",
}


class TerminalStyle:
    def __init__(self, enabled: bool):
        self.enabled = enabled

    def __call__(self, text: str, *styles: str) -> str:
        if not self.enabled or not styles:
            return text
        seq = ";".join(COLORS[s] for s in styles)
        return f"\x1b[{seq}m{text}\x1b[0m"

    def prompt(self, text: str, *styles: str) -> str:
        if not self.enabled:
            return text
        seq = ";".join(COLORS[s] for s in styles)
        if sys.stdin.isatty():
            # GNU readline non-printing sequence markers.
            return f"\x01\x1b[{seq}m\x02{text}\x01\x1b[0m\x02"
        return f"\x1b[{seq}m{text}\x1b[0m"


STYLE = TerminalStyle(False)


def style(text: str, *styles: str) -> str:
    return STYLE(text, *styles)


CHAT_END_TOKENS = (
    "<|im_end|>",
    "<|eot_id|>",
    "<|end_of_turn|>",
    "<|end|>",
)


def resolve_model_path(model: str) -> str:
    model = os.path.expanduser(model)
    candidates = [model]
    search_dirs = []
    env_dirs = os.environ.get("ZIPAGE_MODEL_DIR", "")
    if env_dirs:
        search_dirs.extend(d for d in env_dirs.split(os.pathsep) if d)
    search_dirs.extend(
        [
            ".",
            "./models",
            "models",
            "/mnt/e/models",
            os.path.expanduser("~/models"),
        ]
    )
    for base in search_dirs:
        candidates.append(os.path.join(os.path.expanduser(base), model))
    for candidate in candidates:
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)
    searched = "\n  ".join(dict.fromkeys(candidates))
    raise FileNotFoundError(
        f"Model not found: {model!r}. Searched:\n  {searched}\n"
        "Pass a model path or set ZIPAGE_MODEL_DIR."
    )


def get_chat_stop_token_ids(tokenizer) -> tuple[list[int], int | None]:
    vocab = tokenizer.get_vocab()
    stop_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        stop_ids.add(tokenizer.eos_token_id)
    chat_end_id = None
    for token in CHAT_END_TOKENS:
        if token in vocab:
            token_id = vocab[token]
            stop_ids.add(token_id)
            if chat_end_id is None:
                chat_end_id = token_id
    if chat_end_id is None:
        chat_end_id = tokenizer.eos_token_id
    return sorted(stop_ids), chat_end_id


def sanitize_text(text: str) -> str:
    """Replace invalid UTF-16 surrogates / non-UTF-8 characters from terminal input."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def render_user_turn(
    tokenizer,
    text: str,
    first_turn: bool,
    system_prompt: str | None,
    use_chat_template: bool,
    prev_ended_boundary: bool,
    chat_end_token_id: int | None,
) -> list[int]:
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        try:
            if first_turn:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": text})
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                ids = tokenizer.encode(rendered, add_special_tokens=False)
            else:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ids = tokenizer.encode(rendered, add_special_tokens=False)
                # Strip a leading BOS token that some templates embed literally.
                if (
                    tokenizer.bos_token
                    and rendered.startswith(tokenizer.bos_token)
                    and ids
                    and ids[0] == tokenizer.bos_token_id
                ):
                    ids = ids[1:]
                prefix: list[int] = []
                if not prev_ended_boundary and chat_end_token_id is not None:
                    prefix.append(chat_end_token_id)
                prefix.extend(tokenizer.encode("\n", add_special_tokens=False))
                ids = prefix + ids
            if ids:
                return ids
        except Exception:
            pass
    # Fallback for base models / templates that fail: plain text.
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except Exception as exc:
        raise ValueError(f"failed to tokenize input: {exc}") from exc
    if first_turn and tokenizer.bos_token_id is not None:
        ids = [tokenizer.bos_token_id] + ids
    return ids


def enable_bracketed_paste():
    """Let GNU readline swallow multi-line pastes as one input instead of
    submitting every pasted line as a separate message."""
    try:
        import readline

        readline.parse_and_bind("set enable-bracketed-paste on")
    except Exception:
        pass


def model_has_mtp(model_path: str) -> bool:
    """Return True if a Qwen3.5 checkpoint advertises a built-in MTP head."""
    try:
        with open(os.path.join(model_path, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        return False
    tc = cfg.get("text_config", cfg)
    model_type = str(tc.get("model_type", ""))
    if not model_type.startswith("qwen3_5"):
        return False
    try:
        return int(tc.get("mtp_num_hidden_layers", 0) or 0) > 0
    except Exception:
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zipage-chat",
        description="Chat with a Zipage model in the terminal (multi-turn session).",
    )
    parser.add_argument("model", help="Model name (searched in ./models, /mnt/e/models, ZIPAGE_MODEL_DIR) or path")
    parser.add_argument("--kv-budget", type=int, default=4864, help="Minimum compressed KV budget in tokens (default: 4864)")
    parser.add_argument("--block-size", type=int, default=256, help="KV page size in tokens (default: 256)")
    parser.add_argument("--max-cache-blocks-per-seq", type=int, default=None, help="Override compressed KV block budget directly (default: kv-budget / block-size)")
    parser.add_argument(
        "--kv-ratio",
        type=float,
        default=0.2,
        help="Dynamic KV page budget ratio: total pages = max(min-pages, floor(L * ratio / block_size)); 0 disables dynamic budget (default: 0.2)",
    )
    parser.add_argument(
        "--min-pages",
        type=int,
        default=None,
        help="Minimum total KV pages per sequence when dynamic KV budget is enabled (default: max_cache_blocks + 1 = 20)",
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
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max generated tokens per turn (default: 1024)")
    parser.add_argument(
        "--fp8-weights",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Quantize Qwen3.5 linear layers to FP8 E4M3 (default: disabled)",
    )
    parser.add_argument(
        "--draft-model",
        default=None,
        help="Draft model path for speculative decoding",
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
        help="Draft tokens verified per step (0 disables; default 4 with draft model)",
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
        help="Auto-use a sibling Qwen3.5-0.8B draft model for larger Qwen3.5 models",
    )
    parser.add_argument(
        "--mtp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the checkpoint's built-in MTP head for speculative decoding",
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Capture decode forward with CUDA graphs (default: eager)",
    )
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--no-chat-template", action="store_true", help="Use raw text prompts instead of the tokenizer chat template")
    parser.add_argument("--enable-async-compress", action="store_true")
    from zipage.cli_args import add_prefix_cache_args, add_score_window_arg

    add_prefix_cache_args(parser)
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
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print KV cache page usage after each assistant reply",
    )
    parser.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="Terminal color output mode (default: auto)",
    )
    return parser


def main(argv=None):
    global STYLE
    args = build_parser().parse_args(argv)
    color_enabled = args.color == "always" or (
        args.color == "auto"
        and sys.stdout.isatty()
        and not os.environ.get("NO_COLOR")
        and os.environ.get("TERM", "") != "dumb"
    )
    STYLE = TerminalStyle(color_enabled)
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
        raise SystemExit("--min-pages must be >= 2 (one active page + at least one cache page)")
    effective_budget = max_cache_blocks * args.block_size

    model_path = resolve_model_path(args.model)
    draft_model = getattr(args, "draft_model", None)
    if draft_model is not None:
        draft_model = resolve_model_path(draft_model)
    speculative_tokens = getattr(args, "speculative_tokens", 0)
    use_mtp = bool(getattr(args, "mtp", True)) and model_has_mtp(model_path)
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
                    print(f"[zipage] auto-detected draft model {candidate}", flush=True)
    if draft_model is not None:
        use_mtp = False
        if speculative_tokens == 0:
            speculative_tokens = 4
    if args.seed is not None:
        import torch

        torch.manual_seed(args.seed)

    print(
        style("Loading model", "bold", "bright_yellow")
        + f" from {style(model_path, 'cyan')} ...",
        flush=True,
    )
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
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        repetition_penalty=args.repetition_penalty,
        fp8_weights=args.fp8_weights,
        draft_model=draft_model,
        draft_max_context=args.draft_max_context,
        speculative_tokens=speculative_tokens,
        speculative_max_batch=args.speculative_max_batch,
        speculative_adaptive=args.speculative_adaptive,
        speculative_stochastic=args.speculative_stochastic,
        speculative_draft_vocab=args.speculative_draft_vocab,
        use_mtp=use_mtp,
        use_replayssm=getattr(args, "replayssm", True),
        replayssm_buffer_len=getattr(args, "replayssm_buffer_len", 16),
        enforce_eager=not (args.cuda_graph or speculative_tokens > 0 or draft_model is not None),
        enable_async_compress=args.enable_async_compress,
        enable_prefix_cache=args.enable_prefix_cache,
        enable_compressed_prefix_cache=args.enable_compressed_prefix_cache,
        compression=compression_from_args(args),
        max_compress_blocks=args.max_compress_blocks,
    )
    resolved_max_model_len = llm.model_runner.config.max_model_len
    stop_ids, chat_end_id = get_chat_stop_token_ids(llm.tokenizer)
    stop_set = set(stop_ids)
    use_chat_template = not args.no_chat_template

    elapsed = time.perf_counter() - load_start
    print(
        style("Model loaded", "bold", "bright_green")
        + f" in {style(f'{elapsed:.1f}s', 'green')}: {style(model_path, 'cyan')}"
    )
    label = style("Settings:", "bold", "blue")
    if args.kv_ratio > 0:
        print(
            f"{label} {style('dynamic KV budget', 'cyan')} pages = "
            f"{style(f'max({min_pages}, floor(L * {args.kv_ratio} / {args.block_size}))', 'bright_cyan')}, "
            f"min compressed budget={style(f'{(min_pages - 1) * args.block_size} tokens', 'bright_cyan')} "
            f"({min_pages} total pages x {args.block_size}), "
            f"max_model_len={style(str(resolved_max_model_len), 'cyan')}, "
            f"temperature={style(str(args.temperature), 'cyan')}, "
            f"max_tokens={style(str(args.max_tokens), 'cyan')}"
        )
    else:
        print(
            f"{label} {style('static KV budget', 'cyan')}={style(f'{effective_budget} tokens', 'bright_cyan')} "
            f"({max_cache_blocks} blocks x {args.block_size}), "
            f"max_model_len={style(str(resolved_max_model_len), 'cyan')}, "
            f"temperature={style(str(args.temperature), 'cyan')}, "
            f"max_tokens={style(str(args.max_tokens), 'cyan')}"
        )
    print(
        f"{style('Compression:', 'bold', 'magenta')} "
        f"use_redundancy={style(str(args.use_redundancy), 'bright_magenta')}, "
        f"linear_redundancy={style(str(args.linear_redundancy), 'bright_magenta')}, "
        f"redundancy_block_size={style(str(args.redundancy_block_size), 'bright_magenta')}, "
        f"lightning_redundancy={style(str(args.lightning_redundancy), 'bright_magenta')}, "
        f"redudancy_lambda={style(str(args.redundancy_lambda), 'magenta')}, "
        f"redudancy_temperature={style(str(args.redundancy_temperature), 'magenta')}"
    )
    print(style("Commands: /clear to reset session, /help, /exit or /quit to exit.", "dim"))
    print(style("Tip: paste multi-line text and press Enter to send it as one message.", "dim"))

    llm.start()
    enable_bracketed_paste()
    session_id = f"cli-{uuid.uuid4().hex}"
    first_turn = True
    prev_ended_boundary = True
    try:
        while True:
            try:
                user = input(
                    "\n" + STYLE.prompt("You> ", "bold", "bright_green")
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user:
                continue
            user = sanitize_text(user)
            if user in ("/exit", "/quit"):
                break
            if user == "/help":
                print(style("Commands:", "bold", "blue"), "/clear (reset session), /help, /exit, /quit")
                continue
            if user in ("/clear", "/reset", "/new"):
                llm.close_session(session_id)
                session_id = f"cli-{uuid.uuid4().hex}"
                first_turn = True
                prev_ended_boundary = True
                print(style("Session cleared.", "yellow"))
                continue

            try:
                prompt_ids = render_user_turn(
                    llm.tokenizer,
                    user,
                    first_turn=first_turn,
                    system_prompt=args.system_prompt,
                    use_chat_template=use_chat_template,
                    prev_ended_boundary=prev_ended_boundary,
                    chat_end_token_id=chat_end_id,
                )
            except Exception as exc:
                print(style(f"Error: {exc}", "bold", "bright_red"))
                continue
            if not prompt_ids:
                print(style("Empty prompt after tokenization.", "dim"))
                continue
            sp = SamplingParams(
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                ignore_eos=False,
                stop_token_ids=stop_ids,
            )
            try:
                handle = llm.add_request(
                    prompt_ids, sp, session_id=session_id
                )
            except Exception as exc:
                print(style(f"Error: {exc}", "bold", "bright_red"))
                continue

            detokenizer = IncrementalDetokenizer(
                llm.tokenizer, skip_special_tokens=True
            )
            print(style("Assistant> ", "bold", "bright_cyan"), end="", flush=True)
            last_token_id = None
            finish_reason = None
            for event in handle:
                if event.error:
                    print(style(f"\nError: {event.error}", "bold", "bright_red"))
                    finish_reason = "error"
                    break
                for token_id in event.token_ids:
                    last_token_id = token_id
                    delta, _ = detokenizer.add_token(token_id)
                    if delta:
                        print(delta, end="", flush=True)
                if event.finished:
                    tail = detokenizer.finish()
                    if tail:
                        print(tail, end="", flush=True)
                    finish_reason = event.finish_reason
                    break
            print(flush=True)
            if args.debug and finish_reason != "error":
                seq = handle.seq
                allocated_pages = len(seq.block_table)
                occupied_pages = (
                    (seq.kv_len + args.block_size - 1) // args.block_size
                    if seq.kv_len > 0
                    else 0
                )
                bm = llm.scheduler.block_manager
                total_max_pages = len(bm.blocks)
                total_used_pages = len(bm.used_block_ids)
                page_limit = bm.max_pages_for(seq)
                near_limit = allocated_pages >= page_limit
                used_str = style(
                    str(allocated_pages),
                    "bold",
                    "bright_red" if near_limit else "bright_green",
                )
                total_max_str = style(
                    str(total_max_pages), "bold", "bright_yellow"
                )
                total_used_str = style(str(total_used_pages), "cyan")
                compressed_str = style(
                    str(seq.compressed),
                    "bright_yellow" if seq.compressed else "gray",
                )
                print(
                    f"{style('[debug]', 'bold', 'bright_magenta')} "
                    f"KV pages: used={used_str}, "
                    f"{style('total_max_pages', 'dim')}={total_max_str}, "
                    f"{style('total_used', 'dim')}={total_used_str}, "
                    f"{style('request_limit', 'dim')}={style(str(page_limit), 'cyan')}, "
                    f"{style('occupied', 'dim')}={style(str(occupied_pages), 'cyan')}, "
                    f"{style('block_size', 'dim')}={style(str(args.block_size), 'cyan')}, "
                    f"{style('kv_len', 'dim')}={style(str(seq.kv_len), 'cyan')}, "
                    f"{style('total_tokens', 'dim')}={style(str(seq.num_tokens), 'cyan')}, "
                    f"{style('compressed', 'dim')}={compressed_str}"
                )
            if finish_reason == "error":
                continue
            first_turn = False
            prev_ended_boundary = (
                finish_reason == "stop" and last_token_id in stop_set
            )
    finally:
        try:
            llm.close_session(session_id)
        except Exception:
            pass
        llm.stop()
        llm.exit()


if __name__ == "__main__":
    main()
