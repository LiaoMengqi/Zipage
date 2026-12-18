<p align="center">
<img width="400" src="assets/logo.png">
</p>


# Zipage

Zipage is a high-concurrency LLM inference engine built on PagedAttention and on-the-fly KV cache compression. It keeps per-request KV memory bounded by compressing the cache when allocated pages are full, while supporting chunked prefilling, dynamic context-proportional KV budgets, persistent multi-turn sessions, asynchronous compression, prefix caching, and tensor parallelism. Zipage serves both standard Transformer models and hybrid linear-attention models (via `flash-linear-attention`), and provides an online streaming engine, the `zipage-serve` HTTP server (Anthropic Messages for Claude Code + OpenAI-compatible APIs), and the `zipage-chat` terminal client.

## News

- **2026-12-17**: Added lossless speculative decoding for Qwen3.5 hybrid models (built-in checkpoint MTP head, draft model, or n-gram drafting; CUDA-graph multi-token verification with recurrent/conv state snapshots and rollback; bonus token; batched multi-request draft/verify; adaptive draft length; lossless stochastic speculative sampling; candidate-restricted draft head; target-hidden MTP KV refresh), ReplaySSM checkpoint+ring GatedDeltaNet state (fp32 checkpoints, bf16 ring inputs, cheap speculative rollback, default enabled), forward-time KV attention-score accumulation (removing per-request query slots and their concurrency limit), parallelized KV-compression compaction, async speculative draft/verify staging, fast fused Gumbel-max sampling, operator fusions, and monitoring/serving improvements.
- **2026-12-16**: Added `zipage-serve` unified Anthropic Messages (Claude Code) and OpenAI-compatible server, `zipage-chat` CLI, online engine with persistent sessions, dynamic KV budget, chunked prefilling, FLA GatedDeltaNet, kernel optimizations, and tests.
- **2026-12-15**: Added Qwen3.5 / MiniCPM-V-4.7 text-backbone support; updated requirements for transformers 5.x and Triton >= 3.9.

## Key Features

* **Bounded KV Memory** - PagedAttention with on-the-fly KV cache compression keeps per-request memory bounded; compression triggers automatically when allocated pages are full.
* **Dynamic KV Budgets** - Per-request page budgets can be proportional to actual context length with a configurable ratio and minimum page count.
* **Chunked Prefilling** - Long prompts are prefilled in chunks, with compression performed before continuing when all allocated pages are full.
* **Persistent Multi-turn Sessions** - Reuse compressed KV cache and hybrid recurrent state across turns by suffix-prefilling only the new user tokens.
* **Online & Offline Serving** - Streaming `add_request` / `abort` APIs, background serving loop, `zipage-serve` HTTP server (Anthropic Messages + OpenAI-compatible endpoints, Claude Code integration), and the `zipage-chat` terminal client.
* **Hybrid Model Support** - Standard Transformer models plus Qwen3.5 / MiniCPM-V hybrid linear-attention models via `flash-linear-attention` GatedDeltaNet kernels.
* **Lossless Speculative Decoding** - Uses Qwen3.5's built-in checkpoint MTP head by default, with optional external draft model (e.g. Qwen3.5-0.8B + Qwen3.5-9B) or n-gram lookup drafting, CUDA-graph multi-token verification, hybrid recurrent/conv state snapshots and rollback, and exact target sampling (greedy or temperature).
* **ReplaySSM Hybrid State** - GatedDeltaNet layers keep an fp32 checkpoint plus a bounded ring of recent per-token SSM inputs instead of materializing per-token recurrent states; rollback is a ring-cursor move and speculative verification reads the checkpoint + recycled window without full-state snapshots (no quantization).
* **Optimized Compression Suite** - Fused attention-score reduction, lightning redundancy scoring, parallelized KV compaction, configurable compression scoring, prefix caching, asynchronous compression, and tensor parallelism.

Supported models
- Qwen2 / Qwen3 / Llama causal LM checkpoints (e.g. Qwen3-0.6B, MiniCPM5-1B)
- Qwen3.5 text backbone (e.g. Qwen3.5-0.8B, text-only; vision weights skipped; checkpoint MTP head used for speculative decoding when present)
- MiniCPM-V-4.7 text backbone (e.g. MiniCPM-V-4.7-1B, text-only; vision weights skipped)

Note: hybrid linear-attention models (Qwen3.5 / MiniCPM-V-4.7) run the
GatedDeltaNet layers through `flash-linear-attention`, require `tensor_parallel_size=1`,
and support a hybrid prefix-state cache via `--enable-prefix-cache` (see below).
Vision inputs are not supported yet.

While achieving over 95% of the performance of vLLM, Zipage more than doubled its TPS.



## Experiment Overview

<p align="center">
<img width="500" src="assets/tps_cmp_exp.png">
</p>

While achieving over 95% of the performance of vLLM, Zipage more than doubled its TPS.

## Installation

Environment

- Python >= 3.12
- CUDA 12.8+; PyTorch >= 2.6 (tested: PyTorch 2.14.1 + cu132)
- Triton >= 3.9.0 (compression kernels were updated for Triton 3.9, which removed `make_block_ptr`)
- transformers >= 5.18.0 (required for `qwen3_5` / `minicpmv4_7` configs; tested: 5.26.0)
- flash-attn >= 2.6.0 (tested: 2.8.3.post2), safetensors >= 0.4.0
- flash-linear-attention >= 0.6.1 (required for the GatedDeltaNet layers in
  `Qwen3.5` / `MiniCPM-V-4.7` hybrid text backbones)
- fastapi, uvicorn (for the `zipage-serve` HTTP server)
- `Qwen3.5` / `MiniCPM-V-4.7` hybrid text backbones currently require
  `tensor_parallel_size=1`; `--enable-prefix-cache` enables the hybrid
  automatic common-prefix state cache.

```
conda create --name zipage python=3.12
conda activate zipage

# CUDA 12.8+ (choose the wheel index matching your driver)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

pip install "triton>=3.9.0" "transformers>=5.18.0" "safetensors>=0.4.0"
pip install "flash-linear-attention>=0.6.1"
pip install "flash-attn>=2.6.0" --no-build-isolation
pip install fastapi uvicorn
```

Install

```
git clone https://github.com/LiaoMengqi/Zipage.git
cd zipage
pip install -e .
```



## Quick Start


Download model

```python
from huggingface_hub import snapshot_download

snapshot_download(repo_id="Qwen/Qwen3-8B", local_dir="./models/qwen3_8b")
```

Generation

```python
from transformers import AutoTokenizer
from zipage import ZipLLM as LLM, SamplingParams
from zipage.config import CompressionConfig


path = './models/qwen3_8b'
llm = LLM(
    path,
    gpu_memory_utilization=0.9,
    max_cache_blocks_per_seq=8,
    enable_async_compress=True,
    enable_prefix_cache=True,
    compression=CompressionConfig(
        use_global_score=True,
        use_redundancy=True,
        lightning_redundancy=True,
        enable_pooling=True,
    ),
)
sampling_params = SamplingParams(temperature=0.6, max_tokens=2048)
prompts=['hello, zipage.']
outputs = llm.generate(prompts, sampling_params)
print(outputs[0]['text'])
```

## Online Serving

```python
from zipage import ZipLLM as LLM, SamplingParams

llm = LLM(path, gpu_memory_utilization=0.9)
llm.start()  # background serving loop

sp = SamplingParams(temperature=0.7, max_tokens=128)
handle = llm.add_request("hello, zipage.", sp, request_id="req-1")
for event in handle:
    if event.token_ids:
        print(event.token_ids, end=" ", flush=True)
    if event.finished:
        print(event.finish_reason)
        break

llm.abort("req-1")  # cancel an active request

# Persistent multi-turn session: KV cache (including compressed KV and
# recurrent state) is kept across turns, and each new prompt is appended as
# a suffix prefill instead of re-prefilling the whole history.
sp_turn = SamplingParams(temperature=0.7, max_tokens=128)
handle1 = llm.add_request("hello, zipage. tell me about Paris.", sp_turn, session_id="chat-1")
for _ in handle1: pass
handle2 = llm.add_request("and what about its history?", sp_turn, session_id="chat-1")
for _ in handle2: pass
llm.close_session("chat-1")  # release KV blocks, attention-score state, and hybrid state

llm.stop()
```

For sessions, the prompt passed to a subsequent `add_request(..., session_id=...)`
should contain only the new user turn's tokens (the tokenized delta), not the full
conversation history. `abort()` on a session turn destroys that session's state.

HTTP servers are started with the `zipage-serve` CLI. It serves both
Anthropic Messages (`/v1/messages`, for Claude Code) and OpenAI-compatible
(`/v1/completions`, `/v1/chat/completions`) on the same port; the request path
selects the protocol automatically:

```shell
zipage-serve Qwen3.5-9B --port 8000                  # Anthropic + OpenAI APIs
zipage-serve Qwen3-0.6B --port 8000 --kv-budget 2048
```

The server exposes monitoring endpoints on the same port:

- `GET /stats` (alias `GET /monitor`): JSON snapshot with engine config, KV page
  usage/occupancy, scheduler waiting/running counts, active requests (including
  live `ttft_ms`, `tpot_ms`, `elapsed_ms`), persistent sessions, timings
  (including speculative decoding counters), latency aggregates (`ttft`,
  `tpot`, `request_duration` with count/sum/avg/recent p50/p95/histogram
  buckets), recent completed-request metrics, and serve-thread status.
- `GET /metrics`: Prometheus text format metrics (`zipage_up`,
  `zipage_kv_cache_used_pages`, `zipage_requests_active`, counters
  `zipage_requests_completed_total` / `zipage_prompt_tokens_total` /
  `zipage_generation_tokens_total`, and histograms `zipage_ttft_seconds`,
  `zipage_tpot_seconds`, `zipage_request_duration_seconds`, etc.).
- `POST /reset` (alias `POST /admin/reset`): testing reset. Drops queued
  requests and sessions, releases KV/GDN/MTP state, clears prefix snapshots
  and CPU/GPU memory-staging accounting, resets metrics, conversation caches
  and the request log. Active streams receive an `engine reset` error.

```shell
curl http://127.0.0.1:8000/stats
curl http://127.0.0.1:8000/metrics
```

### Speculative Decoding

Zipage supports lossless speculative decoding for Qwen3.5 hybrid models. Draft
tokens are verified by the target model in one CUDA-graph forward pass (up to
`K` draft tokens plus a bonus token) with exact greedy or temperature sampling.
Hybrid recurrent/conv states are snapshotted per verified token so rejected
suffixes roll back cleanly.

Qwen3.5 checkpoints include a built-in **MTP head** (`mtp.*` weights: FC
projection of normed token embedding + target hidden state, one full-attention
decoder layer, final norm, sharing target embeddings and `lm_head`). Zipage
loads this head automatically and uses it as the default draft head for
speculative decoding, so no separate draft checkpoint is required:

```shell
zipage-serve Qwen3.5-9B --port 8000
# equivalent explicit form:
zipage-serve Qwen3.5-9B --port 8000 --cuda-graph --mtp --speculative-tokens 6
```

The MTP head keeps its own per-sequence KV context built from target prefill /
decode hidden states, uses CUDA-graph unrolled drafting, rolls back via KV
context length plus target hidden snapshots, and performs a one-step catch-up
entry when the bonus token is accepted. Draft steps after the first are
computed from the head's recursive hidden state; after target verification, a
single captured KV-only refresh pass rewrites the accepted entries with the
true target hidden states so context drift does not accumulate. Draft logits
are evaluated only over a fixed candidate vocabulary (a static prefix plus
recent context tokens, `--speculative-draft-vocab`, default 16384) instead of
the full 248k-row output head; verification always uses the full target
vocabulary and exact accept/residual rules, so the output distribution is
unchanged. Its context pages come from a bounded pool (64-512 pages) and are
freed when requests/sessions close.

### ReplaySSM State (GatedDeltaNet)

For Qwen3.5's GatedDeltaNet layers, Zipage uses ReplaySSM
([paper](https://arxiv.org/abs/2610.13778)) by default (`--replayssm`). Each
request has a fp32 checkpoint state in a shared slot pool plus a circular ring
of recent delta-rule inputs (`d`, `k` in activation bf16 and `g` in fp32; no
low-precision state quantization). Normal decode and speculative verification
reconstruct outputs from the checkpoint + ring in a single kernel; a flush
every `--replayssm-buffer-len` tokens (default 16) folds the committed history
into the checkpoint. Speculative rollback only adjusts ring cursors
(`write_pos`, `cache_base`), so verification no longer writes a full recurrent
state snapshot per draft token and commit no longer copies T state snapshots.
The ring window is sized for the configured speculative draft length; the
checkpoint is transposed once at prefill and materialized for chunked/session
prefill continuations. On Qwen3.5-9B with 8 active slots the shared ReplaySSM
pool is ~514 MiB and replaces the per-request recurrent states, graph-slot
copies and multi-token verify snapshots (about 2 GiB of recurrent buffers),
while decode throughput is unchanged or slightly faster. Disable with
`--no-replayssm`.

Alternatives:

```shell
# External draft model (explicit --draft-model takes precedence over MTP):
zipage-serve Qwen3.5-9B --port 8000 --no-mtp \
  --draft-model Qwen3.5-0.8B --speculative-tokens 4
# n-gram lookup drafting without a draft model or MTP:
zipage-serve Qwen3.5-9B --port 8000 --no-mtp --no-auto-draft-model \
  --speculative-tokens 4
```

When `--no-mtp` is used for a larger Qwen3.5 model, a sibling `Qwen3.5-0.8B`
checkpoint next to the target model directory is detected automatically
(`--no-auto-draft-model` disables it). CUDA graphs are enabled automatically
when speculative decoding is active. With the built-in MTP head, up to
`--speculative-max-batch` (default 4) concurrent decode sequences share one
batched draft graph and one batched verify graph per step; larger batches or
external draft/ngram sources fall back to standard batched decode / serialized
speculation (MTP draft state is kept in sync on normal decode steps).

Measured on an RTX 5090 D (32 GB, WSL) with Qwen3.5-9B BF16 weights (no
quantization), built-in MTP head, adaptive draft length, candidate draft vocab
16384, and greedy decoding: with the default `--speculative-tokens 6`,
single-stream decode-step throughput is about 270-290 tok/s on code generation,
~180 tok/s on prose explanation, and ~420 tok/s on structured counting output
(with `--speculative-tokens 12`, counting output reaches ~550 tok/s). Prose at
temperature 1.0 with lossless stochastic speculative sampling runs at
~165-190 tok/s. Four concurrent requests share the batched MTP draft/verify
graphs and reach ~500-560 tok/s aggregate wall throughput (~580-665 tok/s
decode-step throughput) on the same hardware. ReplaySSM (default) keeps decode
throughput within noise of the snapshot path (~285 tok/s code, ~181 tok/s
prose, ~420 tok/s counting in the same setup) while removing the per-token
recurrent state snapshots and roughly halving recurrent-state memory traffic. Speculative decoding uses the
full target vocabulary for verification with exact greedy argmax and exact
temperature accept/residual sampling; batched verification kernels can differ
from single-token decode by floating-point rounding on near-tied logits, but
the underlying model math and sampling distribution are unchanged.
`/stats.timings` exposes `spec_calls`, `spec_draft`, `spec_tokens`, and
`spec_bonus` for monitoring acceptance; during speculative steps
`timings.decode` reports effective per-generated-token latency while
`timings.decode_step` reports the full verification step time.

Glossary of relevant server flags:

- `--mtp / --no-mtp`: use the checkpoint's built-in MTP head as draft source
  when available (default enabled).
- `--draft-model PATH`: explicit external draft model path/name (e.g.
  `Qwen3.5-0.8B`); overrides MTP and defaults `--speculative-tokens` to 4.
- `--speculative-tokens N`: maximum draft tokens verified per step (0 disables;
  defaults to 6 for the built-in MTP head and 4 for external draft models).
- `--speculative-adaptive / --no-speculative-adaptive`: dynamically choose the
  per-step draft length up to `--speculative-tokens` from observed acceptance
  (default enabled; MTP draft head only).
- `--speculative-stochastic / --no-speculative-stochastic`: for temperature > 0
  decoding, sample draft tokens at the target temperature and use lossless
  speculative accept/residual sampling (default enabled; MTP draft head only).
- `--speculative-max-batch N`: maximum concurrent sequences verified together
  in one batched MTP speculative step (default 4).
- `--speculative-draft-vocab N`: draft-head candidate vocabulary size (static
  token-id prefix plus recent context tokens; default 16384; 0 = full
  vocabulary). Verification remains full-vocabulary and lossless.
- `--speculative-draft-window N`: recent-context window scanned for dynamic
  candidate tokens (default 4096).
- `--speculative-draft-cjk N`: reserve N static candidate slots for CJK tokens
  (default 8192; with the default 16384-slot candidate vocabulary this
  substantially increases Chinese draft acceptance).
- `--replayssm / --no-replayssm`: use ReplaySSM checkpoint+ring state for
  GatedDeltaNet layers (default enabled; fp32 checkpoint, bf16 ring inputs).
- `--replayssm-buffer-len N`: ReplaySSM ring window between checkpoint flushes
  (default 16).
- `--auto-draft-model / --no-auto-draft-model`: when not using MTP, auto-use a
  sibling `Qwen3.5-0.8B` for larger Qwen3.5 models (default enabled).
- `--cuda-graph`: capture decode and verification graphs (auto-enabled with
  speculative decoding).

### Claude Code Integration

`zipage-serve` directly exposes the Anthropic Messages API, so no separate
adapter is needed. Start the server:

```shell
zipage-serve Qwen3.5-9B --port 8000 --log-requests
```

Then point Claude Code at it in another terminal:

```shell
export ANTHROPIC_BASE_URL=http://127.0.0.1:8000
export ANTHROPIC_AUTH_TOKEN=sk-zipage
export ANTHROPIC_MODEL=Qwen3.5-9B
claude
```

- `ANTHROPIC_MODEL` should match the model name passed to `zipage-serve`;
  `ANTHROPIC_AUTH_TOKEN` is only a placeholder.
- For long sessions, increase `--kv-budget` / `--min-pages` if the model
  forgets earlier context or compression makes turns slow (defaults: dynamic
  KV budget with `--kv-budget 4864` minimum (20 pages x 256 tokens), `--kv-ratio 0.2`, and
  `--max-model-len` defaulting to the model's `max_position_embeddings`).
  `--log-requests` prints session reuse and token usage for debugging.
  For debugging, pass `--request-log [PATH]` to write detailed per-request
  session diagnostics as JSONL (default path
  `~/.cache/zipage/anthropic_requests.jsonl`) and expose the latest entries
  via `/stats` `recent_requests`; disabled by default.
- `--fp8-weights` (off by default) quantizes Qwen3.5 linear layers to FP8 E4M3
  with per-channel weight scales; decode uses an FP8 GEMV kernel, prefill uses
  dynamic per-row activation quantization + `torch._scaled_mm`. Norms,
  embeddings and `lm_head` stay BF16. Validate output quality before relying on
  it.
- `--cuda-graph` captures decode forward with CUDA graphs (batches up to 8;
  automatically enabled when speculative decoding is active, otherwise opt-in
  with default eager). Speculative decoding uses Qwen3.5's built-in MTP head
  by default (`--no-mtp` disables it and allows an external draft model or
  sibling `Qwen3.5-0.8B` fallback); see Speculative Decoding above.
- `--thinking-mode auto|on|off` controls Qwen3.5 thinking (default `auto`:
  only when the Anthropic request sets `thinking.type = "enabled"`). Disabling
  thinking for normal turns significantly lowers response latency.
- `--enable-prefix-cache`: for hybrid models, automatically discover the
  longest common block-aligned prefix shared with recent prompts using
  per-block chained hashes (the same xxhash chain scheme as `BlockManager`,
  without sharing raw KV blocks); no chat-template or system/tools special
  casing. Snapshot target KV pages, GDN state and MTP context at that block
  boundary (CPU memory), and restore it for later requests sharing the prefix.
  The first request only seeds the hash index; the second with a shared prefix
  captures the snapshot; subsequent matches skip re-prefilling that prefix.
- `--prefix-cache-cpu-mb N` (default 2048) and `--prefix-cache-gpu-mb N`
  (default 512) bound the CPU snapshot store (LRU-evicted) and the temporary
  GPU staging buffers used while copying snapshots. `/stats.memory` and the
  Prometheus `zipage_cpu_offload_*` / `zipage_gpu_transient_bytes` metrics
  report usage, budgets, peaks, evictions and rejections.
- `--enable-compressed-prefix-cache` (with `--enable-prefix-cache`, for
  full-attention models) treats a compressed KV + attention-score state as an
  opaque reusable snapshot keyed by the original token block-chain hash at a
  block-aligned common prefix. Zero-copy shared KV blocks are currently
  disabled because attention-score state is indexed by physical block and must
  remain request-local; snapshots copy private KV and score state. Long
  compressed prefixes can be restored from the state snapshot and then
  continue prefilling.
- `--enable-mixed-chunk`: opt-in mixed prefill/decode batches. Running decode
  requests take one token from the prefill token budget and run as 1-token
  queries in the same eager forward as chunked prefills; speculative decoding
  still runs on decode-only steps. `/stats.timings` reports `mixed_steps` and
  `mixed_tokens`.
- OpenAI and Anthropic request bodies accept an optional integer `priority`
  (higher is more urgent). The scheduler prefers higher priority, continues
  active partial prefills and cache-friendly requests within equal priority,
  and preempts lower-priority running requests before higher-priority ones.
- For long agent prompts, `--min-pages 64 --max-num-batched-tokens 16384`
  avoids repeated 256-token prefill/compress cycles (measured 12.8k-token
  prompt TTFT 2.63s -> 1.78s), at the cost of a smaller max concurrency
  (7 vs 16 on a 32GB Qwen3.5-9B setup).
- If Claude Code runs on the Windows host while the server runs in WSL, bind
  the server with `--host 0.0.0.0` and use `http://<wsl-ip>:8000`.
- Tool use relies on the model emitting the chat template's `<tool_call>` XML;
  Qwen3.5-9B is recommended. Qwen3.5 thinking output before `</think>` is
  returned as Anthropic `thinking` content blocks instead of leaking into the
  text answer. Image inputs are replaced with `[image omitted]`.
- The server also exposes Anthropic `/v1/messages/count_tokens`, OpenAI
  `/v1/chat/completions` and `/v1/completions`, plus `/v1/models` and
  `/health` on the same port.
  `/health` returns 503 when the serve thread has died or the engine reported
  an error. Cached conversations are capped to the engine's session/slot
  capacity (oldest idle conversations are evicted), and admission exhaustion
  is reported as HTTP 429 instead of failing inside the engine.

## Terminal Chat CLI

`zipage-chat` starts a multi-turn terminal chat session backed by the
persistent session engine (compressed KV cache and recurrent state are reused
between turns; only the new user turn is suffix-prefilled).

```shell
zipage-chat Qwen3.5-0.8B
zipage-chat /mnt/e/models/Qwen3-0.6B --kv-budget 2048 --max-tokens 512
```

- `model` can be a path or a short name looked up in `./models`, `/mnt/e/models`,
  `~/models`, or colon-separated `ZIPAGE_MODEL_DIR`.
- Default KV budget is dynamic: `total_pages = max(min_pages, floor(L * ratio / block_size))`,
  with `ratio=0.2` (`--kv-ratio`), default block/page size 256 tokens (`--block-size`),
  and minimum 20 total pages (`--min-pages`, derived from `--kv-budget 4864` =
  19 compressed blocks + 1 active page). Set `--kv-ratio 0` to use a fixed budget.
- Common options: `--temperature`, `--max-tokens`, `--max-model-len`,
  `--max-num-batched-tokens`, `--system-prompt`, `--no-chat-template`,
  `--enable-async-compress`, `--use-global-score`, `--use-redundancy`,
  `--enable-pooling`, `--use-attention-sink`, `--gpu-memory-utilization`,
  `--cuda-graph`, `--mtp/--no-mtp`, `--draft-model`, `--speculative-tokens`,
  `--no-auto-draft-model`, `--debug` (print KV page usage after each reply),
  `--color auto|always|never` (terminal colors; respect `NO_COLOR`).
- In-chat commands: `/clear` resets the session, `/help`, `/exit` or `/quit`.
- Run `zipage-chat --help` for all options.

## Testing

```shell
pytest -q
```

The unit/kernel test suite skips the long-running service-level tests by
default. To run them (they start a real `zipage-serve`, load a model, send
concurrent HTTP requests and exercise prefix-cache/reset paths):

```shell
ZIPAGE_RUN_SCALE_TESTS=1 ZIPAGE_TEST_MODEL=/mnt/e/models/Qwen3.5-9B \
    pytest -q -s tests/test_service_scale.py
```

Optional: `ZIPAGE_SCALE_REQUESTS` (default 24),
`ZIPAGE_SCALE_STARTUP_TIMEOUT` (default 600 seconds) and
`ZIPAGE_TEST_EXTRA_ARGS` (extra `zipage-serve` flags).

## Citation

If you use Zipage for your research, please cite our paper:

```
@misc{liao2026zipagemaintainhighrequest,
      title={Zipage: Maintain High Request Concurrency for LLM Reasoning through Compressed PagedAttention}, 
      author={Mengqi Liao and Lu Wang and Chaoyun Zhang and Bo Qiao and Si Qin and Qingwei Lin and Saravan Rajmohan and Dongmei Zhang and Huaiyu Wan},
      year={2026},
      eprint={2603.08743},
      archivePrefix={arXiv},
      primaryClass={cs.DC},
      url={https://arxiv.org/abs/2603.08743}, 
}
```

## Acknowledgements

This project was developed with reference to [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm). We appreciate the ideas and implementation patterns it provides, which helped inform parts of our design and engineering decisions.

Thanks to the Nano-vLLM authors and contributors for open-sourcing and maintaining the project.
