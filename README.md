<p align="center">
<img width="400" src="assets/logo.png">
</p>


# Zipage

A high-concurrency LLM offline inference engine based on PagedAttention and KV cache compression.

## Key Features

* **High Concurrency** - This project builds on PagedAttention and supports KV cache compression. The memory required for each request remains **constant**, thereby sustaining high concurrency.
* **Optimization Suite** - Asynchronous decoding and compression, Prefix caching, Tensor Parallelism, etc.

Supported models
- Qwen2 / Qwen3 / Llama causal LM checkpoints (e.g. Qwen3-0.6B, MiniCPM5-1B)
- Qwen3.5 text backbone (e.g. Qwen3.5-0.8B, text-only; vision/MTP weights skipped)
- MiniCPM-V-4.7 text backbone (e.g. MiniCPM-V-4.7-1B, text-only; vision weights skipped)

Note: hybrid linear-attention models (Qwen3.5 / MiniCPM-V-4.7) run the
GatedDeltaNet layers through `flash-linear-attention`, require `tensor_parallel_size=1`,
`enforce_eager=True`, and disable prefix caching. Vision inputs are not supported yet.

TODO
- [x] Online engine (streaming request API + OpenAI-compatible example server).
- [x] Support chunked prefilling (compress KV once all pages are full before the next prefill chunk).
- [ ] Adaptive KV cache budget.
- [ ] More sampling algorithms.
- [ ] Support more models, including VLM.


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
- `Qwen3.5` / `MiniCPM-V-4.7` hybrid text backbones currently require
  `tensor_parallel_size=1`, `enforce_eager=True`, and prefix caching is
  automatically disabled.

```
conda create --name zipage python=3.12
conda activate zipage

# CUDA 12.8+ (choose the wheel index matching your driver)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

pip install "triton>=3.9.0" "transformers>=5.18.0" "safetensors>=0.4.0"
pip install "flash-linear-attention>=0.6.1"
pip install "flash-attn>=2.6.0" --no-build-isolation
```

Install

```
git clone https://xxx.git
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


path = './models/qwen3_8b'
llm = LLM(
    path,
    gpu_memory_utilization=0.9,
    max_cache_blocks_per_seq=8,
    enable_async_compress=True,
    enable_hybrid_engine=True,
    enable_prefix_cache=True,
    use_global_score=True,
    use_similarity=True,
    lightning_similarity=True,
    enable_pooling=True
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
llm.close_session("chat-1")  # release KV blocks, query cache, and hybrid state

llm.stop()
```

For sessions, the prompt passed to a subsequent `add_request(..., session_id=...)`
should contain only the new user turn's tokens (the tokenized delta), not the full
conversation history. `abort()` on a session turn destroys that session's state.

An OpenAI-compatible streaming server example is in `examples/openai_server.py`
(requires `pip install fastapi uvicorn`):

```shell
python examples/openai_server.py --model /path/to/model --port 8000
```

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
  with `ratio=0.2` (`--kv-ratio`) and minimum 9 pages (`--min-pages`, derived from
  `--kv-budget 2048` = 8 compressed blocks + 1 active page). Set `--kv-ratio 0`
  to use a fixed budget.
- Common options: `--temperature`, `--max-tokens`, `--max-model-len`,
  `--max-num-batched-tokens`, `--system-prompt`, `--no-chat-template`,
  `--enable-async-compress`, `--use-global-score`, `--use-redundancy`,
  `--enable-pooling`, `--use-attention-sink`, `--gpu-memory-utilization`,
  `--debug` (print KV page usage after each reply), `--color auto|always|never`
  (terminal colors; respect `NO_COLOR`).
- In-chat commands: `/clear` resets the session, `/help`, `/exit` or `/quit`.
- Run `zipage-chat --help` for all options.

## Benchmark

Inference on math benchmark (AMC 23, AIME 24, GSM8K)

```shell
bash scripts/mathbench.sh
```

Inference on LongBench

```shell
python examples/longbench_process.py
bash scripts/longbench.sh
```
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
