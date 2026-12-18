"""Draft model runner for lossless speculative decoding.

Runs a smaller same-family hybrid Qwen3.5 model on a single fixed draft
context slot.  The draft context is lazily synchronized to the target
sequence tokens and CUDA-graph single-token decoding is used to generate
draft tokens greedily.  Draft linear-attention states are snapshotted after
each draft token so the target verifier can roll the draft state back to the
accepted prefix.
"""

from __future__ import annotations

import math
import time
import functools

import torch
from transformers import AutoConfig, AutoTokenizer

from zipage.models import AutoModelForCausalLM
from zipage.utils.context import set_context, reset_context
from zipage.utils.loader import load_model


def _restore_torch_defaults(init):
    @functools.wraps(init)
    def wrapped(self, *args, **kwargs):
        prev_dtype = torch.get_default_dtype()
        prev_device = torch.get_default_device()
        try:
            return init(self, *args, **kwargs)
        finally:
            torch.set_default_dtype(prev_dtype)
            torch.set_default_device(prev_device)

    return wrapped


class DraftRunner:
    @staticmethod
    def _kv_layer_count(hf_config) -> int:
        layer_types = getattr(hf_config, "layer_types", None) or []
        return (
            sum(1 for t in layer_types if t != "linear_attention")
            if layer_types
            else int(hf_config.num_hidden_layers)
        )

    @staticmethod
    def _draft_max_pages(target_config, max_T: int, block_size: int) -> int:
        draft_max_context = int(
            getattr(target_config, "draft_max_context", 4096) or 0
        )
        if draft_max_context <= 0:
            draft_max_context = int(target_config.max_model_len)
        draft_capacity = min(
            int(target_config.max_model_len), draft_max_context
        )
        return (
            draft_capacity + max_T + block_size - 1
        ) // block_size + 2

    @_restore_torch_defaults
    def __init__(self, model_path: str, target_config):
        self.model_path = model_path
        self.target_config = target_config
        self.block_size = target_config.kvcache_block_size
        self.max_T = max(int(target_config.speculative_tokens), 2)

        hf_config = AutoConfig.from_pretrained(model_path)
        text_config = getattr(hf_config, "text_config", None)
        if text_config is not None:
            dtype = getattr(text_config, "dtype", None) or getattr(
                hf_config, "dtype", None
            ) or torch.bfloat16
            if isinstance(dtype, str):
                dtype = getattr(torch, dtype)
            text_config.dtype = dtype
            if getattr(text_config, "vocab_size", None) is None and getattr(
                hf_config, "vocab_size", None
            ) is not None:
                text_config.vocab_size = hf_config.vocab_size
            hf_config = text_config
        else:
            dtype = getattr(hf_config, "dtype", None) or torch.bfloat16
            if isinstance(dtype, str):
                dtype = getattr(torch, dtype)
            hf_config.dtype = dtype
        self.hf_config = hf_config
        self.dtype = hf_config.dtype
        self._validate_vocab_compatibility(model_path, hf_config)

        torch.set_default_dtype(self.dtype)
        torch.set_default_device("cuda")
        t0 = time.perf_counter()
        print(
            f"[zipage] loading draft model from {model_path} ...", flush=True
        )
        self.model = AutoModelForCausalLM(hf_config)
        load_model(self.model, model_path)
        print(
            f"[zipage] draft model loaded in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

        self.num_kv_layers = self._kv_layer_count(hf_config)
        num_kv_heads = hf_config.num_key_value_heads
        head_dim = getattr(hf_config, "head_dim", None) or (
            hf_config.hidden_size // hf_config.num_attention_heads
        )
        max_pages = self._draft_max_pages(
            target_config, self.max_T, self.block_size
        )
        self.max_pages = max_pages
        self.kv_cache = torch.empty(
            2,
            self.num_kv_layers,
            max_pages,
            self.block_size,
            num_kv_heads,
            head_dim,
            dtype=self.dtype,
            device="cuda",
        )
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1
        assert layer_id == self.num_kv_layers, (
            f"draft kv layers mismatch: {layer_id} vs {self.num_kv_layers}"
        )

        self.linear_modules = [
            module
            for module in self.model.modules()
            if hasattr(module, "graph_init_states")
        ]
        self.slot_id = (1 << 60) + 200000
        for module in self.linear_modules:
            module.graph_init_states([self.slot_id], torch.device("cuda"), self.dtype)
        self.slot_states = [
            module._states[self.slot_id] for module in self.linear_modules
        ]
        # Draft state snapshots after each draft forward step.
        self.snap_rec = [
            torch.empty(
                (self.max_T, *state["recurrent"].shape),
                dtype=state["recurrent"].dtype,
                device="cuda",
            )
            for state in self.slot_states
        ]
        self.snap_conv = [
            torch.empty(
                (self.max_T, *state["conv"].shape),
                dtype=state["conv"].dtype,
                device="cuda",
            )
            for state in self.slot_states
        ]

        # Fixed identity block table mapped to contiguous draft KV pages.
        self._block_tables = torch.arange(
            max_pages, dtype=torch.int32, device="cuda"
        ).view(1, max_pages)
        self._input_ids = torch.zeros(1, dtype=torch.int64, device="cuda")
        self._positions = torch.zeros(1, dtype=torch.int64, device="cuda")
        self._slot_mapping = torch.zeros(1, dtype=torch.int32, device="cuda")
        self._context_lens = torch.ones(1, dtype=torch.int32, device="cuda")
        self._logits = torch.zeros(
            (1, int(hf_config.vocab_size)), dtype=self.dtype, device="cuda"
        )
        self._draft_tokens = torch.zeros(
            self.max_T, dtype=torch.int64, device="cuda"
        )
        self._host = dict(
            input_ids=torch.zeros(1, dtype=torch.int64, device="cpu", pin_memory=True),
            positions=torch.zeros(1, dtype=torch.int64, device="cpu", pin_memory=True),
            slot_mapping=torch.zeros(1, dtype=torch.int32, device="cpu", pin_memory=True),
            context_lens=torch.ones(1, dtype=torch.int32, device="cpu", pin_memory=True),
        )
        # Dedicated pinned staging buffers for bonus catch-up (no sync).
        self._advance_host = dict(
            input_ids=torch.zeros(1, dtype=torch.int64, device="cpu", pin_memory=True),
            positions=torch.zeros(1, dtype=torch.int64, device="cpu", pin_memory=True),
            slot_mapping=torch.zeros(1, dtype=torch.int32, device="cpu", pin_memory=True),
            context_lens=torch.ones(1, dtype=torch.int32, device="cpu", pin_memory=True),
        )
        # Warm up prefill kernels so the first request does not pay JIT cost.
        try:
            self._prefill_tokens([0, 0], 0, 0)
        finally:
            self._reset_slot_states()
        self._draft_pool = None
        self._draft_graphs = {}
        for k in range(1, self.max_T + 1):
            self._capture_unrolled_graph(k)
        self._reset_slot_states()
        self._ctx_request_id = None
        self._processed_len = 0
        self._draft_kv_len = 0
        self._last_prefix_len = 0
        self._last_prefix_kv_len = 0
        self._last_k = 0

    def _validate_vocab_compatibility(self, model_path, draft_hf_config):
        target_hf = getattr(self.target_config, "hf_config", None)
        target_vocab = int(
            getattr(target_hf, "vocab_size", 0) or 0
        )
        draft_vocab = int(
            getattr(draft_hf_config, "vocab_size", 0) or 0
        )
        if target_vocab and draft_vocab and target_vocab != draft_vocab:
            raise ValueError(
                "Draft/target vocab_size mismatch: "
                f"draft={draft_vocab}, target={target_vocab}; "
                "cross-vocabulary drafting is unsupported"
            )
        target_model = getattr(self.target_config, "model", None)
        if not target_model:
            return
        try:
            target_tokenizer = AutoTokenizer.from_pretrained(target_model)
            draft_tokenizer = AutoTokenizer.from_pretrained(model_path)
        except Exception as exc:
            raise ValueError(
                "Unable to verify draft/target tokenizer compatibility"
            ) from exc
        target_map = target_tokenizer.get_vocab()
        draft_map = draft_tokenizer.get_vocab()
        if (
            target_map != draft_map
            or target_tokenizer.get_added_vocab()
            != draft_tokenizer.get_added_vocab()
        ):
            raise ValueError(
                "Draft tokenizer vocabulary does not match target tokenizer; "
                "cross-vocabulary drafting is unsupported"
            )
        for name, mapping, size in (
            ("target", target_map, target_vocab),
            ("draft", draft_map, draft_vocab),
        ):
            if size and mapping and max(mapping.values()) >= size:
                raise ValueError(
                    f"{name} tokenizer contains token ids beyond its "
                    f"embedding vocab_size={size}"
                )

    def _reset_slot_states(self):
        for state in self.slot_states:
            state["conv"].zero_()
            state["recurrent"].zero_()

    def _set_decode_context(self):
        set_context(
            False,
            slot_mapping=self._slot_mapping,
            context_lens=self._context_lens,
            block_tables=self._block_tables,
            seq_ids=[self.slot_id],
        )

    @torch.inference_mode()
    def _draft_step_ops(self, step: int):
        """GPU-side single greedy draft step (used inside captures)."""
        logits = self.model.compute_logits(
            self.model(self._input_ids, self._positions)
        )
        self._logits.copy_(logits)
        tok = torch.argmax(self._logits[0]).to(torch.int64).view(1)
        self._draft_tokens[step : step + 1].copy_(tok)
        # Save linear-attention state snapshot after this token.
        rec_dst = [buf[step] for buf in self.snap_rec]
        rec_src = [state["recurrent"] for state in self.slot_states]
        conv_dst = [buf[step] for buf in self.snap_conv]
        conv_src = [state["conv"] for state in self.slot_states]
        torch._foreach_copy_(rec_dst, rec_src)
        torch._foreach_copy_(conv_dst, conv_src)
        # Advance the next-token inputs on GPU.
        self._input_ids.copy_(tok)
        self._positions.add_(1)
        self._slot_mapping.add_(1)
        self._context_lens.add_(1)

    @torch.inference_mode()
    def _capture_unrolled_graph(self, k: int):
        graph = torch.cuda.CUDAGraph()
        capture_stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        # Warmup on side stream (also compiles kernels for all ops).
        self._set_decode_context()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            for j in range(k):
                self._draft_step_ops(j)
        torch.cuda.current_stream().wait_stream(capture_stream)
        torch.cuda.synchronize()
        self._set_decode_context()
        with torch.cuda.graph(graph, self._draft_pool, stream=capture_stream):
            for j in range(k):
                self._draft_step_ops(j)
        torch.cuda.synchronize()
        reset_context()
        if self._draft_pool is None:
            self._draft_pool = graph.pool()
        self._draft_graphs[k] = graph
        # Restore neutral values for the next capture/warmup.
        self._input_ids.zero_()
        self._positions.zero_()
        self._slot_mapping.zero_()
        self._context_lens.fill_(1)
        self._draft_tokens.zero_()
        self._reset_slot_states()

    @torch.inference_mode()
    def _decode_one(self, token_id: int, abs_pos: int, kv_pos: int) -> int:
        # Fallback single-token decode (k == 1 or uncaptured k).
        host = self._host
        host["input_ids"][0] = token_id
        host["positions"][0] = abs_pos
        host["slot_mapping"][0] = kv_pos
        host["context_lens"][0] = kv_pos + 1
        self._input_ids.copy_(host["input_ids"], non_blocking=True)
        self._positions.copy_(host["positions"], non_blocking=True)
        self._slot_mapping.copy_(host["slot_mapping"], non_blocking=True)
        self._context_lens.copy_(host["context_lens"], non_blocking=True)
        if 1 not in self._draft_graphs:
            # Lazy capture for k=1.
            graph = torch.cuda.CUDAGraph()
            self._set_decode_context()
            with torch.cuda.graph(graph, self._draft_pool):
                self._logits.copy_(
                    self.model.compute_logits(
                        self.model(self._input_ids, self._positions)
                    )
                )
            reset_context()
            if self._draft_pool is None:
                self._draft_pool = graph.pool()
            self._draft_graphs[1] = graph
        self._draft_graphs[1].replay()
        tok = torch.argmax(self._logits[0]).to(torch.int64).item()
        return int(tok)

    @torch.inference_mode()
    def _prefill_tokens(
        self, token_ids: list[int], abs_pos_start: int, kv_start: int
    ):
        """Process a suffix of sequence tokens through the draft model."""
        if not token_ids:
            return
        chunk_size = 4096
        pos0 = abs_pos_start
        kv0 = kv_start
        for start in range(0, len(token_ids), chunk_size):
            chunk = token_ids[start : start + chunk_size]
            L = len(chunk)
            input_ids = torch.tensor(
                chunk, dtype=torch.int64, device="cuda"
            )
            positions = torch.arange(
                pos0, pos0 + L, dtype=torch.int64, device="cuda"
            )
            slots = torch.arange(
                kv0, kv0 + L, dtype=torch.int32, device="cuda"
            )
            cu_q = torch.tensor([0, L], dtype=torch.int32, device="cuda")
            cu_k = torch.tensor(
                [0, kv0 + L], dtype=torch.int32, device="cuda"
            )
            block_tables = (
                self._block_tables if kv0 > 0 else None
            )
            set_context(
                True,
                cu_seqlens_q=cu_q,
                cu_seqlens_k=cu_k,
                max_seqlen_q=L,
                max_seqlen_k=kv0 + L,
                slot_mapping=slots,
                context_lens=None,
                block_tables=block_tables,
                seq_ids=[self.slot_id],
            )
            try:
                self.model(input_ids, positions)
            finally:
                reset_context()
            pos0 += L
            kv0 += L

    def _snapshot(self, step: int):
        rec_dst = [buf[step] for buf in self.snap_rec]
        rec_src = [state["recurrent"] for state in self.slot_states]
        conv_dst = [buf[step] for buf in self.snap_conv]
        conv_src = [state["conv"] for state in self.slot_states]
        if rec_dst:
            torch._foreach_copy_(rec_dst, rec_src)
        if conv_dst:
            torch._foreach_copy_(conv_dst, conv_src)

    def _restore_snapshot(self, step: int):
        rec_dst = [state["recurrent"] for state in self.slot_states]
        rec_src = [buf[step] for buf in self.snap_rec]
        conv_dst = [state["conv"] for state in self.slot_states]
        conv_src = [buf[step] for buf in self.snap_conv]
        if rec_dst:
            torch._foreach_copy_(rec_dst, rec_src)
        if conv_dst:
            torch._foreach_copy_(conv_dst, conv_src)

    def _sync_context(self, seq, target_prefix_len: int, extra_tokens: int):
        max_ctx = self.max_pages * self.block_size - extra_tokens
        delta = target_prefix_len - self._processed_len
        need_reset = (
            self._ctx_request_id != seq.request_id
            or self._processed_len > target_prefix_len
            or self._draft_kv_len + delta > max_ctx
        )
        if need_reset:
            self._reset_slot_states()
            new_request = self._ctx_request_id != seq.request_id
            self._ctx_request_id = seq.request_id
            # Keep the tail if the sequence is longer than the draft context
            # budget.  When rebuilding solely because the window filled up,
            # keep a shorter tail so rebuilds are amortized rather than done
            # on every decode step.
            if not new_request and target_prefix_len > max_ctx:
                keep = max(1, max_ctx // 2)
            else:
                keep = max_ctx
            start_abs = max(0, target_prefix_len - keep)
            tokens = seq.token_ids[start_abs:target_prefix_len]
            self._prefill_tokens(tokens, start_abs, 0)
            self._processed_len = target_prefix_len
            self._draft_kv_len = len(tokens)
            return
        if self._processed_len < target_prefix_len:
            tokens = seq.token_ids[self._processed_len:target_prefix_len]
            self._prefill_tokens(tokens, self._processed_len, self._draft_kv_len)
            self._processed_len = target_prefix_len
            self._draft_kv_len += len(tokens)

    @torch.inference_mode()
    def draft(self, seq, k: int):
        k = min(k, self.max_T)
        token_ids = seq.token_ids
        if not token_ids or k < 1:
            return None
        target_prefix_len = len(token_ids) - 1
        self._sync_context(seq, target_prefix_len, k + 1)
        if (
            self._processed_len != target_prefix_len
            or self._draft_kv_len + k + 1
            > self.max_pages * self.block_size
        ):
            return None
        prefix_kv = self._draft_kv_len
        if k in self._draft_graphs:
            host = self._host
            host["input_ids"][0] = seq.last_token
            host["positions"][0] = target_prefix_len
            host["slot_mapping"][0] = prefix_kv
            host["context_lens"][0] = prefix_kv + 1
            self._input_ids.copy_(host["input_ids"], non_blocking=True)
            self._positions.copy_(host["positions"], non_blocking=True)
            self._slot_mapping.copy_(host["slot_mapping"], non_blocking=True)
            self._context_lens.copy_(host["context_lens"], non_blocking=True)
            self._draft_graphs[k].replay()
            drafts = (
                self._draft_tokens[:k].to("cpu", non_blocking=False).tolist()
            )
        else:
            input_token = seq.last_token
            kv_pos = prefix_kv
            drafts = []
            for j in range(k):
                tok = self._decode_one(input_token, target_prefix_len + j, kv_pos)
                drafts.append(tok)
                kv_pos += 1
                self._snapshot(j)
                input_token = tok
        self._last_prefix_len = target_prefix_len
        self._last_prefix_kv_len = prefix_kv
        self._last_k = k
        # Track optimistic progress until commit/rollback.
        self._processed_len = target_prefix_len + k
        self._draft_kv_len = prefix_kv + k
        return drafts

    @torch.inference_mode()
    def commit(self, seq, p: int):
        if self._ctx_request_id != seq.request_id:
            return
        k = self._last_k
        if p < k:
            self._restore_snapshot(max(p - 1, 0))
        self._processed_len = self._last_prefix_len + p
        self._draft_kv_len = self._last_prefix_kv_len + p
        self._last_k = 0

    @torch.inference_mode()
    def advance_one(self, token_id: int):
        """Advance the draft context by one already-accepted token (no sync)."""
        if token_id is None:
            return
        if self._draft_kv_len >= self.max_pages * self.block_size:
            raise RuntimeError("Draft KV cache capacity exceeded")
        abs_pos = self._processed_len
        kv_pos = self._draft_kv_len
        if 1 in self._draft_graphs:
            host = self._advance_host
            host["input_ids"][0] = int(token_id)
            host["positions"][0] = abs_pos
            host["slot_mapping"][0] = kv_pos
            host["context_lens"][0] = kv_pos + 1
            self._input_ids.copy_(host["input_ids"], non_blocking=True)
            self._positions.copy_(host["positions"], non_blocking=True)
            self._slot_mapping.copy_(host["slot_mapping"], non_blocking=True)
            self._context_lens.copy_(host["context_lens"], non_blocking=True)
            self._draft_graphs[1].replay()
        else:
            self._decode_one(int(token_id), abs_pos, kv_pos)
        self._processed_len += 1
        self._draft_kv_len += 1
