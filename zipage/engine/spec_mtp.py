"""Built-in MTP (multi-token prediction) draft runner for Qwen3.5 models.

Qwen3.5 checkpoints ship a single-layer MTP head (``mtp.fc``, two pre-FC
RMSNorms, one full-attention decoder layer, final RMSNorm) that shares the
target model's token embeddings and ``lm_head``.  Given the target trunk's
hidden state for token t and the embedding of token t+1, the head predicts
token t+2.  Recursively reusing the head with its own KV cache yields fast
draft tokens for speculative decoding without loading a separate draft model.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from itertools import zip_longest
import os
import time

import torch
import triton
from safetensors import safe_open

from zipage.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm
from zipage.kernel.sampling import (
    _sample_partial_kernel_seedptr,
    _sample_reduce_kernel,
)
from zipage.kernel.indexed_head import (
    indexed_lmhead,
    map_draft_tokens,
    build_inverse_map,
)
from zipage.kernel.rotary import partial_rotary
from zipage.layers.attention import store_kvcache
from zipage.utils.context import reset_context, set_context
from zipage.utils.loader import resolve_checkpoint_files


@dataclass
class _MtpState:
    block_table: list[int] = field(default_factory=list)
    ctx_len: int = 0
    # Number of oldest context tokens dropped by sliding-window eviction.
    # Stored KV entries keep their original RoPE positions, so new queries use
    # ``pos_offset + logical_slot`` to preserve relative positions.
    pos_offset: int = 0
    last_hidden: torch.Tensor | None = None
    valid: bool = True
    last_used: int = 0


class MtpRunner:
    def __init__(self, model_path: str, target_config, target_model):
        self.model_path = model_path
        self.target_config = target_config
        self.hf_config = target_config.hf_config
        self.target_model = target_model
        self.block_size = target_config.kvcache_block_size
        self.max_T = max(int(target_config.speculative_tokens), 1)
        self.max_batch = max(
            1, min(int(getattr(target_config, "speculative_max_batch", 4)), 8)
        )
        self.dtype = self.hf_config.dtype
        self.device = torch.device("cuda")
        self.embed = target_model.model.embed_tokens
        self.lm_head = target_model.lm_head
        self.rotary = target_model.model.rotary_emb
        self.vocab_size = int(
            getattr(self.hf_config, "vocab_size", 0)
            or self.lm_head.weight.shape[0]
        )
        req_vocab = int(getattr(target_config, "speculative_draft_vocab", 0) or 0)
        self.draft_vocab_size = (
            self.vocab_size
            if req_vocab <= 0
            else max(1, min(req_vocab, self.vocab_size))
        )
        self.candidate_mode = self.draft_vocab_size < self.vocab_size
        if self.candidate_mode:
            self.dyn_capacity = min(
                1024,
                max(1, self.draft_vocab_size // 16),
                self.draft_vocab_size - 1,
            )
            self.base_prefix = self.draft_vocab_size - self.dyn_capacity
        else:
            self.dyn_capacity = 0
            self.base_prefix = self.draft_vocab_size

        t0 = time.perf_counter()
        print(f"[zipage] loading built-in MTP head from {model_path} ...", flush=True)
        mcfg = _copy_config(self.hf_config)
        mcfg.layer_types = ["full_attention"]
        mcfg.num_hidden_layers = 1
        self.layer = Qwen3_5DecoderLayer(mcfg, 0).to(
            device=self.device, dtype=self.dtype
        )
        h = int(self.hf_config.hidden_size)
        eps = float(self.hf_config.rms_norm_eps)
        self.fc = torch.nn.Linear(
            2 * h, h, bias=False, device=self.device, dtype=self.dtype
        )
        self.pre_emb = Qwen3_5RMSNorm(h, eps=eps).to(
            device=self.device, dtype=self.dtype
        )
        self.pre_hid = Qwen3_5RMSNorm(h, eps=eps).to(
            device=self.device, dtype=self.dtype
        )
        self.norm = Qwen3_5RMSNorm(h, eps=eps).to(
            device=self.device, dtype=self.dtype
        )
        self._load_weights()
        for module in (self.layer, self.fc, self.pre_emb, self.pre_hid, self.norm):
            module.eval()
        self.hidden_size = h
        self.num_kv_heads = int(self.hf_config.num_key_value_heads)
        self.head_dim = int(
            getattr(self.hf_config, "head_dim", None)
            or (h // int(self.hf_config.num_attention_heads))
        )
        pages_per_ctx = (int(target_config.max_model_len) + self.block_size - 1) // self.block_size
        self.num_pages = min(512, max(64, 4 * pages_per_ctx))
        self.max_pages_width = max(2, pages_per_ctx + 4)
        self.max_pages_width = min(self.max_pages_width, self.num_pages)
        self._state_tick = 0
        self.k_cache = torch.zeros(
            (
                self.num_pages,
                self.block_size,
                self.num_kv_heads,
                self.head_dim,
            ),
            dtype=self.dtype,
            device=self.device,
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.layer.self_attn.attn.k_cache = self.k_cache
        self.layer.self_attn.attn.v_cache = self.v_cache
        self.free_pages = deque(range(self.num_pages))
        self.used_pages: set[int] = set()
        self.states: dict[int, _MtpState] = {}

        # Static graph buffers (batched over sequences).
        self._token_buf = torch.zeros(
            self.max_batch, dtype=torch.int64, device=self.device
        )
        self._hidden_buf = torch.zeros(
            self.max_batch, h, dtype=self.dtype, device=self.device
        )
        # Step-major layout so each step's ``[:bs]`` slice is contiguous.
        self._slots = torch.zeros(
            self.max_T, self.max_batch, dtype=torch.int32, device=self.device
        )
        self._positions = torch.zeros(
            self.max_T, self.max_batch, dtype=torch.int64, device=self.device
        )
        self._lens = torch.ones(
            self.max_T, self.max_batch, dtype=torch.int32, device=self.device
        )
        self._block_tables = torch.full(
            (self.max_batch, self.max_pages_width),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self._draft_tokens_gpu = torch.zeros(
            self.max_batch, self.max_T, dtype=torch.int64, device=self.device
        )
        self._draft_host = torch.zeros(
            self.max_batch,
            self.max_T,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self._draft_logits = torch.zeros(
            (self.max_T, self.max_batch, self.draft_vocab_size),
            dtype=self.dtype,
            device=self.device,
        )
        self._draft_temps = torch.zeros(
            self.max_batch, dtype=torch.float32, device=self.device
        )
        self._draft_temps_full = torch.ones(
            self.max_T * self.max_batch,
            dtype=torch.float32,
            device=self.device,
        )
        self._draft_seed = torch.zeros(
            (1,), dtype=torch.int32, device=self.device
        )
        self._sample_num_blocks = (self.draft_vocab_size + 4095) // 4096
        self._sample_block_n = triton.next_power_of_2(
            max(self._sample_num_blocks, 1)
        )
        self._sample_part_val = torch.empty(
            (self.max_batch, self._sample_num_blocks),
            dtype=torch.float32,
            device=self.device,
        )
        self._sample_part_idx = torch.empty(
            (self.max_batch, self._sample_num_blocks),
            dtype=torch.int64,
            device=self.device,
        )
        self._sample_out = torch.empty(
            self.max_batch, dtype=torch.int64, device=self.device
        )
        self._draft_id_map = None
        self._host_id_map = None
        self._host_dyn = None
        self._draft_inv_map = None
        self._draft_local_tokens_gpu = None
        self._sample_real = None
        self._draft_logits_step = None
        self._dyn_sig = None
        self._inv_dirty = True
        self._static_id_set: set[int] = set()
        self._dyn_window_cache: dict[int, dict] = {}
        if self.candidate_mode:
            static_ids = self._build_static_candidate_ids(
                self.base_prefix,
                int(getattr(target_config, "speculative_draft_cjk", 0) or 0),
            )
            self._static_id_set = set(static_ids)
            self._host_id_map = torch.arange(
                self.draft_vocab_size, dtype=torch.int64, device="cpu"
            ).pin_memory()
            self._host_id_map[: self.base_prefix] = torch.tensor(
                static_ids, dtype=torch.int64
            )
            self._draft_id_map = self._host_id_map.to(self.device)
            self._host_dyn = torch.zeros(
                self.dyn_capacity,
                dtype=torch.int64,
                device="cpu",
                pin_memory=True,
            )
            self._draft_inv_map = torch.full(
                (self.vocab_size,), -1, dtype=torch.int32, device=self.device
            )
            self._draft_local_tokens_gpu = torch.zeros(
                (self.max_batch, self.max_T),
                dtype=torch.int64,
                device=self.device,
            )
            self._sample_real = torch.empty(
                self.max_batch, dtype=torch.int64, device=self.device
            )
            self._draft_logits_step = torch.zeros(
                (self.max_batch, self.draft_vocab_size),
                dtype=self.dtype,
                device=self.device,
            )

        # Static buffers for the KV-refresh graph.  The graph only recomputes
        # K/V for accepted token positions (skipping MLP attention output), so
        # it is far cheaper than appending each entry separately.
        self._ref_rows = self.max_batch * self.max_T
        self._ref_token = torch.zeros(
            self._ref_rows, dtype=torch.int64, device=self.device
        )
        self._ref_hidden = torch.zeros(
            (self._ref_rows, h), dtype=self.dtype, device=self.device
        )
        self._ref_pos = torch.zeros(
            self._ref_rows, dtype=torch.int64, device=self.device
        )
        self._ref_slots = torch.full(
            (self._ref_rows,), -1, dtype=torch.int32, device=self.device
        )
        self._ref_host = dict(
            token=torch.zeros(
                self._ref_rows, dtype=torch.int64, device="cpu", pin_memory=True
            ),
            pos=torch.zeros(
                self._ref_rows, dtype=torch.int64, device="cpu", pin_memory=True
            ),
            slots=torch.full(
                (self._ref_rows,),
                -1,
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            ),
        )
        self._seed_counter = 12345
        self._host = dict(
            token=torch.zeros(
                self.max_batch, dtype=torch.int64, device="cpu", pin_memory=True
            ),
            slots=torch.zeros(
                self.max_T,
                self.max_batch,
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            ),
            positions=torch.zeros(
                self.max_T,
                self.max_batch,
                dtype=torch.int64,
                device="cpu",
                pin_memory=True,
            ),
            lens=torch.ones(
                self.max_T,
                self.max_batch,
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            ),
            block_tables=torch.full(
                (self.max_batch, self.max_pages_width),
                -1,
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            ),
            temps=torch.zeros(
                self.max_batch, dtype=torch.float32, device="cpu", pin_memory=True
            ),
            temps_full=torch.ones(
                self.max_T * self.max_batch,
                dtype=torch.float32,
                device="cpu",
                pin_memory=True,
            ),
            seed=torch.zeros(1, dtype=torch.int32, device="cpu", pin_memory=True),
        )

        # Batched single-entry append graph buffers (no lm_head).
        self._app_token = torch.zeros(
            self.max_batch, dtype=torch.int64, device=self.device
        )
        self._app_hidden = torch.zeros(
            self.max_batch, h, dtype=self.dtype, device=self.device
        )
        self._app_slot = torch.zeros(
            self.max_batch, dtype=torch.int32, device=self.device
        )
        self._app_pos = torch.zeros(
            self.max_batch, dtype=torch.int64, device=self.device
        )
        self._app_len = torch.ones(
            self.max_batch, dtype=torch.int32, device=self.device
        )
        self._app_bt = torch.full(
            (self.max_batch, self.max_pages_width),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self._app_host = dict(
            token=torch.zeros(
                self.max_batch, dtype=torch.int64, device="cpu", pin_memory=True
            ),
            slot=torch.zeros(
                self.max_batch, dtype=torch.int32, device="cpu", pin_memory=True
            ),
            pos=torch.zeros(
                self.max_batch, dtype=torch.int64, device="cpu", pin_memory=True
            ),
            length=torch.ones(
                self.max_batch, dtype=torch.int32, device="cpu", pin_memory=True
            ),
            block_tables=torch.full(
                (self.max_batch, self.max_pages_width),
                -1,
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            ),
        )
        with torch.no_grad():
            draft_layer_bytes = sum(
                p.numel() * p.element_size()
                for p in list(self.layer.parameters())
                + list(self.fc.parameters())
                + list(self.pre_emb.parameters())
                + list(self.pre_hid.parameters())
                + list(self.norm.parameters())
            )
            draft_head_bytes = (
                self.draft_vocab_size * self.hidden_size * self.dtype.itemsize
            )
            target_bytes = sum(
                p.numel() * p.element_size() for p in target_model.parameters()
            )
        self.draft_cost_ratio = (
            (draft_layer_bytes + draft_head_bytes) / max(target_bytes, 1)
        )
        self._graph_pool = None
        self._append_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        for bs in range(1, self.max_batch + 1):
            self._capture_append_graph(bs)
        self._refresh_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        for bs in range(1, self.max_batch + 1):
            self._capture_refresh_graph(bs)
        self._draft_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        for bs in range(1, self.max_batch + 1):
            for k in range(1, self.max_T + 1):
                self._capture_draft_graph(bs, k)
        print(
            f"[zipage] MTP head loaded in {time.perf_counter() - t0:.1f}s "
            f"(KV pages={self.num_pages}, {self.hidden_size}-dim)",
            flush=True,
        )

    def _build_static_candidate_ids(self, base: int, cjk_count: int) -> list[int]:
        """Build the static id_map for the candidate draft vocabulary.

        The default is the plain token-id prefix ``0..base-1``.  Optionally
        reserve ``cjk_count`` slots for the lowest-id CJK tokens, which in
        Qwen vocabularies live around ids 95k-147k and are otherwise never
        draftable in candidate mode.
        """
        vocab_limit = max(0, int(self.vocab_size))
        prefix_count = max(0, base - max(0, cjk_count))
        ids = list(range(min(prefix_count, vocab_limit)))
        seen = set(ids)
        if cjk_count > 0 and len(ids) < base:
            try:
                import re
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(
                    self.model_path, use_fast=True
                )
                tokenizer_len = min(len(tok), vocab_limit)
                decoded = tok.batch_decode(
                    [[i] for i in range(tokenizer_len)],
                    skip_special_tokens=False,
                )
                pat = re.compile("[\u3400-\u9fff]")
                need = base - len(ids)
                picked = 0
                for i, text in enumerate(decoded):
                    if i in seen:
                        continue
                    if pat.search(text):
                        ids.append(i)
                        seen.add(i)
                        picked += 1
                        if picked >= need:
                            break
            except Exception as exc:
                print(
                    f"[zipage] could not build CJK draft candidates: {exc}",
                    flush=True,
                )
        fill = 0
        while len(ids) < base and fill < vocab_limit:
            if fill not in seen:
                ids.append(fill)
                seen.add(fill)
            fill += 1
        ids = ids[:base]
        if len(ids) != base:
            raise ValueError(
                f"Could not build {base} static draft candidates from "
                f"vocab_size={self.vocab_size}"
            )
        if len(set(ids)) != base:
            raise ValueError("Static draft candidate ids contain duplicates")
        if any(i < 0 or i >= self.vocab_size for i in ids):
            raise ValueError("Static draft candidate id outside vocabulary")
        return ids

    def _load_weights(self):
        weights = {}
        files, weight_map = resolve_checkpoint_files(self.model_path)
        if weight_map is not None:
            files = sorted(
                {
                    os.path.join(self.model_path, name)
                    for key, name in weight_map.items()
                    if key.startswith("mtp.")
                }
            )
        if not files:
            raise RuntimeError("no mtp.* weights found in checkpoint")
        for path in files:
            with safe_open(path, "pt", "cpu") as sf:
                for key in sf.keys():
                    if key.startswith("mtp."):
                        if key in weights:
                            raise RuntimeError(
                                f"Duplicate MTP weight {key!r} in checkpoint"
                            )
                        weights[key] = sf.get_tensor(key)
        if not weights:
            raise RuntimeError("no mtp.* weights found in checkpoint")
        with torch.no_grad():
            want = {
                "mtp.fc.weight",
                "mtp.norm.weight",
                "mtp.pre_fc_norm_embedding.weight",
                "mtp.pre_fc_norm_hidden.weight",
            }
            for key in want:
                if key not in weights:
                    raise RuntimeError(f"missing MTP weight {key}")
            self.fc.weight.copy_(weights["mtp.fc.weight"].to(self.device))
            self.norm.weight.copy_(
                weights["mtp.norm.weight"].to(device=self.device, dtype=self.dtype)
            )
            self.pre_emb.weight.copy_(
                weights["mtp.pre_fc_norm_embedding.weight"].to(
                    device=self.device, dtype=self.dtype
                )
            )
            self.pre_hid.weight.copy_(
                weights["mtp.pre_fc_norm_hidden.weight"].to(
                    device=self.device, dtype=self.dtype
                )
            )
            prefix = "mtp.layers.0."
            lw = {
                k[len(prefix) :]: v
                for k, v in weights.items()
                if k.startswith(prefix)
            }
            attn = self.layer.self_attn
            mlp = self.layer.mlp
            self.layer.input_layernorm.weight.copy_(
                lw["input_layernorm.weight"].to(device=self.device, dtype=self.dtype)
            )
            self.layer.post_attention_layernorm.weight.copy_(
                lw["post_attention_layernorm.weight"].to(
                    device=self.device, dtype=self.dtype
                )
            )
            attn.q_norm.weight.copy_(
                lw["self_attn.q_norm.weight"].to(device=self.device, dtype=self.dtype)
            )
            attn.k_norm.weight.copy_(
                lw["self_attn.k_norm.weight"].to(device=self.device, dtype=self.dtype)
            )
            for shard, key in (
                ("q", "self_attn.q_proj.weight"),
                ("k", "self_attn.k_proj.weight"),
                ("v", "self_attn.v_proj.weight"),
            ):
                attn.qkv_proj.weight_loader(
                    attn.qkv_proj.weight, lw[key].to(self.device), shard
                )
            attn.o_proj.weight.copy_(lw["self_attn.o_proj.weight"].to(self.device))
            for shard, key in (
                ("gate", "mlp.gate_proj.weight"),
                ("up", "mlp.up_proj.weight"),
            ):
                mlp.gate_up_proj.weight_loader(
                    mlp.gate_up_proj.weight, lw[key].to(self.device), shard
                )
            mlp.down_proj.weight.copy_(lw["mlp.down_proj.weight"].to(self.device))

    # ------------------------------------------------------------------ pages
    def _get_state(self, request_id: int) -> _MtpState:
        state = self.states.get(request_id)
        if state is None:
            state = _MtpState(
                last_hidden=torch.zeros(
                    self.hidden_size, dtype=self.dtype, device=self.device
                )
            )
            self.states[request_id] = state
        return state

    def free_requests(self, request_ids):
        window_cache = getattr(self, "_dyn_window_cache", None)
        for rid in request_ids:
            if window_cache is not None:
                window_cache.pop(rid, None)
            state = self.states.pop(rid, None)
            if state is None:
                continue
            for page in state.block_table:
                if page in self.used_pages:
                    self.used_pages.remove(page)
                    self.free_pages.append(page)

    def _invalidate_state(self, state: _MtpState) -> None:
        """Mark an MTP state unusable and return all of its pages immediately."""
        for page in state.block_table:
            if page in self.used_pages:
                self.used_pages.remove(page)
                self.free_pages.append(page)
        state.block_table.clear()
        state.valid = False

    def reset(self):
        """Return all MTP state pages and candidate-map state to a clean slate."""
        for rid in list(self.states):
            self.free_requests([rid])
        self.states.clear()
        self.free_pages = deque(range(self.num_pages))
        self.used_pages.clear()
        self._state_tick = 0
        self._dyn_sig = None
        cache = getattr(self, "_dyn_window_cache", None)
        if cache is not None:
            cache.clear()
        self._inv_dirty = True

    def snapshot_prefix_state(self, request_id: int):
        """CPU snapshot of an MTP context at a shared-prefix boundary."""
        state = self.states.get(request_id)
        if state is None or not state.valid or state.last_hidden is None:
            return None
        n_pages = (
            state.ctx_len + self.block_size - 1
        ) // self.block_size
        pages = list(state.block_table[:n_pages])
        if pages:
            k = self.k_cache[pages].detach().to("cpu", copy=True)
            v = self.v_cache[pages].detach().to("cpu", copy=True)
        else:
            k = v = None
        return {
            "k": k,
            "v": v,
            "ctx_len": int(state.ctx_len),
            "pos_offset": int(state.pos_offset),
            "last_hidden": state.last_hidden.detach().to("cpu", copy=True),
        }

    def restore_prefix_state(self, request_id: int, snap) -> bool:
        self.free_requests([request_id])
        state = self._get_state(request_id)
        state.valid = True
        state.ctx_len = max(0, int(snap["ctx_len"]))
        state.pos_offset = int(snap["pos_offset"])
        if state.ctx_len > 0 and not self._ensure_pages(state, state.ctx_len):
            self._invalidate_state(state)
            return False
        k = snap.get("k")
        if k is not None:
            if len(state.block_table) != k.shape[0]:
                self._invalidate_state(state)
                return False
            for i, page in enumerate(state.block_table):
                self.k_cache[page].copy_(k[i])
                self.v_cache[page].copy_(snap["v"][i])
        state.last_hidden.copy_(snap["last_hidden"])
        self._touch_state(state)
        return True

    def _touch_state(self, state: _MtpState):
        self._state_tick += 1
        state.last_used = self._state_tick

    def _drop_state_oldest_page(self, state: _MtpState) -> int:
        """Drop one oldest page from ``state`` and update its sliding cursor."""
        page = state.block_table.pop(0)
        if state.ctx_len >= self.block_size:
            state.ctx_len -= self.block_size
            state.pos_offset += self.block_size
        else:
            state.pos_offset += state.ctx_len
            state.ctx_len = 0
        self.used_pages.discard(page)
        return page

    def _trim_state_for(self, state: _MtpState, incoming_slots: int):
        """Evict this state's own oldest pages until ``incoming_slots`` fit.

        Persistent sessions can grow their token history past ``max_model_len``
        (the target side compresses KV pages), so the MTP context must slide
        instead of permanently invalidating the state.
        """
        max_slots = self.max_pages_width * self.block_size
        target_ctx = max(0, max_slots - incoming_slots)
        while state.block_table and state.ctx_len > target_ctx:
            page = self._drop_state_oldest_page(state)
            self.free_pages.append(page)

    def _evict_oldest_page(
        self,
        exclude_state: _MtpState | None = None,
        protected_ids: set[int] | None = None,
    ):
        """Recycle the oldest page of the least-recently-used MTP state.

        Dropping the oldest page turns that state's MTP context into a sliding
        window; ``pos_offset`` preserves absolute RoPE positions of the
        remaining cached keys.
        """
        protected = set(protected_ids or ())
        if exclude_state is not None:
            protected.add(id(exclude_state))
        victim = None
        best_key = None
        for st in self.states.values():
            if (
                id(st) in protected
                or not st.valid
                or not st.block_table
            ):
                continue
            key = (st.last_used,)
            if best_key is None or key < best_key:
                best_key = key
                victim = st
        if victim is None:
            return None
        return self._drop_state_oldest_page(victim)

    def _ensure_pages(
        self,
        state: _MtpState,
        needed_slots: int,
        protected_ids: set[int] | None = None,
    ) -> bool:
        needed_pages = (needed_slots + self.block_size - 1) // self.block_size
        if needed_pages > self.max_pages_width:
            return False
        start_len = len(state.block_table)
        while len(state.block_table) < needed_pages:
            if self.free_pages:
                page = self.free_pages.popleft()
            else:
                page = self._evict_oldest_page(
                    exclude_state=state,
                    protected_ids=protected_ids,
                )
                if page is None:
                    while len(state.block_table) > start_len:
                        added = state.block_table.pop()
                        if added in self.used_pages:
                            self.used_pages.remove(added)
                        self.free_pages.append(added)
                    return False
            self.used_pages.add(page)
            state.block_table.append(page)
        return True

    def _fill_block_table(self, state: _MtpState, host_tensor):
        host_tensor.fill_(-1)
        for i, page in enumerate(state.block_table):
            host_tensor[0, i] = page

    def _physical_slot(self, state: _MtpState, logical: int) -> tuple[int, int]:
        page_idx = logical // self.block_size
        off = logical % self.block_size
        return state.block_table[page_idx] * self.block_size + off, page_idx

    # ----------------------------------------------------------------- graphs
    def _write_kv_from_mtp_input(self, x, positions, slots):
        """Write only the MTP layer's K/V; skip Q, attention, and MLP."""
        attn = self.layer.self_attn
        n = x.shape[0]
        h = self.layer.input_layernorm(x)
        q_size = attn.num_heads * attn.head_dim * 2
        kv_size = attn.num_kv_heads * attn.head_dim
        proj = attn.qkv_proj
        if hasattr(proj, "weight") and not getattr(proj, "fp8", False):
            # The fused checkpoint layout is Q(+gate), K, V.  Only the K/V
            # rows are needed when the caller discards the attention output.
            kv = torch.nn.functional.linear(
                h, proj.weight[q_size:]
            )
            k, v = torch.split(kv, [kv_size, kv_size], dim=-1)
        else:
            qkv = proj(h)
            _, k, v = torch.split(
                qkv, [q_size, kv_size, kv_size], dim=-1
            )
        k = attn.k_norm(k.reshape(n, attn.num_kv_heads, attn.head_dim))
        v = v.reshape(n, attn.num_kv_heads, attn.head_dim)
        cos, sin = self.rotary(positions, x.dtype)
        k = partial_rotary(k, cos, sin)
        store_kvcache(k, v, self.k_cache, self.v_cache, slots)

    @torch.inference_mode()
    def _capture_append_graph(self, bs: int):
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        self._app_host["block_tables"].fill_(-1)
        for i in range(bs):
            self._app_host["block_tables"][i, 0] = 0
        self._app_bt[:bs].copy_(self._app_host["block_tables"][:bs], non_blocking=True)
        self._app_token[:bs].zero_()
        self._app_slot[:bs].zero_()
        self._app_pos[:bs].zero_()
        self._app_len[:bs].fill_(1)

        def ops():
            set_context(
                False,
                slot_mapping=self._app_slot[:bs],
                context_lens=self._app_len[:bs],
                block_tables=self._app_bt[:bs],
                seq_ids=list(range(bs)),
            )
            emb = self.embed(self._app_token[:bs])
            x = self.fc(
                torch.cat(
                    [self.pre_emb(emb), self.pre_hid(self._app_hidden[:bs])], dim=-1
                )
            )
            self._write_kv_from_mtp_input(
                x, self._app_pos[:bs], self._app_slot[:bs]
            )

        torch.cuda.synchronize()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            ops()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, self._graph_pool, stream=stream):
            ops()
        torch.cuda.synchronize()
        reset_context()
        self._append_graphs[bs] = graph
        if self._graph_pool is None:
            self._graph_pool = graph.pool()

    @torch.inference_mode()
    def _capture_refresh_graph(self, bs: int):
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        rows = bs * self.max_T
        self._ref_token[:rows].zero_()
        self._ref_hidden[:rows].zero_()
        self._ref_pos[:rows].zero_()
        self._ref_slots[:rows].fill_(-1)

        def ops():
            token = self._ref_token[:rows]
            hidden = self._ref_hidden[:rows]
            pos = self._ref_pos[:rows]
            slots = self._ref_slots[:rows]
            emb = self.embed(token)
            x = self.fc(
                torch.cat(
                    [self.pre_emb(emb), self.pre_hid(hidden)], dim=-1
                )
            )
            self._write_kv_from_mtp_input(x, pos, slots)

        torch.cuda.synchronize()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            ops()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, self._graph_pool, stream=stream):
            ops()
        torch.cuda.synchronize()
        self._refresh_graphs[bs] = graph
        if self._graph_pool is None:
            self._graph_pool = graph.pool()

    @torch.inference_mode()
    def _capture_draft_graph(self, bs: int, k: int):
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        # Initialize capture-safe buffers.
        self._host["block_tables"].fill_(-1)
        for i in range(bs):
            self._host["block_tables"][i, 0] = 0
        self._block_tables[:bs].copy_(self._host["block_tables"][:bs], non_blocking=True)
        self._host["slots"].zero_()
        self._positions.zero_()
        self._lens.fill_(1)
        for j in range(k):
            self._positions[j, :bs] = j
            self._lens[j, :bs] = j + 1
        self._host["positions"].copy_(self._positions.cpu())
        self._host["lens"].copy_(self._lens.cpu())
        self._slots.zero_()

        def ops():
            for j in range(k):
                slots_j = self._slots[j, :bs]
                lens_j = self._lens[j, :bs]
                pos_j = self._positions[j, :bs]
                set_context(
                    False,
                    slot_mapping=slots_j,
                    context_lens=lens_j,
                    block_tables=self._block_tables[:bs],
                    seq_ids=list(range(bs)),
                )
                emb = self.embed(self._token_buf[:bs])
                x = self.fc(
                    torch.cat(
                        [self.pre_emb(emb), self.pre_hid(self._hidden_buf[:bs])],
                        dim=-1,
                    )
                )
                rotary = self.rotary(pos_j, x.dtype)
                hid, res = self.layer(pos_j, x, None, rotary)
                final, _ = self.norm(hid, res)
                self._hidden_buf[:bs].copy_(final)
                if self.candidate_mode:
                    final = final.contiguous()
                    logits = self._draft_logits_step[:bs]
                    indexed_lmhead(
                        final,
                        self.lm_head.weight,
                        self._draft_id_map,
                        logits,
                    )
                else:
                    logits = self.target_model.compute_logits(final)
                self._draft_logits[j, :bs].copy_(logits)
                _sample_partial_kernel_seedptr[
                    (bs, self._sample_num_blocks)
                ](
                    logits,
                    self._draft_temps[:bs],
                    self._draft_seed,
                    self._sample_part_val[:bs],
                    self._sample_part_idx[:bs],
                    self.draft_vocab_size,
                    STEP=j,
                    MAX_BATCH=self.max_batch,
                    BLOCK=4096,
                    num_warps=8,
                )
                _sample_reduce_kernel[(bs,)](
                    self._sample_part_val[:bs],
                    self._sample_part_idx[:bs],
                    self._sample_out[:bs],
                    NUM_BLOCKS=self._sample_num_blocks,
                    BLOCK_N=self._sample_block_n,
                    num_warps=4,
                )
                if self.candidate_mode:
                    map_draft_tokens(
                        self._sample_out[:bs],
                        self._draft_id_map,
                        self._sample_real[:bs],
                    )
                    self._draft_local_tokens_gpu[:bs, j].copy_(
                        self._sample_out[:bs]
                    )
                    self._draft_tokens_gpu[:bs, j].copy_(
                        self._sample_real[:bs]
                    )
                    self._token_buf[:bs].copy_(self._sample_real[:bs])
                else:
                    self._draft_tokens_gpu[:bs, j].copy_(self._sample_out[:bs])
                    self._token_buf[:bs].copy_(self._sample_out[:bs])

        torch.cuda.synchronize()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            ops()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, self._graph_pool, stream=stream):
            ops()
        torch.cuda.synchronize()
        reset_context()
        self._draft_graphs[(bs, k)] = graph
        if self._graph_pool is None:
            self._graph_pool = graph.pool()

    # -------------------------------------------------------------- MTP update
    def _run_append_entries(self, entries) -> bool:
        """Append MTP KV entries for a batch of (state, hidden, token, logical,
        context_len_after) tuples using one captured graph replay."""
        if not entries:
            return True
        if len(entries) <= self.max_batch:
            return self._run_append_chunk(entries)
        for start in range(0, len(entries), self.max_batch):
            chunk = entries[start : start + self.max_batch]
            if not self._run_append_chunk(chunk):
                return False
            if start + self.max_batch < len(entries):
                # The next chunk reuses the pinned host staging buffers; wait
                # until the previous non-blocking H2D copies consumed them.
                torch.cuda.current_stream().synchronize()
        return True

    def _run_append_chunk(self, entries) -> bool:
        B = len(entries)
        if B > self.max_batch:
            raise ValueError("append chunk exceeds MTP max batch")
        host = self._app_host
        for i, (state, hidden_prev, token_id, logical_slot, ctx_after) in enumerate(
            entries
        ):
            slot, _ = self._physical_slot(state, logical_slot)
            host["token"][i] = int(token_id)
            host["slot"][i] = slot
            host["pos"][i] = state.pos_offset + logical_slot
            host["length"][i] = ctx_after
            row = host["block_tables"][i]
            row.fill_(-1)
            for p, page in enumerate(state.block_table):
                row[p] = page
            self._app_hidden[i].copy_(hidden_prev.to(self._app_hidden.dtype))
        self._app_token[:B].copy_(host["token"][:B], non_blocking=True)
        self._app_slot[:B].copy_(host["slot"][:B], non_blocking=True)
        self._app_pos[:B].copy_(host["pos"][:B], non_blocking=True)
        self._app_len[:B].copy_(host["length"][:B], non_blocking=True)
        self._app_bt[:B].copy_(
            host["block_tables"][:B], non_blocking=True
        )
        self._append_graphs[B].replay()
        return True

    def _run_append(
        self,
        state: _MtpState,
        hidden_prev: torch.Tensor,
        token_id: int,
        logical_slot: int,
        context_len_after: int,
        non_blocking: bool = False,
    ) -> bool:
        return self._run_append_entries(
            [
                (
                    state,
                    hidden_prev,
                    token_id,
                    logical_slot,
                    context_len_after,
                )
            ]
        )

    def _append_entry(
        self,
        state: _MtpState,
        hidden_prev: torch.Tensor,
        token_id: int,
        logical_slot: int,
        non_blocking: bool = False,
    ) -> bool:
        if not state.valid:
            return False
        if not self._ensure_pages(state, logical_slot + 1):
            self._invalidate_state(state)
            return False
        return self._run_append(
            state,
            hidden_prev,
            token_id,
            logical_slot,
            logical_slot + 1,
            non_blocking=non_blocking,
        )

    def _fit_prefill_pairs(self, state, pair_tokens, pair_hidden):
        capacity = self.max_pages_width * self.block_size
        count = len(pair_tokens)
        if count > capacity:
            skipped = count - capacity
            self._trim_state_for(state, capacity)
            pair_tokens = pair_tokens[-capacity:]
            pair_hidden = pair_hidden[-capacity:]
            state.pos_offset += skipped
            count = capacity
        return pair_tokens, pair_hidden, count

    @torch.inference_mode()
    def on_prefill_hidden(
        self,
        meta: list[dict] | None,
        hidden: torch.Tensor,
    ):
        """Populate/advance MTP KV context from target prefill hidden states."""
        if not meta:
            return
        protected_ids = set()
        for item in meta:
            seq = item["seq"]
            if int(item["row_len"]) <= 0 or int(item["start_pos"]) == 0:
                continue
            st = self.states.get(seq.request_id)
            if st is not None and st.valid:
                protected_ids.add(id(st))
        for item in meta:
            seq = item["seq"]
            rid = seq.request_id
            start_pos = int(item["start_pos"])
            row_start = int(item["row_start"])
            row_len = int(item["row_len"])
            tokens = item["tokens"]
            if row_len <= 0:
                continue
            h_new = hidden[row_start : row_start + row_len]
            last_hidden_new = h_new[-1]
            if start_pos == 0:
                # Fresh prefill: drop any stale MTP state for this request.
                self.free_requests([rid])
                state = self._get_state(rid)
                if row_len <= 1:
                    state.last_hidden.copy_(last_hidden_new.to(self.dtype))
                    continue
                pair_tokens = tokens[1:]
                pair_hidden = h_new[:-1]
            else:
                state = self.states.get(rid)
                if state is None or not state.valid or state.last_hidden is None:
                    continue
                pair_tokens = tokens
                pair_hidden = torch.cat(
                    [state.last_hidden.unsqueeze(0).to(self.dtype), h_new[:-1]],
                    dim=0,
                )
            protected_ids.add(id(state))
            self._touch_state(state)
            pair_tokens, pair_hidden, count = self._fit_prefill_pairs(
                state, pair_tokens, pair_hidden
            )
            if count > 0:
                self._trim_state_for(state, count)
                if not self._ensure_pages(
                    state,
                    state.ctx_len + count,
                    protected_ids=protected_ids,
                ):
                    self._invalidate_state(state)
                    protected_ids.discard(id(state))
                    continue
                ids = torch.tensor(
                    pair_tokens, dtype=torch.int64, device=self.device
                )
                emb = self.embed(ids)
                x = self.fc(
                    torch.cat(
                        [
                            self.pre_emb(emb),
                            self.pre_hid(pair_hidden.to(self.dtype)),
                        ],
                        dim=-1,
                    )
                )
                logical = torch.arange(
                    state.ctx_len,
                    state.ctx_len + count,
                    dtype=torch.int64,
                    device=self.device,
                )
                positions = logical + state.pos_offset
                page_idx = torch.div(
                    logical, self.block_size, rounding_mode="floor"
                )
                off = logical % self.block_size
                bt_pages = torch.tensor(
                    state.block_table, dtype=torch.int32, device=self.device
                )
                slots = (bt_pages[page_idx] * self.block_size + off).to(
                    torch.int32
                )
                bt = (
                    torch.tensor(
                        [state.block_table],
                        dtype=torch.int32,
                        device=self.device,
                    )
                    if state.ctx_len > 0
                    else None
                )
                cu_q = torch.tensor(
                    [0, count], dtype=torch.int32, device=self.device
                )
                cu_k = torch.tensor(
                    [0, state.ctx_len + count],
                    dtype=torch.int32,
                    device=self.device,
                )
                set_context(
                    True,
                    cu_seqlens_q=cu_q,
                    cu_seqlens_k=cu_k,
                    max_seqlen_q=count,
                    max_seqlen_k=state.ctx_len + count,
                    slot_mapping=slots,
                    context_lens=None,
                    block_tables=bt,
                    seq_ids=[0],
                )
                try:
                    self._write_kv_from_mtp_input(x, positions, slots)
                finally:
                    reset_context()
                state.ctx_len += count
            state.last_hidden.copy_(last_hidden_new.to(self.dtype))

    @torch.inference_mode()
    def on_normal_decode(
        self,
        request_ids: list[int],
        consumed_tokens: list[int],
        hidden_rows: torch.Tensor,
    ):
        """Advance MTP context for tokens consumed by normal decode steps."""
        entries = []
        updates = []
        candidates = []
        protected_ids = set()
        for i, (rid, token) in enumerate(zip(request_ids, consumed_tokens)):
            state = self.states.get(rid)
            if state is None or not state.valid or state.last_hidden is None:
                continue
            self._touch_state(state)
            self._trim_state_for(state, 1)
            candidates.append((i, state, token))
            protected_ids.add(id(state))
        for i, state, token in candidates:
            logical_slot = state.ctx_len
            if not self._ensure_pages(
                state,
                logical_slot + 1,
                protected_ids=protected_ids,
            ):
                self._invalidate_state(state)
                protected_ids.discard(id(state))
                continue
            entries.append(
                (
                    state,
                    state.last_hidden,
                    int(token),
                    logical_slot,
                    logical_slot + 1,
                )
            )
            updates.append((state, logical_slot + 1, hidden_rows[i]))
        if entries:
            self._run_append_entries(entries)
            for state, new_ctx, hidden_row in updates:
                state.ctx_len = new_ctx
                state.last_hidden.copy_(hidden_row.to(self.dtype))

    def _get_request_dynamic_window(self, seq, window: int):
        cache = getattr(self, "_dyn_window_cache", None)
        if cache is None:
            cache = {}
            self._dyn_window_cache = cache
        rid = getattr(seq, "request_id", id(seq))
        tokens = seq.token_ids
        entry = cache.get(rid)
        if (
            entry is None
            or entry["last_len"] > len(tokens)
            or entry["limit"] != window
        ):
            entry = {
                "last_len": 0,
                "limit": window,
                "window": deque(),
                "counts": Counter(),
                "recent": OrderedDict(),
            }
            cache[rid] = entry
            start = max(0, len(tokens) - window)
        else:
            start = entry["last_len"]
        new_tokens = tokens[start:]
        entry["last_len"] = len(tokens)
        if not new_tokens:
            return entry["recent"]
        window_tokens = entry["window"]
        counts = entry["counts"]
        recent = entry["recent"]
        static_ids = self._static_id_set
        for raw in new_tokens:
            token = int(raw)
            if len(window_tokens) >= window:
                old = window_tokens.popleft()
                if old not in static_ids:
                    remaining = counts.get(old, 0) - 1
                    if remaining > 0:
                        counts[old] = remaining
                    else:
                        counts.pop(old, None)
                        recent.pop(old, None)
            window_tokens.append(token)
            if token not in static_ids:
                counts[token] = counts.get(token, 0) + 1
                if token in recent:
                    recent.move_to_end(token)
                else:
                    recent[token] = None
        return recent

    def _update_draft_candidates(self, seqs, need_inverse: bool):
        if not self.candidate_mode:
            return
        W = self.draft_vocab_size
        base = self.base_prefix
        D = self.dyn_capacity
        window = max(
            1, int(getattr(self.target_config, "speculative_draft_window", 4096) or 4096)
        )
        seen = set()
        dyn = []
        streams = []
        for seq in seqs:
            recent = self._get_request_dynamic_window(seq, window)
            streams.append(reversed(recent))
        for group in zip_longest(*streams, fillvalue=None):
            for raw_token in group:
                if raw_token is None:
                    continue
                t = int(raw_token)
                if t in self._static_id_set or t in seen:
                    continue
                seen.add(t)
                dyn.append(t)
                if len(dyn) >= D:
                    break
            if len(dyn) >= D:
                break
        fill = 0
        limit = self.vocab_size
        while len(dyn) < D:
            while (
                fill in seen
                or fill in self._static_id_set
            ) and fill < limit:
                fill += 1
            if fill >= limit:
                break
            dyn.append(fill)
            seen.add(fill)
            fill += 1
        sig = tuple(dyn)
        if sig != self._dyn_sig:
            self._dyn_sig = sig
            self._host_dyn.numpy()[:] = dyn
            self._draft_id_map[base:].copy_(
                self._host_dyn, non_blocking=True
            )
            self._inv_dirty = True
        if need_inverse and self._inv_dirty:
            build_inverse_map(self._draft_id_map, self._draft_inv_map)
            self._inv_dirty = False

    @torch.inference_mode()
    def draft_async_batch(self, seqs, k: int, greedy_draft: bool = True):
        """Launch the batched draft graph without synchronizing.

        Returns ``(gpu_tokens, host_tokens)`` with shape [B, max_T]; the first
        ``k`` columns hold the draft tokens.  The caller must synchronize the
        stream before reading ``host_tokens``.
        """
        B = len(seqs)
        if B < 1 or B > self.max_batch:
            return None
        k = min(int(k), self.max_T)
        if k < 1 or (B, k) not in self._draft_graphs:
            return None
        batch_states = []
        protected_ids = set()
        for seq in seqs:
            state = self.states.get(seq.request_id)
            if state is None or not state.valid:
                return None
            self._touch_state(state)
            self._trim_state_for(state, k + 1)
            batch_states.append(state)
            protected_ids.add(id(state))
        states = []
        for state in batch_states:
            base = state.ctx_len
            if not self._ensure_pages(
                state,
                base + k + 1,
                protected_ids=protected_ids,
            ):
                self._invalidate_state(state)
                protected_ids.discard(id(state))
                return None
            states.append((state, base))
        host = self._host
        for i, seq in enumerate(seqs):
            host["token"][i] = int(seq.last_token)
            host["temps"][i] = (
                0.0 if greedy_draft else float(seq.temperature)
            )
        for i in range(self.max_batch):
            t = float(host["temps"][i]) if i < B else 1.0
            for j in range(self.max_T):
                host["temps_full"][j * self.max_batch + i] = t
        for i, (state, base) in enumerate(states):
            row = host["block_tables"][i]
            row.fill_(-1)
            for p, page in enumerate(state.block_table):
                row[p] = page
            for j in range(k):
                logical = base + j
                slot, _ = self._physical_slot(state, logical)
                host["slots"][j, i] = slot
                host["positions"][j, i] = state.pos_offset + logical
                host["lens"][j, i] = logical + 1
            self._hidden_buf[i].copy_(state.last_hidden.to(self._hidden_buf.dtype))
        self._seed_counter = (
            self._seed_counter * 1103515245 + 12345
        ) & 0x7FFFFFFF
        host["seed"][0] = self._seed_counter
        self._token_buf[:B].copy_(host["token"][:B], non_blocking=True)
        self._draft_temps[:B].copy_(host["temps"][:B], non_blocking=True)
        self._draft_temps_full.copy_(
            host["temps_full"], non_blocking=True
        )
        self._draft_seed.copy_(host["seed"], non_blocking=True)
        self._slots.copy_(host["slots"], non_blocking=True)
        self._positions.copy_(host["positions"], non_blocking=True)
        self._lens.copy_(host["lens"], non_blocking=True)
        self._block_tables[:B].copy_(
            host["block_tables"][:B], non_blocking=True
        )
        self._update_draft_candidates(seqs, need_inverse=not greedy_draft)
        self._draft_graphs[(B, k)].replay()
        gpu_tokens = self._draft_tokens_gpu[:B]
        host_tokens = self._draft_host[:B]
        host_tokens.copy_(gpu_tokens, non_blocking=True)
        return gpu_tokens, host_tokens

    @torch.inference_mode()
    def draft_async(self, seq, k: int):
        res = self.draft_async_batch([seq], k)
        if res is None:
            return None
        gpu_tokens, host_tokens = res
        return gpu_tokens[0, :k], host_tokens[0, :k]

    @torch.inference_mode()
    def draft(self, seq, k: int):
        res = self.draft_async(seq, k)
        if res is None:
            return None
        _, draft_host = res
        torch.cuda.current_stream().synchronize()
        return draft_host.tolist()

    @torch.inference_mode()
    def commit_batch(self, seqs, ps, draft_tokens_batch, hidden_slices):
        """Advance MTP context after target verification.

        Draft steps j >= 1 stored their KV entries using the MTP head's own
        recursive hidden state.  Target verification yields the true target
        hidden for every accepted token, so refresh those entries (and the
        bonus entry, when present) in one captured KV-only graph.
        """
        host = self._ref_host
        host["token"].zero_()
        host["pos"].zero_()
        host["slots"].fill_(-1)
        updates = []
        any_entries = False
        protected_ids = set()
        for seq in seqs:
            st = self.states.get(seq.request_id)
            if st is not None and st.valid:
                protected_ids.add(id(st))
        for i, (seq, p, draft_tokens, hidden_rows) in enumerate(
            zip(seqs, ps, draft_tokens_batch, hidden_slices)
        ):
            state = self.states.get(seq.request_id)
            if state is None or not state.valid:
                continue
            k = len(draft_tokens)
            base = state.ctx_len
            if p <= k:
                n_ref = p - 1
                new_ctx = base + p
                new_hidden = hidden_rows[p - 1]
            elif p == k + 1:
                if not self._ensure_pages(
                    state,
                    base + k + 1,
                    protected_ids=protected_ids,
                ):
                    self._invalidate_state(state)
                    protected_ids.discard(id(state))
                    continue
                n_ref = k
                new_ctx = base + k + 1
                new_hidden = hidden_rows[k]
            else:
                continue
            row0 = i * self.max_T
            for r in range(min(n_ref, self.max_T)):
                logical = base + 1 + r
                slot, _ = self._physical_slot(state, logical)
                idx = row0 + r
                host["token"][idx] = int(draft_tokens[r])
                host["pos"][idx] = state.pos_offset + logical
                host["slots"][idx] = slot
                self._ref_hidden[idx].copy_(hidden_rows[r].to(self.dtype))
                any_entries = True
            updates.append((state, new_ctx, new_hidden))
        if any_entries:
            rows = min(len(seqs), self.max_batch) * self.max_T
            self._ref_token[:rows].copy_(
                host["token"][:rows], non_blocking=True
            )
            self._ref_pos[:rows].copy_(host["pos"][:rows], non_blocking=True)
            self._ref_slots[:rows].copy_(
                host["slots"][:rows], non_blocking=True
            )
            self._refresh_graphs[min(len(seqs), self.max_batch)].replay()
        for state, new_ctx, hidden_row in updates:
            state.ctx_len = new_ctx
            state.last_hidden.copy_(hidden_row.to(self.dtype))

    @torch.inference_mode()
    def commit(
        self,
        seq,
        p: int,
        draft_tokens: list[int],
        target_hidden_rows: torch.Tensor,
    ):
        self.commit_batch(
            [seq], [p], [draft_tokens], [target_hidden_rows]
        )


def _copy_config(hf_config):
    class _Cfg:
        pass

    cfg = _Cfg()
    for attr in dir(hf_config):
        if attr.startswith("_"):
            continue
        try:
            setattr(cfg, attr, getattr(hf_config, attr))
        except Exception:
            pass
    return cfg
