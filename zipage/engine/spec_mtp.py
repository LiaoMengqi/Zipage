"""Built-in MTP (multi-token prediction) draft runner for Qwen3.5 models.

Qwen3.5 checkpoints ship a single-layer MTP head (``mtp.fc``, two pre-FC
RMSNorms, one full-attention decoder layer, final RMSNorm) that shares the
target model's token embeddings and ``lm_head``.  Given the target trunk's
hidden state for token t and the embedding of token t+1, the head predicts
token t+2.  Recursively reusing the head with its own KV cache yields fast
draft tokens for speculative decoding without loading a separate draft model.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import glob
import time

import torch
from safetensors import safe_open

from zipage.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm
from zipage.utils.context import reset_context, set_context


@dataclass
class _MtpState:
    block_table: list[int] = field(default_factory=list)
    ctx_len: int = 0
    last_hidden: torch.Tensor | None = None
    valid: bool = True


class MtpRunner:
    def __init__(self, model_path: str, target_config, target_model):
        self.model_path = model_path
        self.target_config = target_config
        self.hf_config = target_config.hf_config
        self.target_model = target_model
        self.block_size = target_config.kvcache_block_size
        self.max_T = max(int(target_config.speculative_tokens), 1)
        self.dtype = self.hf_config.dtype
        self.device = torch.device("cuda")
        self.embed = target_model.model.embed_tokens
        self.lm_head = target_model.lm_head
        self.rotary = target_model.model.rotary_emb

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

        # Static graph buffers.
        self._token_buf = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._hidden_buf = torch.zeros(
            1, h, dtype=self.dtype, device=self.device
        )
        self._slots = torch.zeros(self.max_T, dtype=torch.int32, device=self.device)
        self._positions = torch.zeros(
            self.max_T, dtype=torch.int64, device=self.device
        )
        self._lens = torch.ones(self.max_T, dtype=torch.int32, device=self.device)
        self._block_tables = torch.full(
            (1, self.max_pages_width), -1, dtype=torch.int32, device=self.device
        )
        self._draft_tokens_gpu = torch.zeros(
            self.max_T, dtype=torch.int64, device=self.device
        )
        self._draft_host = torch.zeros(
            self.max_T, dtype=torch.int64, device="cpu", pin_memory=True
        )
        self._host = dict(
            token=torch.zeros(1, dtype=torch.int64, device="cpu", pin_memory=True),
            slots=torch.zeros(self.max_T, dtype=torch.int32, device="cpu", pin_memory=True),
            positions=torch.zeros(self.max_T, dtype=torch.int64, device="cpu", pin_memory=True),
            lens=torch.ones(self.max_T, dtype=torch.int32, device="cpu", pin_memory=True),
            block_tables=torch.full(
                (1, self.max_pages_width), -1, dtype=torch.int32, device="cpu", pin_memory=True
            ),
        )

        # Dedicated single-entry append graph buffers (no lm_head).
        self._app_token = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._app_hidden = torch.zeros(1, h, dtype=self.dtype, device=self.device)
        self._app_slot = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._app_pos = torch.zeros(1, dtype=torch.int64, device=self.device)
        self._app_len = torch.ones(1, dtype=torch.int32, device=self.device)
        self._app_bt = torch.full(
            (1, self.max_pages_width), -1, dtype=torch.int32, device=self.device
        )
        self._app_host = dict(
            token=torch.zeros(1, dtype=torch.int64, device="cpu", pin_memory=True),
            slot=torch.zeros(1, dtype=torch.int32, device="cpu", pin_memory=True),
            pos=torch.zeros(1, dtype=torch.int64, device="cpu", pin_memory=True),
            length=torch.ones(1, dtype=torch.int32, device="cpu", pin_memory=True),
            block_tables=torch.full(
                (1, self.max_pages_width), -1, dtype=torch.int32, device="cpu", pin_memory=True
            ),
        )
        self._app_host_async = dict(
            token=torch.zeros(1, dtype=torch.int64, device="cpu", pin_memory=True),
            slot=torch.zeros(1, dtype=torch.int32, device="cpu", pin_memory=True),
            pos=torch.zeros(1, dtype=torch.int64, device="cpu", pin_memory=True),
            length=torch.ones(1, dtype=torch.int32, device="cpu", pin_memory=True),
            block_tables=torch.full(
                (1, self.max_pages_width), -1, dtype=torch.int32, device="cpu", pin_memory=True
            ),
        )
        self._graph_pool = None
        self._capture_append_graph()
        self._draft_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        for k in range(1, self.max_T + 1):
            self._capture_draft_graph(k)
        print(
            f"[zipage] MTP head loaded in {time.perf_counter() - t0:.1f}s "
            f"(KV pages={self.num_pages}, {self.hidden_size}-dim)",
            flush=True,
        )

    def _load_weights(self):
        weights = {}
        for path in sorted(glob.glob(self.model_path + "/*.safetensors")):
            with safe_open(path, "pt", "cpu") as sf:
                for key in sf.keys():
                    if key.startswith("mtp."):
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
        for rid in request_ids:
            state = self.states.pop(rid, None)
            if state is None:
                continue
            for page in state.block_table:
                if page in self.used_pages:
                    self.used_pages.remove(page)
                    self.free_pages.append(page)

    def _ensure_pages(self, state: _MtpState, needed_slots: int) -> bool:
        needed_pages = (needed_slots + self.block_size - 1) // self.block_size
        if needed_pages > self.max_pages_width:
            return False
        while len(state.block_table) < needed_pages:
            if not self.free_pages:
                return False
            page = self.free_pages.popleft()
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
    @torch.inference_mode()
    def _capture_append_graph(self):
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()

        def ops():
            set_context(
                False,
                slot_mapping=self._app_slot,
                context_lens=self._app_len,
                block_tables=self._app_bt,
                query_slot_mapping=None,
                seq_ids=[0],
            )
            emb = self.embed(self._app_token)
            x = self.fc(
                torch.cat(
                    [self.pre_emb(emb), self.pre_hid(self._app_hidden)], dim=-1
                )
            )
            rotary = self.rotary(self._app_pos, x.dtype)
            h = self.layer.input_layernorm(x)
            self.layer.self_attn.forward_attention(self._app_pos, h, rotary)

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
        self._append_graph = graph
        if self._graph_pool is None:
            self._graph_pool = graph.pool()

    @torch.inference_mode()
    def _capture_draft_graph(self, k: int):
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        # Initialize capture-safe buffers.
        self._host["block_tables"].fill_(-1)
        self._host["block_tables"][0, 0] = 0
        self._block_tables.copy_(self._host["block_tables"], non_blocking=True)
        for j in range(k):
            self._slots[j] = 0
            self._positions[j] = j
            self._lens[j] = j + 1
        self._host["slots"].zero_()
        self._host["positions"].copy_(self._positions.cpu())
        self._host["lens"].copy_(self._lens.cpu())

        def ops():
            for j in range(k):
                set_context(
                    False,
                    slot_mapping=self._slots[j : j + 1],
                    context_lens=self._lens[j : j + 1],
                    block_tables=self._block_tables,
                    query_slot_mapping=None,
                    seq_ids=[0],
                )
                emb = self.embed(self._token_buf)
                x = self.fc(
                    torch.cat(
                        [self.pre_emb(emb), self.pre_hid(self._hidden_buf)],
                        dim=-1,
                    )
                )
                pos = self._positions[j : j + 1]
                rotary = self.rotary(pos, x.dtype)
                hid, res = self.layer(pos, x, None, rotary)
                final, _ = self.norm(hid, res)
                self._hidden_buf.copy_(final)
                logits = self.target_model.compute_logits(final)
                tok = torch.argmax(logits[0]).to(torch.int64).view(1)
                self._draft_tokens_gpu[j : j + 1].copy_(tok)
                self._token_buf.copy_(tok)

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
        self._draft_graphs[k] = graph
        if self._graph_pool is None:
            self._graph_pool = graph.pool()

    # -------------------------------------------------------------- MTP update
    def _run_append(
        self,
        state: _MtpState,
        hidden_prev: torch.Tensor,
        token_id: int,
        logical_slot: int,
        context_len_after: int,
        non_blocking: bool = False,
    ) -> bool:
        slot, _ = self._physical_slot(state, logical_slot)
        host = self._app_host_async if non_blocking else self._app_host
        host["token"][0] = int(token_id)
        host["slot"][0] = slot
        host["pos"][0] = logical_slot
        host["length"][0] = context_len_after
        self._fill_block_table(state, host["block_tables"])
        self._app_token.copy_(host["token"], non_blocking=non_blocking)
        self._app_slot.copy_(host["slot"], non_blocking=non_blocking)
        self._app_pos.copy_(host["pos"], non_blocking=non_blocking)
        self._app_len.copy_(host["length"], non_blocking=non_blocking)
        self._app_bt.copy_(host["block_tables"], non_blocking=non_blocking)
        self._app_hidden[0].copy_(hidden_prev.to(self._app_hidden.dtype))
        self._append_graph.replay()
        return True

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
            state.valid = False
            return False
        return self._run_append(
            state,
            hidden_prev,
            token_id,
            logical_slot,
            logical_slot + 1,
            non_blocking=non_blocking,
        )

    @torch.inference_mode()
    def on_prefill_hidden(
        self,
        meta: list[dict] | None,
        hidden: torch.Tensor,
    ):
        """Populate/advance MTP KV context from target prefill hidden states."""
        if not meta:
            return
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
            count = len(pair_tokens)
            if count > 0:
                if not self._ensure_pages(state, state.ctx_len + count):
                    state.valid = False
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
                positions = logical
                rotary = self.rotary(positions, x.dtype)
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
                    query_slot_mapping=None,
                    context_lens=None,
                    block_tables=bt,
                    seq_ids=[0],
                )
                try:
                    self.layer(positions, x, None, rotary)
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
        for i, (rid, token) in enumerate(zip(request_ids, consumed_tokens)):
            state = self.states.get(rid)
            if state is None or not state.valid or state.last_hidden is None:
                continue
            logical_slot = state.ctx_len
            if not self._append_entry(
                state, state.last_hidden, int(token), logical_slot
            ):
                continue
            state.ctx_len += 1
            state.last_hidden.copy_(hidden_rows[i].to(self.dtype))

    @torch.inference_mode()
    def draft_async(self, seq, k: int):
        """Launch the draft graph without synchronizing.

        Returns ``(gpu_tokens, host_tokens)``: the first ``k`` draft tokens on
        GPU (ready to feed the verify graph directly) and a pinned host copy
        filled asynchronously on the same stream.  The caller must synchronize
        the stream (e.g. via the verify sampler readback) before reading
        ``host_tokens``.
        """
        state = self.states.get(seq.request_id)
        if state is None or not state.valid:
            return None
        k = min(int(k), self.max_T)
        if k < 1 or k not in self._draft_graphs:
            return None
        base = state.ctx_len
        if not self._ensure_pages(state, base + k + 1):
            state.valid = False
            return None
        host = self._host
        host["token"][0] = int(seq.last_token)
        self._fill_block_table(state, host["block_tables"])
        for j in range(k):
            logical = base + j
            slot, _ = self._physical_slot(state, logical)
            host["slots"][j] = slot
            host["positions"][j] = logical
            host["lens"][j] = logical + 1
        self._token_buf.copy_(host["token"], non_blocking=True)
        self._hidden_buf[0].copy_(state.last_hidden.to(self._hidden_buf.dtype))
        self._slots.copy_(host["slots"], non_blocking=True)
        self._positions.copy_(host["positions"], non_blocking=True)
        self._lens.copy_(host["lens"], non_blocking=True)
        self._block_tables.copy_(host["block_tables"], non_blocking=True)
        self._draft_graphs[k].replay()
        draft_gpu = self._draft_tokens_gpu[:k]
        draft_host = self._draft_host[:k]
        draft_host.copy_(draft_gpu, non_blocking=True)
        return draft_gpu, draft_host

    @torch.inference_mode()
    def draft(self, seq, k: int):
        res = self.draft_async(seq, k)
        if res is None:
            return None
        _, draft_host = res
        torch.cuda.current_stream().synchronize()
        return draft_host.tolist()

    @torch.inference_mode()
    def commit(
        self,
        seq,
        p: int,
        draft_tokens: list[int],
        target_hidden_rows: torch.Tensor,
    ):
        state = self.states.get(seq.request_id)
        if state is None or not state.valid:
            return
        k = len(draft_tokens)
        base = state.ctx_len
        if p <= k:
            state.ctx_len = base + p
            state.last_hidden.copy_(target_hidden_rows[p - 1].to(self.dtype))
            return
        # Bonus token accepted: append catch-up MTP entry at base + k.
        if p == k + 1:
            logical = base + k
            if not self._append_entry(
                state,
                target_hidden_rows[k - 1].to(self.dtype),
                int(draft_tokens[k - 1]),
                logical,
                non_blocking=True,
            ):
                return
            state.ctx_len = base + k + 1
            state.last_hidden.copy_(target_hidden_rows[k].to(self.dtype))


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
