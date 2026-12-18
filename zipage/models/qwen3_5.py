"""Qwen3.5 / MiniCPM-V-4.7 text backbone (qwen3_5_text) for Zipage.

These multimodal checkpoints share the same text decoder: a 24-layer hybrid
of GatedDeltaNet linear-attention layers and full-attention layers with
output gating and partial mRoPE. Zipage here implements the language model
part for text generation; vision towers / MTP weights are skipped at load.
"""

from __future__ import annotations

from collections import deque
import math

import torch
import torch.nn.functional as F
from torch import nn

from zipage.layers.attention import Attention
from zipage.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from zipage.layers.rotary_embedding import compute_rope_parameters
from zipage.utils.context import get_context
from fla.ops.gated_delta_rule import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)
from zipage.kernel.rms_norm import (
    gated_rms_norm,
    zero_centered_rms_norm,
)
from zipage.kernel.rotary import partial_rotary
from zipage.kernel.swiglu import swiglu
from zipage.kernel.conv_state import causal_conv1d_state_silu
from zipage.kernel.conv_verify import causal_conv1d_verify
from zipage.kernel.gdn_verify import gdn_verify
from zipage.kernel.gdn_replayssm import gdn_replayssm_spec_decode
from zipage.kernel.fp8_linear import fp8_linear, quantize_weight_fp8


class _FusedLinear(nn.Module):
    """Single Linear holding concatenated checkpoint projections."""

    def __init__(self, in_features: int, shard_sizes: list[tuple[str, int]]):
        super().__init__()
        self._ranges: dict[str, tuple[int, int]] = {}
        offset = 0
        for shard_id, size in shard_sizes:
            self._ranges[shard_id] = (offset, offset + size)
            offset += size
        self.in_features = in_features
        self.out_features = offset
        self.weight = nn.Parameter(torch.empty(offset, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.weight.weight_loader = self.weight_loader
        self.fp8 = False
        self.register_buffer("weight_scale", None, persistent=False)

    def to_fp8(self):
        if self.fp8:
            return
        wq, scale = quantize_weight_fp8(self.weight.data)
        self.weight = nn.Parameter(wq, requires_grad=False)
        self.weight_scale = scale
        self.fp8 = True

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, shard_id):
        start, end = self._ranges[shard_id]
        if loaded_weight.shape[0] != end - start:
            raise ValueError(
                f"shard {shard_id!r} expected rows {end - start}, "
                f"got {loaded_weight.shape[0]}"
            )
        param.data[start:end].copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fp8:
            return fp8_linear(x, self.weight, self.weight_scale)
        return F.linear(x, self.weight)


class _FP8Linear(nn.Module):
    """Drop-in replacement for bias-free nn.Linear with FP8 weights."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        if linear.bias is not None:
            raise ValueError("FP8 linear conversion requires bias=False")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        wq, scale = quantize_weight_fp8(linear.weight.data)
        self.weight = nn.Parameter(wq, requires_grad=False)
        self.register_buffer("weight_scale", scale, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fp8_linear(x, self.weight, self.weight_scale)


def convert_qwen35_model_to_fp8(model: nn.Module) -> nn.Module:
    """Convert Qwen3.5 linear layers to FP8 in place, keeping norms/embeddings BF16."""

    def _convert(module: nn.Module):
        for name, child in list(module.named_children()):
            if isinstance(child, _FusedLinear):
                child.to_fp8()
            elif type(child) is nn.Linear:
                setattr(module, name, _FP8Linear(child))
            else:
                _convert(child)

    _convert(model)
    return model


class Qwen3_5RMSNorm(nn.Module):
    """Zero-centred RMSNorm: output = norm(x) * (1 + weight)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        return zero_centered_rms_norm(x, self.weight, self.eps, residual)


class Qwen3_5RMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return gated_rms_norm(
            hidden_states, gate, self.weight, self.variance_epsilon
        )


class Qwen3_5RotaryEmbedding(nn.Module):
    """Partial mRoPE for text-only inputs (all T/H/W positions equal)."""

    def __init__(self, config):
        super().__init__()
        rope = dict(
            getattr(config, "rope_parameters", None)
            or getattr(config, "rope_scaling", None)
            or {}
        )
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        base = rope.get("rope_theta", getattr(config, "rope_theta", 10000000.0))
        partial = rope.get("partial_rotary_factor", getattr(config, "partial_rotary_factor", 1.0))
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        self.head_dim = int(head_dim)
        self.rotary_dim = int(head_dim * partial)
        if not 0 < self.rotary_dim <= self.head_dim:
            raise ValueError(
                f"Invalid rotary dimension {self.rotary_dim} "
                f"for head_dim={self.head_dim}"
            )
        if self.rotary_dim % 2:
            raise ValueError(
                f"Rotary dimension must be even, got {self.rotary_dim}"
            )
        inv_freq, self.attention_scaling = compute_rope_parameters(
            rope_type,
            base,
            self.rotary_dim,
            int(getattr(config, "max_position_embeddings", 4096)),
            rope,
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, positions: torch.Tensor, dtype: torch.dtype):
        inv_freq = self.inv_freq.to(
            device=positions.device, dtype=torch.float64
        )
        freqs = positions.to(torch.float64)[:, None] * inv_freq[None, :]
        cos = (freqs.cos() * self.attention_scaling).to(torch.float32)
        sin = (freqs.sin() * self.attention_scaling).to(torch.float32)
        # Text-only mRoPE recomposition is equivalent to duplicating each frequency.
        cos = torch.cat([cos, cos], dim=-1).to(dtype)
        sin = torch.cat([sin, sin], dim=-1).to(dtype)
        return cos, sin


def apply_rotary_pos_emb(q, k, cos, sin):
    rot_dim = cos.shape[-1]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    def _apply(x):
        x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
        x1 = x_rot[..., : rot_dim // 2]
        x2 = x_rot[..., rot_dim // 2 :]
        rotated = torch.cat((-x2, x1), dim=-1)
        out_rot = x_rot * cos + rotated * sin
        return torch.cat([out_rot, x_pass], dim=-1)

    return _apply(q), _apply(k)


class Qwen3_5Attention(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        bias = bool(getattr(config, "attention_bias", False))

        if bias:
            raise ValueError("Qwen3.5 fused projection assumes attention_bias=False")
        self.qkv_proj = _FusedLinear(
            config.hidden_size,
            [
                ("q", self.num_heads * self.head_dim * 2),
                ("k", self.num_kv_heads * self.head_dim),
                ("v", self.num_kv_heads * self.head_dim),
            ],
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=bias
        )
        self.q_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn = Attention(
            self.num_heads, self.head_dim, self.scaling, self.num_kv_heads
        )

    def forward_attention(self, positions, hidden_states, rotary):
        n_tokens = hidden_states.shape[0]
        qkv = self.qkv_proj(hidden_states)
        q_size = self.num_heads * self.head_dim * 2
        kv_size = self.num_kv_heads * self.head_dim
        q_gate, k, v = torch.split(qkv, [q_size, kv_size, kv_size], dim=-1)
        q_gate = q_gate.reshape(n_tokens, self.num_heads, 2 * self.head_dim)
        q, gate = q_gate[:, :, : self.head_dim], q_gate[:, :, self.head_dim :]
        k = k.reshape(n_tokens, self.num_kv_heads, self.head_dim)
        v = v.reshape(n_tokens, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        if isinstance(rotary, tuple):
            cos, sin = rotary
            if cos.dtype != q.dtype:
                cos = cos.to(q.dtype)
                sin = sin.to(q.dtype)
        else:
            cos, sin = rotary(positions, q.dtype)
        q = partial_rotary(q, cos, sin)
        k = partial_rotary(k, cos, sin)
        o = self.attn(q, k, v)
        o = o.reshape(n_tokens, self.num_heads * self.head_dim)
        o = o * torch.sigmoid(gate.reshape(n_tokens, -1))
        return self.o_proj(o)


class ReplayStateManager:
    """Shared ReplaySSM ring cursors for all GDN layers of one model.

    Slot 0 is reserved as a null/padding slot.  Slots ``1..max_active`` map
    one-to-one to active requests (shared by every GDN layer); cursors are
    kept on host and copied into the static graph buffers before each step.
    """

    def __init__(self, max_active: int, max_spec_len: int, buffer_len: int):
        self.max_active = max(1, int(max_active))
        self.total_slots = self.max_active + 1
        self.max_spec_len = max(1, int(max_spec_len))
        self.buffer_len = max(1, int(buffer_len))
        self.flush_threshold = self.buffer_len + self.max_spec_len
        self.ring_len = 1 << (self.flush_threshold - 1).bit_length()
        self.ring_mask = self.ring_len - 1
        self.free_slots = deque(range(1, self.total_slots))
        self.rid_to_slot: dict[int, int] = {}
        self.write_pos = [0] * self.total_slots
        self.cache_base = [0] * self.total_slots
        self.is_flush = [0] * self.total_slots

    def acquire(self, rid: int) -> int:
        slot = self.rid_to_slot.get(rid)
        if slot is not None:
            return slot
        if not self.free_slots:
            raise RuntimeError(
                "ReplaySSM state slots exhausted; increase --max-num-seqs or "
                "disable --replayssm"
            )
        slot = self.free_slots.popleft()
        self.rid_to_slot[rid] = slot
        return slot

    def slot(self, rid: int) -> int:
        return self.rid_to_slot[rid]

    def release(self, rid: int):
        slot = self.rid_to_slot.pop(rid, None)
        if slot is not None:
            self.write_pos[slot] = 0
            self.cache_base[slot] = 0
            self.is_flush[slot] = 0
            self.free_slots.append(slot)

    def reset(self):
        """Release every slot and reset ring cursors (used by engine reset)."""
        self.free_slots = deque(range(1, self.total_slots))
        self.rid_to_slot.clear()
        for i in range(self.total_slots):
            self.write_pos[i] = 0
            self.cache_base[i] = 0
            self.is_flush[i] = 0

    def reset_cursor(self, rid: int):
        slot = self.acquire(rid)
        self.write_pos[slot] = 0
        self.cache_base[slot] = 0
        self.is_flush[slot] = int(
            2 * self.max_spec_len > self.flush_threshold
        )
        return slot

    def cursor(self, rid: int):
        slot = self.acquire(rid)
        return (
            slot,
            self.write_pos[slot],
            self.cache_base[slot],
            self.is_flush[slot],
        )

    def commit(self, rid: int, accepted: int):
        slot = self.acquire(rid)
        wp = self.write_pos[slot]
        cb = self.cache_base[slot]
        fl = self.is_flush[slot]
        total = int(accepted)
        if total > 0 and fl:
            cb = (cb + wp) & self.ring_mask
            wp = total
        else:
            wp = wp + total
        self.write_pos[slot] = wp
        self.cache_base[slot] = cb
        self.is_flush[slot] = int(
            wp + 2 * self.max_spec_len > self.flush_threshold
        )


class Qwen3_5GatedDeltaNet(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.activation = config.hidden_act
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = Qwen3_5RMSNormGated(
            self.head_v_dim, eps=config.rms_norm_eps
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj = _FusedLinear(
            self.hidden_size,
            [
                ("qkv", self.conv_dim),
                ("z", self.value_dim),
                ("b", self.num_v_heads),
                ("a", self.num_v_heads),
            ],
        )
        self._states: dict[int, dict] = {}
        self.replayssm_enabled = False
        self._replay_manager: ReplayStateManager | None = None
        self._replay_checkpoint = None
        self._replay_d = None
        self._replay_k = None
        self._replay_g = None

    def configure_replayssm(self, manager: ReplayStateManager):
        """Enable ReplaySSM checkpoint+ring state for this layer."""
        if self.replayssm_enabled:
            return
        device = self.conv1d.weight.device
        dtype = self.conv1d.weight.dtype
        slots = manager.total_slots
        ring = manager.ring_len
        self._replay_manager = manager
        self._replay_checkpoint = torch.zeros(
            (
                slots,
                self.num_v_heads,
                self.head_v_dim,
                self.head_k_dim,
            ),
            dtype=torch.float32,
            device=device,
        )
        self._replay_d = torch.zeros(
            (slots, self.num_v_heads, ring, self.head_v_dim),
            dtype=dtype,
            device=device,
        )
        self._replay_k = torch.zeros(
            (slots, self.num_k_heads, ring, self.head_k_dim),
            dtype=dtype,
            device=device,
        )
        self._replay_g = torch.zeros(
            (slots, self.num_v_heads, ring),
            dtype=torch.float32,
            device=device,
        )
        self.replayssm_enabled = True

    def _replay_materialize(self, slot: int) -> torch.Tensor:
        """Fold checkpoint + ring history into a full [HV, K, V] state."""
        mgr = self._replay_manager
        wp = mgr.write_pos[slot]
        base = mgr.cache_base[slot]
        ckpt = self._replay_checkpoint[slot].transpose(-1, -2)  # [HV, K, V]
        if wp <= 0:
            return ckpt.float().clone()
        idx = (
            (base + torch.arange(wp, device=ckpt.device, dtype=torch.int64))
            & mgr.ring_mask
        )
        g = self._replay_g[slot][:, idx].float()  # [HV, wp]
        G = g.cumsum(dim=-1)
        g_total = G[:, -1]
        decay = torch.exp(g_total[:, None] - G)
        d = self._replay_d[slot][:, idx, :].float() * decay[:, :, None]
        k = self._replay_k[slot][:, idx, :].float()  # [H, wp, K]
        rep = self.num_v_heads // self.num_k_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=0)
        state = ckpt.float() * torch.exp(g_total)[:, None, None] + torch.einsum(
            "hwv,hwk->hkv", d, k
        )
        return state.to(torch.float32)

    def _replay_prefill_init(self, rid: int, device, dtype):
        was_new = rid not in self._states
        state = self._init_state(rid, device, dtype)
        if not self.replayssm_enabled:
            return state, state["recurrent"]
        slot = self._replay_manager.acquire(rid)
        if was_new:
            init_rec = torch.zeros(
                self.num_v_heads,
                self.head_k_dim,
                self.head_v_dim,
                device=device,
                dtype=torch.float32,
            )
        else:
            init_rec = self._replay_materialize(slot)
        return state, init_rec

    def _replay_prefill_finish(self, rid: int, new_state: torch.Tensor):
        if self.replayssm_enabled:
            slot = self._replay_manager.slot(rid)
            self._replay_checkpoint[slot].copy_(
                new_state.to(torch.float32).transpose(-1, -2)
            )
            # Cursor reset is model-wide (all GDN layers share one ring
            # cursor) and happens in ModelRunner after the full forward.
        else:
            self._states[rid]["recurrent"].copy_(new_state)

    def _project_inputs(self, hidden_states):
        proj = self.in_proj(hidden_states)
        mixed_qkv, z, b, a = torch.split(
            proj,
            [self.conv_dim, self.value_dim, self.num_v_heads, self.num_v_heads],
            dim=-1,
        )
        return (
            mixed_qkv.contiguous(),
            z,
            b.contiguous(),
            a.contiguous(),
        )

    def _init_state(self, request_id: int, device, dtype):
        state = self._states.get(request_id)
        if state is None:
            state = {
                "conv": torch.zeros(
                    self.conv_dim,
                    max(self.conv_kernel_size - 1, 0),
                    device=device,
                    dtype=dtype,
                ),
            }
            if not self.replayssm_enabled:
                state["recurrent"] = torch.zeros(
                    self.num_v_heads,
                    self.head_k_dim,
                    self.head_v_dim,
                    device=device,
                    dtype=torch.float32,
                )
            self._states[request_id] = state
        return state

    def clear_request_states(self, request_ids):
        for rid in request_ids:
            self._states.pop(rid, None)

    def snapshot_gdn_state(self, request_id: int):
        """Return a CPU snapshot of this layer's per-request GDN state.

        Used by the state prefix cache at a shared system/tools boundary.
        The replay checkpoint is already stored transposed; copy it as-is so
        restoring is a straight device copy.
        """
        state = self._states.get(request_id)
        if state is None:
            return None
        snap = {"conv": state["conv"].detach().to("cpu", copy=True)}
        if self.replayssm_enabled:
            mgr = self._replay_manager
            slot = mgr.rid_to_slot.get(request_id)
            if slot is None:
                return None
            write_pos = int(mgr.write_pos[slot])
            cache_base = int(mgr.cache_base[slot])
            is_flush = int(mgr.is_flush[slot])
            if write_pos > 0:
                # A raw checkpoint alone is insufficient when the shared ring
                # cursor is nonzero.  Materialize the full state and store it
                # as a normalized checkpoint with a zero cursor.
                checkpoint = (
                    self._replay_materialize(slot)
                    .detach()
                    .to("cpu", copy=True)
                    .transpose(-1, -2)
                    .contiguous()
                )
                write_pos = 0
                cache_base = 0
                is_flush = 0
            else:
                checkpoint = (
                    self._replay_checkpoint[slot]
                    .detach()
                    .to("cpu", copy=True)
                )
            snap.update(
                checkpoint=checkpoint,
                write_pos=write_pos,
                cache_base=cache_base,
                is_flush=is_flush,
            )
        else:
            rec = state.get("recurrent")
            if rec is None:
                return None
            snap["recurrent"] = rec.detach().to("cpu", copy=True)
        return snap

    def restore_gdn_state(self, request_id: int, snap):
        device = self.conv1d.weight.device
        dtype = self.conv1d.weight.dtype
        state = self._init_state(request_id, device, dtype)
        state["conv"].copy_(snap["conv"])
        if self.replayssm_enabled:
            mgr = self._replay_manager
            slot = mgr.reset_cursor(request_id)
            self._replay_checkpoint[slot].copy_(snap["checkpoint"])
            mgr.write_pos[slot] = int(snap.get("write_pos", 0))
            mgr.cache_base[slot] = int(snap.get("cache_base", 0))
            mgr.is_flush[slot] = int(snap.get("is_flush", 0))
        else:
            state["recurrent"].copy_(snap["recurrent"])

    def graph_init_states(self, slot_ids, device, dtype):
        for sid in slot_ids:
            state = self._init_state(sid, device, dtype)
            state["conv"].zero_()
            if "recurrent" in state:
                state["recurrent"].zero_()

    def graph_copy_in(self, request_ids, slot_ids):
        conv_dst, conv_src = [], []
        rec_dst, rec_src = [], []
        for rid, sid in zip(request_ids, slot_ids):
            dst = self._states[sid]
            src = self._init_state(rid, dst["conv"].device, dst["conv"].dtype)
            conv_dst.append(dst["conv"])
            conv_src.append(src["conv"])
            if "recurrent" in dst and "recurrent" in src:
                rec_dst.append(dst["recurrent"])
                rec_src.append(src["recurrent"])
        if conv_dst:
            if conv_dst[0].is_cuda:
                torch._foreach_copy_(conv_dst, conv_src)
                if rec_dst:
                    torch._foreach_copy_(rec_dst, rec_src)
            else:
                for d, s in zip(conv_dst, conv_src):
                    d.copy_(s)
                for d, s in zip(rec_dst, rec_src):
                    d.copy_(s)

    def graph_copy_out(self, slot_ids, request_ids):
        conv_dst, conv_src = [], []
        rec_dst, rec_src = [], []
        for sid, rid in zip(slot_ids, request_ids):
            src = self._states[sid]
            dst = self._init_state(rid, src["conv"].device, src["conv"].dtype)
            conv_dst.append(dst["conv"])
            conv_src.append(src["conv"])
            if "recurrent" in dst and "recurrent" in src:
                rec_dst.append(dst["recurrent"])
                rec_src.append(src["recurrent"])
        if conv_dst:
            if conv_dst[0].is_cuda:
                torch._foreach_copy_(conv_dst, conv_src)
                if rec_dst:
                    torch._foreach_copy_(rec_dst, rec_src)
            else:
                for d, s in zip(conv_dst, conv_src):
                    d.copy_(s)
                for d, s in zip(rec_dst, rec_src):
                    d.copy_(s)

    def _linear_attn_prefill_seq(self, hidden_states, request_id):
        state, init_rec = self._replay_prefill_init(
            request_id, hidden_states.device, hidden_states.dtype
        )
        mixed_qkv, z, b, a = self._project_inputs(hidden_states)
        z = z.reshape(-1, self.num_v_heads, self.head_v_dim)

        k_state = self.conv_kernel_size - 1
        conv_state_t = state["conv"].transpose(0, 1)     # [k-1, conv_dim]
        x_in = torch.cat([conv_state_t, mixed_qkv], dim=0)  # [k-1+L, conv_dim]
        conv_out = F.conv1d(
            x_in.transpose(0, 1).unsqueeze(0).to(self.conv1d.weight.dtype),
            self.conv1d.weight,
            bias=None,
            groups=self.conv_dim,
        )[:, :, : mixed_qkv.shape[0]]
        if k_state > 0:
            state["conv"].copy_(
                x_in[-k_state:].transpose(0, 1).to(state["conv"].dtype)
            )
        conv_out = conv_out.squeeze(0).transpose(0, 1)
        conv_out = F.silu(conv_out.to(mixed_qkv.dtype))

        query, key, value = torch.split(
            conv_out,
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )
        query = query.reshape(-1, self.num_k_heads, self.head_k_dim)
        key = key.reshape(-1, self.num_k_heads, self.head_k_dim)
        value = value.reshape(-1, self.num_v_heads, self.head_v_dim)
        core_attn_out, new_state = chunk_gated_delta_rule(
            q=query.unsqueeze(0),
            k=key.unsqueeze(0),
            v=value.unsqueeze(0),
            g=a.unsqueeze(0),
            beta=b.unsqueeze(0),
            initial_state=init_rec.unsqueeze(0),
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            use_beta_sigmoid_in_kernel=True,
        )
        core_attn_out = core_attn_out.squeeze(0)
        self._replay_prefill_finish(request_id, new_state.squeeze(0))
        core = core_attn_out.reshape(-1, self.head_v_dim)
        z_flat = z.reshape(-1, self.head_v_dim)
        core = self.norm(core, z_flat).reshape(-1, self.value_dim)
        return self.out_proj(core)

    def _linear_attn_prefill_packed(self, hidden_states, cu_list, seq_ids):
        total = hidden_states.shape[0]
        mixed_qkv, z, b, a = self._project_inputs(hidden_states)
        z = z.reshape(total, self.num_v_heads, self.head_v_dim)

        k_state = self.conv_kernel_size - 1
        conv_outputs = []
        states = []
        init_recs = []
        for i, rid in enumerate(seq_ids):
            start, end = cu_list[i], cu_list[i + 1]
            state, init_rec = self._replay_prefill_init(
                rid, hidden_states.device, hidden_states.dtype
            )
            states.append(state)
            init_recs.append(init_rec)
            chunk_qkv = mixed_qkv[start:end]
            if k_state > 0:
                conv_state_t = state["conv"].transpose(0, 1)
                x_in = torch.cat([conv_state_t, chunk_qkv], dim=0)
                conv_out = F.conv1d(
                    x_in.transpose(0, 1).unsqueeze(0).to(self.conv1d.weight.dtype),
                    self.conv1d.weight,
                    bias=None,
                    groups=self.conv_dim,
                )[:, :, : chunk_qkv.shape[0]]
                state["conv"].copy_(
                    x_in[-k_state:].transpose(0, 1).to(state["conv"].dtype)
                )
                conv_out = conv_out.squeeze(0).transpose(0, 1)
            else:
                conv_out = F.conv1d(
                    chunk_qkv.transpose(0, 1).unsqueeze(0).to(
                        self.conv1d.weight.dtype
                    ),
                    self.conv1d.weight,
                    bias=None,
                    groups=self.conv_dim,
                ).squeeze(0).transpose(0, 1)
            conv_outputs.append(F.silu(conv_out.to(chunk_qkv.dtype)))

        conv_out = torch.cat(conv_outputs, dim=0)
        query, key, value = torch.split(
            conv_out,
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )
        query = query.reshape(total, self.num_k_heads, self.head_k_dim)
        key = key.reshape(total, self.num_k_heads, self.head_k_dim)
        value = value.reshape(total, self.num_v_heads, self.head_v_dim)
        init_states = torch.stack(init_recs, dim=0)
        ctx = get_context()
        cu_tensor = getattr(ctx, "cu_seqlens_q", None)
        if (
            isinstance(cu_tensor, torch.Tensor)
            and cu_tensor.numel() == len(cu_list) + 1
        ):
            cu_seqlens = cu_tensor.to(torch.long)
        else:
            cu_seqlens = torch.tensor(
                cu_list, dtype=torch.long, device=hidden_states.device
            )
        core_attn_out, new_states = chunk_gated_delta_rule(
            q=query.unsqueeze(0),
            k=key.unsqueeze(0),
            v=value.unsqueeze(0),
            g=a.unsqueeze(0),
            beta=b.unsqueeze(0),
            initial_state=init_states,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            use_beta_sigmoid_in_kernel=True,
            cu_seqlens=cu_seqlens,
        )
        for rid, new_state in zip(seq_ids, new_states):
            self._replay_prefill_finish(rid, new_state)
        core = core_attn_out.squeeze(0).reshape(-1, self.head_v_dim)
        z_flat = z.reshape(-1, self.head_v_dim)
        core = self.norm(core, z_flat).reshape(-1, self.value_dim)
        return self.out_proj(core)

    def _linear_attn_decode(self, hidden_states, seq_ids):
        batch = hidden_states.shape[0]
        mixed_qkv, z, b, a = self._project_inputs(hidden_states)
        z = z.reshape(batch, self.num_v_heads, self.head_v_dim)
        states = [
            self._init_state(rid, hidden_states.device, hidden_states.dtype)
            for rid in seq_ids
        ]
        k_state = self.conv_kernel_size - 1
        single = len(states) == 1
        fused_conv = False
        if k_state > 0:
            if single:
                conv_out = torch.empty_like(mixed_qkv[0])
                causal_conv1d_state_silu(
                    states[0]["conv"],
                    mixed_qkv[0],
                    self.conv1d.weight[:, 0, :],
                    conv_out,
                )
                conv_out = conv_out.unsqueeze(0)
                fused_conv = True
            else:
                conv_stack = torch.stack([s["conv"] for s in states], dim=0)
                window = torch.cat(
                    [conv_stack, mixed_qkv.unsqueeze(-1)], dim=-1
                ).to(self.conv1d.weight.dtype)          # [B, conv_dim, k]
                conv_out = F.conv1d(
                    window, self.conv1d.weight, bias=None, groups=self.conv_dim
                ).squeeze(-1)
                new_conv = window[:, :, -k_state:]
                for i, s in enumerate(states):
                    s["conv"].copy_(new_conv[i].to(s["conv"].dtype))
        else:
            conv_out = F.conv1d(
                mixed_qkv.unsqueeze(-1).to(self.conv1d.weight.dtype),
                self.conv1d.weight,
                bias=None,
                groups=self.conv_dim,
            ).squeeze(-1)
        if not fused_conv:
            conv_out = F.silu(conv_out.to(mixed_qkv.dtype))
        else:
            conv_out = conv_out.to(mixed_qkv.dtype)
        if self.replayssm_enabled:
            mgr = self._replay_manager
            ctx = get_context()
            if ctx.replay_indices is not None:
                state_idx = ctx.replay_indices[:batch]
                wp_t = ctx.replay_write_pos[:batch]
                cb_t = ctx.replay_cache_base[:batch]
                fl_t = ctx.replay_is_flush[:batch]
            else:
                rows = [mgr.cursor(rid) for rid in seq_ids]
                state_idx = torch.tensor(
                    [r[0] for r in rows], dtype=torch.int32, device=conv_out.device
                )
                wp_t = torch.tensor(
                    [r[1] for r in rows], dtype=torch.int32, device=conv_out.device
                )
                cb_t = torch.tensor(
                    [r[2] for r in rows], dtype=torch.int32, device=conv_out.device
                )
                fl_t = torch.tensor(
                    [r[3] for r in rows], dtype=torch.int8, device=conv_out.device
                )
            out = torch.empty(
                (batch, self.num_v_heads, self.head_v_dim),
                dtype=conv_out.dtype,
                device=conv_out.device,
            )
            gdn_replayssm_spec_decode(
                conv_out.contiguous(),
                a,
                b,
                self.A_log,
                self.dt_bias,
                self._replay_checkpoint,
                self._replay_d,
                self._replay_k,
                self._replay_g,
                out,
                1,
                state_idx,
                wp_t,
                cb_t,
                fl_t,
                mgr.flush_threshold,
                mgr.max_spec_len,
                scale=self.head_k_dim**-0.5,
            )
            core = self.norm(
                out.reshape(-1, self.head_v_dim),
                z.reshape(-1, self.head_v_dim),
            ).reshape(batch, self.value_dim)
            return self.out_proj(core)
        query, key, value = torch.split(
            conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(batch, self.num_k_heads, self.head_k_dim)
        key = key.reshape(batch, self.num_k_heads, self.head_k_dim)
        value = value.reshape(batch, self.num_v_heads, self.head_v_dim)
        if single:
            rec_stack = states[0]["recurrent"].unsqueeze(0)
        else:
            rec_stack = torch.stack([s["recurrent"] for s in states], dim=0)
        out, new_rec = fused_recurrent_gated_delta_rule(
            q=query.unsqueeze(1),
            k=key.unsqueeze(1),
            v=value.unsqueeze(1),
            g=a.unsqueeze(1),
            beta=b.unsqueeze(1),
            initial_state=rec_stack,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            use_beta_sigmoid_in_kernel=True,
        )
        out = out.squeeze(1)
        if single:
            states[0]["recurrent"].copy_(new_rec[0])
        else:
            for i, s in enumerate(states):
                s["recurrent"].copy_(new_rec[i])
        core = self.norm(
            out.reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
        ).reshape(batch, self.value_dim)
        return self.out_proj(core)

    def _linear_attn_verify(self, hidden_states):
        context = get_context()
        bufs = context.verify_buffers
        seq_ids = context.seq_ids or [0]
        bs = len(seq_ids)
        rows = hidden_states.shape[0]
        T = rows // bs
        # Keep projections as contiguous views: the strided verify kernels
        # consume them directly and avoid extra copies.  Projections run once
        # across all sequences so weights are read a single time per batch.
        proj = self.in_proj(hidden_states)
        conv_dim = self.conv_dim
        value_dim = self.value_dim
        mixed_qkv = proj[:, :conv_dim]
        z = proj[:, conv_dim : conv_dim + value_dim]
        num_b = self.num_v_heads
        b = proj[:, conv_dim + value_dim : conv_dim + value_dim + num_b]
        a = proj[:, conv_dim + value_dim + num_b :]
        conv_out = torch.empty(
            (rows, conv_dim), dtype=hidden_states.dtype, device=hidden_states.device
        )
        conv_states_all = bufs["conv"][self.layer_idx]
        for i, rid in enumerate(seq_ids):
            seg = slice(i * T, (i + 1) * T)
            state = self._init_state(
                rid, hidden_states.device, hidden_states.dtype
            )
            causal_conv1d_verify(
                state["conv"],
                mixed_qkv[seg],
                self.conv1d.weight[:, 0, :],
                out=conv_out[seg],
                states_out=conv_states_all[i, :T],
            )
        if self.replayssm_enabled:
            mgr = self._replay_manager
            rec_out = torch.empty(
                (rows, self.num_v_heads, self.head_v_dim),
                dtype=conv_out.dtype,
                device=conv_out.device,
            )
            state_idx = context.replay_indices[:bs]
            wp_t = context.replay_write_pos[:bs]
            cb_t = context.replay_cache_base[:bs]
            fl_t = context.replay_is_flush[:bs]
            gdn_replayssm_spec_decode(
                conv_out.contiguous(),
                a,
                b,
                self.A_log,
                self.dt_bias,
                self._replay_checkpoint,
                self._replay_d,
                self._replay_k,
                self._replay_g,
                rec_out,
                T,
                state_idx,
                wp_t,
                cb_t,
                fl_t,
                mgr.flush_threshold,
                mgr.max_spec_len,
                scale=self.head_k_dim**-0.5,
            )
            z3 = z.reshape(rows, self.num_v_heads, self.head_v_dim)
            core = self.norm(rec_out, z3).reshape(rows, self.value_dim)
            return self.out_proj(core)
        query, key, value = torch.split(
            conv_out, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(rows, self.num_k_heads, self.head_k_dim)
        key = key.reshape(rows, self.num_k_heads, self.head_k_dim)
        value = value.reshape(rows, self.num_v_heads, self.head_v_dim)
        rec_out = torch.empty(
            (rows, self.num_v_heads, self.head_v_dim),
            dtype=value.dtype,
            device=value.device,
        )
        rec_states_all = bufs["rec"][self.layer_idx]
        a_flat = a.reshape(rows, self.num_v_heads)
        b_flat = b.reshape(rows, self.num_v_heads)
        for i, rid in enumerate(seq_ids):
            seg = slice(i * T, (i + 1) * T)
            state = self._init_state(
                rid, hidden_states.device, hidden_states.dtype
            )
            gdn_verify(
                query[seg].unsqueeze(0),
                key[seg].unsqueeze(0),
                value[seg].unsqueeze(0),
                a_flat[seg].unsqueeze(0),
                b_flat[seg].unsqueeze(0),
                self.A_log,
                self.dt_bias,
                state["recurrent"].unsqueeze(0),
                rec_states_all[i, :T],
                out=rec_out[seg].unsqueeze(0),
            )
        z3 = z.reshape(rows, self.num_v_heads, self.head_v_dim)
        core = self.norm(rec_out, z3).reshape(rows, self.value_dim)
        return self.out_proj(core)

    def commit_verify_state(self, request_id, p, verify_buffers, seq_index: int = 0):
        state = self._states.get(request_id)
        if state is None:
            return
        if not self.replayssm_enabled:
            state["recurrent"].copy_(
                verify_buffers["rec"][self.layer_idx][seq_index][p - 1]
            )
        state["conv"].copy_(
            verify_buffers["conv"][self.layer_idx][seq_index][p - 1]
        )

    def forward(self, positions, hidden_states):
        context = get_context()
        if context.is_prefill:
            cu = context.cu_seqlens_q
            seq_ids = getattr(context, "seq_ids", None)
            if cu is None:
                return self._linear_attn_prefill_seq(hidden_states, 0)
            cu_list = getattr(context, "cu_seqlens_q_list", None)
            if cu_list is None:
                cu_list = cu.tolist()
            if seq_ids is None:
                seq_ids = list(range(len(cu_list) - 1))
            if len(seq_ids) == 1:
                return self._linear_attn_prefill_seq(
                    hidden_states, seq_ids[0]
                )
            if all(cu_list[i + 1] > cu_list[i] for i in range(len(seq_ids))):
                return self._linear_attn_prefill_packed(
                    hidden_states, cu_list, seq_ids
                )
            outputs = []
            for i in range(len(cu_list) - 1):
                s, e = cu_list[i], cu_list[i + 1]
                if e <= s:
                    continue
                outputs.append(
                    self._linear_attn_prefill_seq(
                        hidden_states[s:e], seq_ids[i]
                    )
                )
            return torch.cat(outputs, dim=0)
        if context.is_spec_verify:
            return self._linear_attn_verify(hidden_states)
        seq_ids = getattr(context, "seq_ids", None)
        if seq_ids is None:
            seq_ids = list(range(hidden_states.shape[0]))
        return self._linear_attn_decode(hidden_states, seq_ids)


class Qwen3_5MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.intermediate_size = config.intermediate_size
        self.gate_up_proj = _FusedLinear(
            config.hidden_size,
            [
                ("gate", config.intermediate_size),
                ("up", config.intermediate_size),
            ],
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )
        self.act_fn = F.silu

    def forward(self, x):
        return self.down_proj(swiglu(self.gate_up_proj(x), self.intermediate_size))


class Qwen3_5DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        layer_types = getattr(config, "layer_types", None)
        block_type = layer_types[layer_idx] if layer_types else "full_attention"
        self.block_type = block_type
        if block_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen3_5Attention(config, layer_idx)
        self.mlp = Qwen3_5MLP(config)
        self.input_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(self, positions, hidden_states, residual, rotary):
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if self.block_type == "linear_attention":
            hidden_states = self.linear_attn(positions, hidden_states)
        else:
            hidden_states = self.self_attn.forward_attention(
                positions, hidden_states, rotary
            )
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3_5Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )
        self.layers = nn.ModuleList(
            [
                Qwen3_5DecoderLayer(config, i)
                for i in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5RotaryEmbedding(config)

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        rotary = (
            self.rotary_emb(positions, hidden_states.dtype)
            if positions.numel() > 0
            else self.rotary_emb
        )
        for layer in self.layers:
            hidden_states, residual = layer(
                positions, hidden_states, residual, rotary
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def clear_request_states(self, request_ids):
        for module in self.modules():
            if module is not self and hasattr(module, "clear_request_states"):
                module.clear_request_states(request_ids)


class Qwen3_5ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "in_proj_qkv": ("in_proj", "qkv"),
        "in_proj_z": ("in_proj", "z"),
        "in_proj_b": ("in_proj", "b"),
        "in_proj_a": ("in_proj", "a"),
        "gate_proj": ("gate_up_proj", "gate"),
        "up_proj": ("gate_up_proj", "up"),
    }

    def __init__(self, config):
        super().__init__()
        self.model = Qwen3_5Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", True):
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
