import math

import pytest
import torch

from zipage.layers import linear as linear_module
from zipage.layers.linear import QKVParallelLinear, local_kv_head_count
from zipage.layers.rotary_embedding import get_rope


def test_dynamic_rope_accepts_positions_beyond_configured_max():
    rope = get_rope(
        head_size=8,
        rotary_dim=8,
        max_position=16,
        base=10000.0,
    )
    assert not hasattr(rope, "cos_sin_cache")
    positions = torch.tensor([16, 4096, 100000], dtype=torch.int64)
    query = torch.ones(3, 2, 8)
    key = torch.ones_like(query)
    q_out, k_out = rope(positions, query, key)
    assert torch.isfinite(q_out).all()
    assert torch.isfinite(k_out).all()
    another = get_rope(8, 8, 16, 10000.0)
    assert another is not rope


def test_dynamic_rope_keeps_adjacent_positions_distinct_above_fp32_int_range():
    rope = get_rope(8, 8, 16, 10000.0)
    positions = torch.tensor([2**24, 2**24 + 1], dtype=torch.int64)
    query = torch.ones(2, 1, 8)
    q_out, _ = rope(positions, query, query)
    assert not torch.allclose(q_out[0], q_out[1])


def test_qwen35_dynamic_rope_uses_double_phase_precision():
    from zipage.models.qwen3_5 import Qwen3_5RotaryEmbedding

    rope = Qwen3_5RotaryEmbedding.__new__(Qwen3_5RotaryEmbedding)
    rope.rotary_dim = 8
    rope.attention_scaling = 1.0
    rope.inv_freq = 1.0 / (
        10000.0
        ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8)
    )
    positions = torch.tensor([2**24, 2**24 + 1], dtype=torch.int64)
    cos, sin = rope.forward(positions, torch.float32)
    assert not torch.allclose(cos[0], cos[1])
    assert not torch.allclose(sin[0], sin[1])


def test_qwen35_rope_linear_scaling_matches_hf_formula():
    from types import SimpleNamespace
    from zipage.models.qwen3_5 import Qwen3_5RotaryEmbedding

    def make(rope_parameters):
        return Qwen3_5RotaryEmbedding(
            SimpleNamespace(
                rope_parameters=rope_parameters,
                rope_theta=10000.0,
                partial_rotary_factor=1.0,
                head_dim=8,
                hidden_size=8,
                num_attention_heads=1,
                max_position_embeddings=4096,
            )
        )

    default = make(
        {"rope_type": "default", "rope_theta": 10000.0}
    )
    linear = make(
        {
            "rope_type": "linear",
            "factor": 4.0,
            "rope_theta": 10000.0,
        }
    )
    assert torch.allclose(linear.inv_freq, default.inv_freq / 4.0)


def test_qwen35_rope_rejects_unsupported_type_and_invalid_partial_dim():
    from types import SimpleNamespace
    from zipage.models.qwen3_5 import Qwen3_5RotaryEmbedding

    def make(rope_parameters, partial=1.0):
        return Qwen3_5RotaryEmbedding(
            SimpleNamespace(
                rope_parameters=rope_parameters,
                rope_theta=10000.0,
                partial_rotary_factor=partial,
                head_dim=8,
                hidden_size=8,
                num_attention_heads=1,
                max_position_embeddings=4096,
            )
        )

    with pytest.raises(NotImplementedError, match="Unsupported RoPE"):
        make({"rope_type": "made_up", "rope_theta": 10000.0})
    with pytest.raises(ValueError, match="Rotary dimension must be even"):
        make(
            {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.4,
            },
            partial=0.4,
        )
    with pytest.raises(ValueError, match="Invalid rotary dimension"):
        make(
            {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.5,
            },
            partial=1.5,
        )


def test_generic_rope_supports_linear_scaling():
    default = get_rope(8, 8, 16, 10000.0)
    linear = get_rope(
        8, 8, 16, 10000.0, {"rope_type": "linear", "factor": 4.0}
    )
    assert torch.allclose(linear.inv_freq, default.inv_freq / 4.0)


def test_local_kv_head_count_supports_replication():
    assert local_kv_head_count(8, 4) == 2
    assert local_kv_head_count(2, 4) == 1
    assert local_kv_head_count(1, 8) == 1
    assert local_kv_head_count(4, 8) == 1
    with pytest.raises(AssertionError):
        local_kv_head_count(3, 4)


def test_qkv_weight_loader_replicates_kv_heads_across_tp(monkeypatch):
    monkeypatch.setattr(linear_module.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(linear_module.dist, "get_rank", lambda: 2)
    layer = QKVParallelLinear(
        hidden_size=16,
        head_size=8,
        total_num_heads=32,
        total_num_kv_heads=2,
        bias=False,
    )
    assert layer.num_kv_heads == 1
    assert layer.weight.shape[0] == (8 + 2) * 8
    full_q = torch.arange(32 * 8 * 16, dtype=torch.float32).reshape(
        32 * 8, 16
    )
    full_k = torch.arange(2 * 8 * 16, dtype=torch.float32).reshape(
        2 * 8, 16
    ) + 100000
    full_v = torch.arange(2 * 8 * 16, dtype=torch.float32).reshape(
        2 * 8, 16
    ) + 200000
    layer.weight_loader(layer.weight, full_q, "q")
    layer.weight_loader(layer.weight, full_k, "k")
    layer.weight_loader(layer.weight, full_v, "v")
    assert torch.equal(layer.weight[:64], full_q.chunk(4, 0)[2])
    # tp rank 2 owns replicated KV head 1 (ranks 2,3 share it).
    assert torch.equal(layer.weight[64:72], full_k[8:16])
    assert torch.equal(layer.weight[72:80], full_v[8:16])
