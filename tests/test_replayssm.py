import copy
from types import SimpleNamespace

import pytest
import torch

from zipage.kernel.gdn_replayssm import gdn_replayssm_spec_decode
from zipage.kernel.gdn_verify import gdn_verify

cuda_available = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not cuda_available, reason="CUDA required")


def _make_inputs(T, H, HV, K, V, dtype=torch.bfloat16, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    conv_dim = 2 * H * K + HV * V
    x = torch.randn(T, conv_dim, device=dev, dtype=dtype) * 0.5
    a = torch.randn(T, HV, device=dev, dtype=dtype) * 0.1
    b = torch.randn(T, HV, device=dev, dtype=dtype) * 0.1
    A_log = torch.randn(HV, device=dev, dtype=torch.float32) * 0.05
    dt_bias = torch.randn(HV, device=dev, dtype=torch.float32) * 0.05
    return x, a, b, A_log, dt_bias


def _seq_oracle(x, a, b, A_log, dt_bias, state_hkv, H, HV, K, V, T):
    q, k, v = x.split([H * K, H * K, HV * V], dim=-1)
    q = q.reshape(T, H, K).unsqueeze(0)
    k = k.reshape(T, H, K).unsqueeze(0)
    v = v.reshape(T, HV, V).unsqueeze(0)
    hs = torch.empty(T, HV, K, V, device=x.device, dtype=torch.float32)
    out = torch.empty(1, T, HV, V, device=x.device, dtype=x.dtype)
    gdn_verify(
        q,
        k,
        v,
        a.unsqueeze(0).contiguous(),
        b.unsqueeze(0).contiguous(),
        A_log,
        dt_bias,
        state_hkv.unsqueeze(0),
        hs,
        out=out,
    )
    return out[0], hs


def _setup_pool(H, HV, K, V, ring, dtype=torch.bfloat16, slots=2):
    dev = "cuda"
    ckpt = torch.zeros(slots, HV, V, K, device=dev, dtype=torch.float32)
    d_cache = torch.zeros(slots, HV, ring, V, device=dev, dtype=dtype)
    k_cache = torch.zeros(slots, H, ring, K, device=dev, dtype=dtype)
    g_cache = torch.zeros(slots, HV, ring, device=dev, dtype=torch.float32)
    return ckpt, d_cache, k_cache, g_cache


def test_replayssm_spec_window_matches_sequential():
    H, HV, K, V = 2, 4, 64, 64
    Tmax = 4
    buffer_len = 6
    L = buffer_len + Tmax
    ring = 1 << (L - 1).bit_length()
    torch.manual_seed(1)
    dev = "cuda"
    x, a, b, A_log, dt_bias = _make_inputs(Tmax, H, HV, K, V, seed=2)
    S0 = torch.randn(HV, K, V, device=dev, dtype=torch.float32) * 0.05
    oracle, _ = _seq_oracle(x, a, b, A_log, dt_bias, S0, H, HV, K, V, Tmax)
    ckpt, d_cache, k_cache, g_cache = _setup_pool(H, HV, K, V, ring)
    ckpt[1] = S0.transpose(-1, -2)
    out = torch.empty(Tmax, HV, V, device=dev, dtype=x.dtype)
    sbi = torch.tensor([1], device=dev, dtype=torch.int32)
    wp = torch.zeros(1, device=dev, dtype=torch.int32)
    cb = torch.zeros(1, device=dev, dtype=torch.int32)
    fl = torch.zeros(1, device=dev, dtype=torch.int8)
    gdn_replayssm_spec_decode(
        x, a, b, A_log, dt_bias, ckpt, d_cache, k_cache, g_cache, out,
        Tmax, sbi, wp, cb, fl, L, Tmax, scale=K**-0.5,
    )
    torch.testing.assert_close(out.float(), oracle.float(), atol=6e-2, rtol=6e-2)
    # Non-flush verification leaves the checkpoint untouched.
    torch.testing.assert_close(ckpt[1], S0.transpose(-1, -2), atol=0, rtol=0)


def test_replayssm_rollback_tracks_sequential_decode():
    H, HV, K, V = 2, 4, 64, 64
    Tmax = 4
    buffer_len = 6
    L = buffer_len + Tmax
    ring = 1 << (L - 1).bit_length()
    dev = "cuda"
    torch.manual_seed(3)
    A_log = torch.randn(HV, device=dev, dtype=torch.float32) * 0.05
    dt_bias = torch.randn(HV, device=dev, dtype=torch.float32) * 0.05
    S0 = torch.randn(HV, K, V, device=dev, dtype=torch.float32) * 0.05
    state = S0.unsqueeze(0).clone()
    ckpt, d_cache, k_cache, g_cache = _setup_pool(H, HV, K, V, ring)
    ckpt[1] = S0.transpose(-1, -2)
    sbi = torch.tensor([1], device=dev, dtype=torch.int32)
    wp, cb = 0, 0
    fl = int(2 * Tmax > L)
    gen = torch.Generator().manual_seed(5)
    for _ in range(16):
        x, a, b, _, _ = _make_inputs(Tmax, H, HV, K, V, seed=int(torch.randint(0, 10000, (1,), generator=gen)))
        wp_t = torch.tensor([wp], device=dev, dtype=torch.int32)
        cb_t = torch.tensor([cb], device=dev, dtype=torch.int32)
        fl_t = torch.tensor([fl], device=dev, dtype=torch.int8)
        out = torch.empty(Tmax, HV, V, device=dev, dtype=x.dtype)
        gdn_replayssm_spec_decode(
            x, a, b, A_log, dt_bias, ckpt, d_cache, k_cache, g_cache, out,
            Tmax, sbi, wp_t, cb_t, fl_t, L, Tmax, scale=K**-0.5,
        )
        k = int(torch.randint(1, Tmax + 1, (1,), generator=gen).item())
        ref, state = _seq_oracle(
            x[:k], a[:k], b[:k], A_log, dt_bias, state[0], H, HV, K, V, k
        )
        torch.testing.assert_close(out[:k].float(), ref.float(), atol=1e-1, rtol=1e-1)
        if k > 0 and fl:
            cb = (cb + wp) & (ring - 1)
            wp = k
        else:
            wp += k
        fl = int(wp + 2 * Tmax > L)


def test_replayssm_layer_prefill_decode_matches_legacy():
    from zipage.models.qwen3_5 import Qwen3_5GatedDeltaNet, ReplayStateManager
    from zipage.utils.context import reset_context, set_context

    torch.manual_seed(7)
    cfg = SimpleNamespace(
        hidden_size=64,
        linear_num_value_heads=4,
        linear_num_key_heads=2,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
    )
    legacy = Qwen3_5GatedDeltaNet(cfg, 0).cuda().to(torch.bfloat16)
    replay = copy.deepcopy(legacy)
    mgr = ReplayStateManager(max_active=2, max_spec_len=4, buffer_len=8)
    replay.configure_replayssm(mgr)
    rid = 101
    pre = torch.randn(5, 64, device="cuda", dtype=torch.bfloat16) * 0.5
    out_ref = legacy._linear_attn_prefill_seq(pre, rid)
    out_rep = replay._linear_attn_prefill_seq(pre, rid)
    torch.testing.assert_close(out_rep, out_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        replay._replay_checkpoint[mgr.slot(rid)],
        legacy._states[rid]["recurrent"].transpose(-1, -2),
        atol=1e-3,
        rtol=1e-3,
    )
    # Decode several steps; the replay layer must track the legacy layer.
    for _ in range(7):
        dec = torch.randn(1, 64, device="cuda", dtype=torch.bfloat16) * 0.5
        ref = legacy._linear_attn_decode(dec, [rid])
        slot, wp, cb, fl = mgr.cursor(rid)
        idx = torch.tensor([slot], device="cuda", dtype=torch.int32)
        wp_t = torch.tensor([wp], device="cuda", dtype=torch.int32)
        cb_t = torch.tensor([cb], device="cuda", dtype=torch.int32)
        fl_t = torch.tensor([fl], device="cuda", dtype=torch.int8)
        set_context(
            False,
            replay_indices=idx,
            replay_write_pos=wp_t,
            replay_cache_base=cb_t,
            replay_is_flush=fl_t,
        )
        try:
            got = replay._linear_attn_decode(dec, [rid])
        finally:
            reset_context()
        mgr.commit(rid, 1)
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
