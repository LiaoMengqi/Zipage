"""GatedDeltaNet multi-token verify kernel with per-step state snapshots.

Used by speculative decoding on hybrid linear-attention models.  It mirrors
FLA's ``fused_recurrent_gated_delta_rule`` recurrence for a single sequence
(``B == 1``) but additionally writes the recurrent state after every token
into ``hs`` so the caller can restore the state for an accepted prefix length
without re-running the layer.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from fla.ops.utils.op import exp

try:
    from fla.ops.utils.softplus import softplus as _softplus
except ImportError:  # pragma: no cover - older flash-linear-attention

    @triton.jit
    def _softplus(x):
        return tl.where(x < 20.0, tl.log(1.0 + tl.exp(x)), x)


def _use_triton(x: torch.Tensor) -> bool:
    return x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit(do_not_specialize=["T"])
def _gdn_verify_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    A_log_ptr,
    dt_bias_ptr,
    o_ptr,
    hs_ptr,
    h0_ptr,
    T,
    q_st_t,
    q_st_h,
    k_st_t,
    k_st_h,
    v_st_t,
    v_st_h,
    g_st_t,
    g_st_h,
    beta_st_t,
    beta_st_h,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SCALE: tl.constexpr,
    USE_INITIAL: tl.constexpr,
):
    NV = tl.cdiv(V, BV)
    pid = tl.program_id(0).to(tl.int64)
    i_v = pid % NV
    i_hv = (pid // NV) % HV
    i_h = i_hv // (HV // H)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    if USE_INITIAL:
        p_h0 = h0_ptr + i_hv * K * V + o_k[:, None] * V + o_v[None, :]
        b_h += tl.load(p_h0, mask=mask_h, other=0.0).to(tl.float32)

    p_q = q_ptr + i_h * q_st_h + o_k
    p_k = k_ptr + i_h * k_st_h + o_k
    p_v = v_ptr + i_hv * v_st_h + o_v
    p_g = g_ptr + i_hv * g_st_h
    p_beta = beta_ptr + i_hv * beta_st_h
    p_o = o_ptr + i_hv * V + o_v
    a_val = tl.load(A_log_ptr + i_hv).to(tl.float32)
    dt_val = tl.load(dt_bias_ptr + i_hv).to(tl.float32)

    for t in range(0, T):
        b_q = tl.load(p_q, mask=mask_k, other=0.0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0.0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0.0).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q = b_q * SCALE
        b_beta = tl.load(p_beta).to(tl.float32)
        b_beta = tl.sigmoid(b_beta)
        b_g = tl.load(p_g).to(tl.float32)
        b_g = -exp(a_val) * _softplus(b_g + dt_val)
        b_h *= exp(b_g)

        b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
        b_h += b_k[:, None] * b_v[None, :]
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        p_hs = hs_ptr + (t * HV + i_hv) * K * V + o_k[:, None] * V + o_v[None, :]
        tl.store(p_hs, b_h.to(p_hs.dtype.element_ty), mask=mask_h)

        p_q += q_st_t
        p_k += k_st_t
        p_v += v_st_t
        p_g += g_st_t
        p_beta += beta_st_t
        p_o += HV * V


def gdn_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor | None,
    hs_out: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run GatedDeltaNet recurrence for T tokens, storing state snapshots.

    Inputs use the same layout as FLA's fused recurrent GDN:
    q/k ``[1, T, H, K]``, v ``[1, T, HV, V]``, g/beta ``[1, T, HV]``.
    ``hs_out`` has shape ``[T, HV, K, V]`` fp32 and receives the state after
    each token.  The initial state is read-only.
    """
    assert q.shape[0] == 1 and q.shape[1] == k.shape[1] == v.shape[1]
    # The kernel supports arbitrary token/head strides as long as the
    # feature dimension is contiguous; fall back to contiguous copies for
    # unusual layouts.
    q = q if q.stride(-1) == 1 else q.contiguous()
    k = k if k.stride(-1) == 1 else k.contiguous()
    v = v if v.stride(-1) == 1 else v.contiguous()
    g = g if g.stride(-1) == 1 else g.contiguous()
    beta = beta if beta.stride(-1) == 1 else beta.contiguous()
    if initial_state is not None:
        initial_state = initial_state.contiguous()
    if out is not None and not out.is_contiguous():
        raise ValueError("gdn_verify out must be contiguous")
    hs_out = hs_out if hs_out.is_contiguous() else hs_out.contiguous()
    T = q.shape[1]
    H, K = q.shape[2], q.shape[3]
    HV, V = v.shape[2], v.shape[3]
    if out is None:
        out = torch.empty_like(v)
    if not _use_triton(q):
        # CPU / interpreter fallback using the naive recurrence.
        h = (
            initial_state[0].float()
            if initial_state is not None
            else torch.zeros((HV, K, V), dtype=torch.float32, device=q.device)
        )
        a = torch.exp(A_log.float())
        for t in range(T):
            qt = q[0, t].float()
            kt = k[0, t].float()
            vt = v[0, t].float()
            qt = qt / torch.sqrt((qt * qt).sum(-1, keepdim=True) + 1e-6)
            kt = kt / torch.sqrt((kt * kt).sum(-1, keepdim=True) + 1e-6)
            qt = qt * (K ** -0.5)
            beta_t = torch.sigmoid(beta[0, t].float())
            g_t = g[0, t].float() + dt_bias.float()
            g_t = -a * torch.nn.functional.softplus(g_t)
            h = h * torch.exp(g_t)[:, None, None]
            vpred = torch.einsum("hkv,hk->hv", h, kt)
            resid = beta_t[:, None] * (vt - vpred)
            h = h + kt[:, :, None] * resid[:, None, :]
            # GVA: map v-head to k-head
            rep = HV // H
            qh = qt.repeat_interleave(rep, dim=0)
            o_t = torch.einsum("hkv,hk->hv", h, qh)
            out[0, t] = o_t.to(out.dtype)
            hs_out[t] = h
        return out
    BK = triton.next_power_of_2(K)
    BV = 8
    NV = triton.cdiv(V, BV)
    grid = (NV * HV,)
    _gdn_verify_kernel[grid](
        q,
        k,
        v,
        g,
        beta,
        A_log,
        dt_bias,
        out,
        hs_out,
        initial_state if initial_state is not None else hs_out,
        T,
        q.stride(1),
        q.stride(2),
        k.stride(1),
        k.stride(2),
        v.stride(1),
        v.stride(2),
        g.stride(1),
        g.stride(2),
        beta.stride(1),
        beta.stride(2),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        SCALE=K ** -0.5,
        USE_INITIAL=initial_state is not None,
        num_warps=1,
        num_stages=3,
    )
    return out
