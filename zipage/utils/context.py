from dataclasses import dataclass
import torch


@dataclass
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    seq_ids: list[int] | None = None
    is_spec_verify: bool = False
    verify_buffers: object | None = None
    # Forward-time attention score accumulation metadata (prefill path).
    score_block_tables: torch.Tensor | None = None
    score_kv_block_tables: torch.Tensor | None = None
    score_row_q: torch.Tensor | None = None
    score_row_batch: torch.Tensor | None = None
    score_row_slots: torch.Tensor | None = None
    # Spec-verify query capture buffer.
    q_capture: torch.Tensor | None = None
    # ReplaySSM per-row metadata (uniform window T, state slots, ring cursors).
    replay_indices: torch.Tensor | None = None
    replay_write_pos: torch.Tensor | None = None
    replay_cache_base: torch.Tensor | None = None
    replay_is_flush: torch.Tensor | None = None
    # Host copy of prefill cumulative lengths cached once per forward batch;
    # avoids a GPU->CPU sync in every GDN layer.
    cu_seqlens_q_list: list[int] | None = None


_CONTEXT = Context()


def get_context():
    return _CONTEXT


def set_context(
    is_prefill,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_seqlen_q=0,
    max_seqlen_k=0,
    slot_mapping=None,
    context_lens=None,
    block_tables=None,
    seq_ids=None,
    is_spec_verify=False,
    verify_buffers=None,
    score_block_tables=None,
    score_kv_block_tables=None,
    score_row_q=None,
    score_row_batch=None,
    score_row_slots=None,
    q_capture=None,
    replay_indices=None,
    replay_write_pos=None,
    replay_cache_base=None,
    replay_is_flush=None,
    cu_seqlens_q_list=None,
):
    global _CONTEXT
    _CONTEXT = Context(
        is_prefill,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        slot_mapping,
        context_lens,
        block_tables,
        seq_ids,
        is_spec_verify,
        verify_buffers,
        score_block_tables,
        score_kv_block_tables,
        score_row_q,
        score_row_batch,
        score_row_slots,
        q_capture,
        replay_indices,
        replay_write_pos,
        replay_cache_base,
        replay_is_flush,
        cu_seqlens_q_list,
    )


def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
