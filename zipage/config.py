import os
from dataclasses import dataclass, field
import torch
from transformers import AutoConfig


@dataclass
class CompressionConfig:
    score_window_tokens: int = 16
    use_global_score: bool = True
    decay_factor: float = 0.5
    max_norm: bool = False
    use_redundancy: bool = False
    # Default redundancy score is the threshold-free DSA linear cosine sum.
    # The legacy lightning kernel remains available explicitly.
    linear_redundancy: bool = True
    lightning_redundancy: bool = False
    # 0=global candidate cosine sum; >0=local sum per contiguous block
    # (must divide block_size).  Maps to DSA selection_block=redundancy_block_size.
    redundancy_block_size: int = 0
    redundancy_lambda: float = 0.2
    redundancy_temperature: float = 0.4
    enable_pooling: bool = False
    continues_pooling: bool = False
    pooling_size: int = 5
    use_attention_sink: bool = False
    sink_len: int = 4
    layer_stride: int = 8
    profile_compression: bool = False

    def __post_init__(self):
        if int(self.layer_stride) <= 0:
            raise ValueError("layer_stride must be positive")


_LEGACY_COMPRESSION_KWARGS = {
    "score_window_tokens": "score_window_tokens",
    "query_cache_len": "score_window_tokens",
    "use_global_score": "use_global_score",
    "decay_factor": "decay_factor",
    "max_norm": "max_norm",
    "use_redudancy": "use_redundancy",
    "use_redundancy": "use_redundancy",
    "lightning_redudancy": "lightning_redundancy",
    "lightning_redundancy": "lightning_redundancy",
    "linear_redudancy": "linear_redundancy",
    "linear_redundancy": "linear_redundancy",
    "redundancy_block_size": "redundancy_block_size",
    "redudancy_lambda": "redundancy_lambda",
    "redundancy_lambda": "redundancy_lambda",
    "redudancy_temperature": "redundancy_temperature",
    "redundancy_temperature": "redundancy_temperature",
    "enable_pooling": "enable_pooling",
    "continues_pooling": "continues_pooling",
    "pooling_size": "pooling_size",
    "use_attention_sink": "use_attention_sink",
    "sink_len": "sink_len",
    "layer_stride": "layer_stride",
    "profile_compression": "profile_compression",
}
_ENGINE_ONLY_KWARGS = {"enable_log", "log_interval", "port"}


def normalize_engine_kwargs(kwargs: dict, config_fields: set[str]) -> dict:
    """Validate LLMEngine kwargs and map legacy flat compression options."""
    values = dict(kwargs)
    legacy = {}
    for legacy_key, field_name in _LEGACY_COMPRESSION_KWARGS.items():
        if legacy_key in values:
            legacy[field_name] = values.pop(legacy_key)
    compression_arg = values.pop("compression", None)
    if compression_arg is not None and legacy:
        raise TypeError(
            "pass either compression=CompressionConfig(...) or legacy "
            "flat compression options, not both"
        )
    if compression_arg is not None:
        if isinstance(compression_arg, CompressionConfig):
            values["compression"] = compression_arg
        elif isinstance(compression_arg, dict):
            values["compression"] = CompressionConfig(**compression_arg)
        else:
            raise TypeError("compression must be a CompressionConfig")
    elif legacy:
        values["compression"] = CompressionConfig(**legacy)
    unknown = sorted(
        set(values) - set(config_fields) - _ENGINE_ONLY_KWARGS
    )
    if unknown:
        raise TypeError(
            "unexpected configuration argument(s): " + ", ".join(unknown)
        )
    return {
        key: value
        for key, value in values.items()
        if key in config_fields
    }


def dynamic_kv_page_limit(
    num_tokens: int,
    dynamic_ratio: float,
    block_size: int,
    min_cache_pages: int,
    max_cache_pages: int,
) -> int:
    """Clamp the dynamic per-request KV budget to configured bounds."""
    dynamic_pages = int(num_tokens * dynamic_ratio) // int(block_size)
    lower = max(1, int(min_cache_pages))
    upper = max(lower, int(max_cache_pages))
    return max(lower, min(upper, dynamic_pages))


def planning_dynamic_pages(
    configured_max: int,
    available_bytes: int,
    block_bytes: int,
    linear_state_bytes: int,
) -> int:
    """Clamp the planning upper bound before computing concurrency.

    Explicit max_cache_pages values above physical capacity must not make
    allocation planning reserve more pages than can ever be allocated.
    """
    if int(configured_max) <= 0:
        return 0
    max_fit = max(
        1,
        (int(available_bytes) - int(linear_state_bytes))
        // max(1, int(block_bytes)),
    )
    return min(int(configured_max), max_fit)


def score_cache_extra_blocks(config) -> int:
    """Extra request-local score slots for shared prefix KV blocks.

    Hybrid models use copied state snapshots and do not share KV blocks, so
    they need no score sidecar slots.  For full-attention models bound the
    sidecar by the KV cache size; if the sidecar is exhausted the block
    manager simply stops sharing more blocks, which is always safe.
    """
    if getattr(config, "is_hybrid", False):
        return 0
    if not getattr(config, "enable_prefix_cache", False):
        return 0
    num_blocks = int(getattr(config, "num_kvcache_blocks", 0) or 0)
    if num_blocks <= 0:
        return 0
    max_seqs = int(getattr(config, "max_num_seqs", 0) or 0)
    max_blocks = int(
        getattr(config, "max_cache_blocks_per_seq", 0) or 0
    )
    return min(num_blocks, max(0, max_seqs * max_blocks))


def validate_forced_score_budget(config) -> None:
    """Forced-retention tokens must fit in the minimum compressed budget."""
    if config.dynamic_cache_ratio > 0:
        min_pages = int(config.min_cache_pages)
    else:
        min_pages = int(config.max_cache_blocks_per_seq) + 1
    capacity = max(0, min_pages - 1) * int(config.kvcache_block_size)
    compression = config.compression
    sink_tokens = (
        int(compression.sink_len)
        if compression.use_attention_sink
        else 0
    )
    forced = sink_tokens + int(compression.score_window_tokens)
    if forced > capacity:
        raise ValueError(
            "forced retention exceeds compression capacity: "
            f"sink={sink_tokens}, window={compression.score_window_tokens}, "
            f"capacity={capacity}"
        )


@dataclass
class Config:
    model: str
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    max_num_batched_tokens: int = 8192
    max_num_seqs: int = 512
    cache_aware_waiting: bool = True
    cache_aware_window: int = 8
    priority_preemption_threshold: int = 0
    max_preemptions_per_request: int = 0
    enable_mixed_chunk: bool = False
    fp8_weights: bool = False
    max_concurrency:int = -1
    max_compress_blocks:int = 600
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = True
    hf_config: AutoConfig | None = None
    eos: int = -1
    pad: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    # compress config
    max_cache_blocks_per_seq: int = 19
    # Dynamic KV budget: total page limit = max(min_cache_pages,
    # floor(num_tokens * dynamic_cache_ratio / kvcache_block_size)).
    # Set dynamic_cache_ratio=0 to use the fixed max_cache_blocks_per_seq+1 pages.
    dynamic_cache_ratio: float = 0.0
    min_cache_pages: int = 0
    # Hard upper bound for dynamic per-request KV pages. 0 uses physical
    # capacity; larger values are still clamped to physical capacity.
    max_cache_pages: int = 0
    # engine config
    enable_async_compress: bool = False
    enable_prefix_cache: bool = False
    # Full-attention models: cache compressed prefix states as opaque snapshots.
    enable_compressed_prefix_cache: bool = False
    # CPU memory budget for offloaded hybrid prefix snapshots, and GPU budget
    # for temporary GPU clones while snapshots are being copied out.
    prefix_cache_cpu_mb: int = 2048
    prefix_cache_gpu_mb: int = 512
    prefix_index_prompts: int = 32
    prefix_index_window: int = 32768
    repetition_penalty: float = 1.0
    # Speculative decoding (draft model or n-gram lookup verification).
    # 0 disables speculative decoding; when draft_model is set and this is 0
    # it defaults to 4.
    speculative_tokens: int = 0
    speculative_max_batch: int = 4
    speculative_adaptive: bool = True
    speculative_stochastic: bool = True
    speculative_draft_vocab: int = 16384
    # Number of recent context tokens scanned to populate the dynamic part of
    # the candidate draft vocabulary. Larger windows let rare (e.g. CJK)
    # tokens that appeared earlier in the prompt stay draftable.
    speculative_draft_window: int = 4096
    # Optionally reserve part of the static candidate vocabulary for CJK
    # tokens (they have high token ids in Qwen vocabularies and are not
    # covered by a plain token-id prefix).
    speculative_draft_cjk: int = 8192
    draft_model: str | None = None
    draft_max_context: int = 4096
    use_mtp: bool = True
    # ReplaySSM: GDN state as checkpoint + bounded ring of recent SSM inputs.
    use_replayssm: bool = True
    replayssm_buffer_len: int = 16

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        hf_config = AutoConfig.from_pretrained(self.model)
        # Multimodal wrappers (Qwen3.5, MiniCPM-V-4.7) keep the language
        # decoder under text_config; Zipage runs the text backbone here.
        text_config = getattr(hf_config, "text_config", None)
        if text_config is not None:
            if getattr(text_config, "dtype", None) is None:
                dtype = getattr(hf_config, "dtype", None) or torch.bfloat16
                if isinstance(dtype, str):
                    dtype = getattr(torch, dtype)
                text_config.dtype = dtype
            if isinstance(text_config.dtype, str):
                text_config.dtype = getattr(torch, text_config.dtype)
            for attr in ("eos_token_id", "pad_token_id", "bos_token_id"):
                if getattr(text_config, attr, None) is None and getattr(
                    hf_config, attr, None
                ) is not None:
                    setattr(text_config, attr, getattr(hf_config, attr))
            hf_config = text_config
        else:
            dtype = getattr(hf_config, "dtype", None)
            if isinstance(dtype, str):
                dtype = getattr(torch, dtype)
            hf_config.dtype = dtype or torch.bfloat16
        self.hf_config = hf_config
        layer_types = getattr(hf_config, "layer_types", None) or []
        self.is_hybrid = "linear_attention" in layer_types
        if self.is_hybrid:
            if self.tensor_parallel_size > 1:
                raise ValueError(
                    "hybrid linear/full attention models currently require "
                    "tensor_parallel_size=1"
                )
            if self.enable_prefix_cache:
                print(
                    "[zipage] state prefix cache enabled: caching "
                    "shared block-aligned prefix states across sessions"
                )
        model_max_len = int(
            getattr(self.hf_config, "max_position_embeddings", 0) or 0
        )
        if model_max_len <= 0:
            model_max_len = 32768
        if self.max_model_len is None or int(self.max_model_len) <= 0:
            self.max_model_len = model_max_len
        else:
            self.max_model_len = min(int(self.max_model_len), model_max_len)
        assert self.max_model_len >= 1
        assert self.max_num_batched_tokens >= 1
        assert self.max_cache_blocks_per_seq >= 1
        assert 0.0 <= self.dynamic_cache_ratio <= 1.0
        assert 1 <= self.compression.score_window_tokens <= self.kvcache_block_size
        assert self.compression.redundancy_temperature > 0
        if int(self.compression.layer_stride) <= 0:
            raise ValueError("layer_stride must be positive")
        assert self.compression.pooling_size >= 1
        assert 0.0 <= self.compression.redundancy_lambda <= 1.0
        assert self.compression.sink_len >= 0
        if self.draft_model is not None:
            assert os.path.isdir(self.draft_model), (
                f"draft_model directory not found: {self.draft_model}"
            )
            if self.speculative_tokens == 0:
                self.speculative_tokens = 4
        assert 0 <= self.speculative_tokens <= 16
        if self.speculative_tokens == 1:
            raise ValueError(
                "speculative_tokens must be 0 or between 2 and 16"
            )
        assert self.draft_max_context >= 1
        assert 1 <= self.speculative_max_batch <= 8
        assert 0 <= self.speculative_draft_vocab
        assert 1 <= self.replayssm_buffer_len <= 64
        if self.min_cache_pages <= 0:
            self.min_cache_pages = self.max_cache_blocks_per_seq + 1
        assert self.min_cache_pages >= 2
        assert self.max_cache_pages >= 0
        if self.max_cache_pages > 0:
            assert self.max_cache_pages >= self.min_cache_pages
        assert self.compression.pooling_size % 2 == 1
        validate_forced_score_budget(self)
