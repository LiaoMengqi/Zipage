import math
import pickle
import random
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory
import threading

from time import perf_counter
from collections import defaultdict, OrderedDict


from zipage.layers.sampler import Sampler
from zipage.layers.linear import local_kv_head_count
from zipage.config import (
    Config,
    dynamic_kv_page_limit,
    planning_dynamic_pages,
    score_cache_extra_blocks,
)
from zipage.engine.sequence import Sequence
from zipage.engine.memory_manager import MemoryManager, tensor_nbytes
from zipage.models import AutoModelForCausalLM
from zipage.utils.context import set_context, get_context, reset_context
from zipage.utils.loader import load_model

from zipage.kernel.compress_kv import compress_kv
from zipage.kernel.compress_score import compress_score
from zipage.kernel.attn_score_cache import (
    attn_score_decode_step,
    attn_score_rows_apply,
    read_attn_scores,
)
from zipage.kernel.spec_sample import spec_verify_sample
from zipage.kernel.raw_redudancy_score import raw_redudancy_score
from zipage.kernel.lightning_redudancy_score import lightning_redudancy_score
from zipage.kernel.linear_redudancy_score import linear_redudancy_score
from zipage.kernel.global_score import global_score
from zipage.kernel.window_mask import window_mask
from zipage.kernel.utils import topk_mask
import torch.nn.functional as F


class _NoopCudaEvent:
    def record(self, *args, **kwargs):
        pass

    def elapsed_time(self, *args, **kwargs):
        return 0.0


class ModelRunner:
    draft_runner = None
    mtp_runner = None
    spec_max_batch = 1
    _verify_slot_ids = None
    _state_refs_cache = None
    _real_linear_order_cache = None
    _commit_src_cache = None
    _slot_commit_dst_cache = None
    _slot_commit_src_cache = None
    _slot_synced_rids = None
    _replay_manager = None
    _replay_modules = []
    _spec_surv = None
    _spec_last_k = 0
    _spec_steps = 0
    _spec_ws = None
    _spec_rng = None
    _in_warmup = False
    _last_prefill_meta = None
    _last_decode_meta = None

    def __init__(
        self,
        config: Config,
        rank: int,
        event: Event | list[Event],
        compress_event: Event | list[Event],
        compress_done_event: Event | list[Event],
        port: int = 2333,
    ):
        self.config = config
        hf_config = config.hf_config
        layer_types = getattr(hf_config, "layer_types", None) or []
        self.is_hybrid = "linear_attention" in layer_types
        self.num_kv_layers = (
            sum(1 for t in layer_types if t != "linear_attention")
            if layer_types else hf_config.num_hidden_layers
        )
        self.block_size = config.kvcache_block_size
        self.max_blocks_per_seq = config.max_cache_blocks_per_seq + 1
        self.dynamic_cache_ratio = config.dynamic_cache_ratio
        self.min_cache_pages = config.min_cache_pages
        self.enforce_eager = config.enforce_eager
        self.graphs = {}
        self.graph_vars = None
        self.graph_bs = []
        self.graph_pool = None
        self.graph_slot_ids = []
        self._graph_state_modules = []
        self.graph_max_bs = 0
        self._graph_host = None
        self._verify_graphs = {}
        self._verify_vars = None
        self._verify_buffers = None
        self._verify_host = None
        self._verify_slot_ids = None
        self.spec_max_batch = 1
        self._linear_state_modules = []
        self._replay_manager = None
        self._replay_modules = []
        self.draft_runner = None
        self.mtp_runner = None
        self._in_warmup = False
        self._last_prefill_meta = None
        self._last_decode_meta = None
        self._state_refs_cache = {}
        self._real_linear_order_cache = {}
        self._commit_src_cache = {}
        self._slot_commit_dst_cache = {}
        self._slot_commit_src_cache = {}
        self._slot_synced_rids = None
        # CPU snapshots of prefix states (KV, scores, and optional GDN/MTP
        # state) at a common block-aligned prefix boundary, keyed by a hash.
        self.memory_manager = MemoryManager(
            cpu_budget_bytes=int(
                getattr(config, "prefix_cache_cpu_mb", 2048)
            )
            * 1024
            * 1024,
            gpu_transient_budget_bytes=int(
                getattr(config, "prefix_cache_gpu_mb", 512)
            )
            * 1024
            * 1024,
        )
        self._state_prefix_lock = threading.Lock()
        self._state_prefix_pending: set[bytes] = set()
        self._prefix_capture_threads: set[threading.Thread] = set()
        self._prefix_cache_epoch = 0
        self._hybrid_gdn_modules = None
        self._spec_surv = None
        self._spec_last_k = 0
        self._spec_steps = 0
        self._spec_ws = None
        self._spec_rng = random.Random(20261217)
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        ipc_id = getattr(config, "tp_ipc_id", None) or str(port)
        self.shm_name = f"zipage_{ipc_id}"
        self.compress_shm_name = f"zipage_compress_{ipc_id}"
        max_pages = max(
            int(self.max_blocks_per_seq),
            int(self.min_cache_pages),
            (
                int(config.max_model_len * self.dynamic_cache_ratio)
                // self.block_size
                if self.dynamic_cache_ratio > 0
                else 0
            ),
        )
        self.shm_size = max(
            8 * 1024 * 1024,
            1024 * 1024
            + int(config.max_num_batched_tokens) * 32
            + int(config.max_num_seqs) * (max_pages * 64 + 2048),
        )
        self.event = event
        self.compress_event = compress_event
        self.compress_done_event = compress_done_event

        compression = getattr(config, "compression", None)
        if compression is None:
            from zipage.config import CompressionConfig

            compression = CompressionConfig()
        self.score_window_tokens = compression.score_window_tokens

        self.use_global_score = compression.use_global_score
        self.max_norm = compression.max_norm
        self.decay_factor = compression.decay_factor
        self.score_cache = None

        self.use_redundancy = compression.use_redundancy
        self.linear_redundancy = getattr(
            compression, "linear_redundancy", False
        )
        self.lightning_redundancy = compression.lightning_redundancy
        self.redundancy_lambda = compression.redundancy_lambda
        self.redundancy_temperature = compression.redundancy_temperature

        self.enable_pooling = compression.enable_pooling
        self.continues_pooling = compression.continues_pooling

        self.use_attention_sink = compression.use_attention_sink
        self.sink_len = compression.sink_len
        self.layer_stride = compression.layer_stride

        self.pooling_size = compression.pooling_size
        self.profile_compression = compression.profile_compression

        min_pages = (
            self.min_cache_pages
            if self.dynamic_cache_ratio > 0
            else self.max_blocks_per_seq
        )
        assert self.sink_len < self.block_size * (min_pages - 1)

        dist.init_process_group(
            "nccl", f"tcp://localhost:{port}", world_size=self.world_size, rank=rank
        )
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        t_start = perf_counter()
        print("[zipage] building model ...", flush=True)
        self.model = AutoModelForCausalLM(hf_config)
        t_build = perf_counter()
        print(
            f"[zipage] model built in {t_build - t_start:.1f}s, "
            f"loading weights from {config.model} ...",
            flush=True,
        )
        load_model(self.model, config.model)
        t_load = perf_counter()
        print(
            f"[zipage] weights loaded in {t_load - t_build:.1f}s",
            flush=True,
        )
        if getattr(config, "fp8_weights", False):
            if hf_config.model_type not in ("qwen3_5_text", "qwen3_5"):
                raise ValueError(
                    "fp8_weights is currently only supported for Qwen3.5 models"
                )
            print("[zipage] converting Qwen3.5 linears to FP8 ...", flush=True)
            from zipage.models.qwen3_5 import convert_qwen35_model_to_fp8

            t_fp8_start = perf_counter()
            convert_qwen35_model_to_fp8(self.model)
            torch.cuda.empty_cache()
            print(
                f"[zipage] FP8 conversion done in "
                f"{perf_counter() - t_fp8_start:.1f}s",
                flush=True,
            )
        if getattr(config, "speculative_tokens", 0) >= 2:
            if getattr(config, "draft_model", None) is not None:
                from zipage.engine.spec_draft import DraftRunner

                try:
                    self.draft_runner = DraftRunner(config.draft_model, config)
                except Exception as exc:
                    print(
                        f"[zipage] failed to load draft model "
                        f"{config.draft_model}: {exc}; disabling speculative decoding",
                        flush=True,
                    )
                    self.draft_runner = None
                    self._disable_speculation()
            elif (
                getattr(config, "use_mtp", True)
                and hf_config.model_type in ("qwen3_5_text", "qwen3_5")
            ):
                from zipage.engine.spec_mtp import MtpRunner

                try:
                    self.mtp_runner = MtpRunner(
                        config.model, config, self.model
                    )
                except Exception as exc:
                    print(
                        f"[zipage] failed to initialize built-in MTP head "
                        f"({exc}); falling back to other draft sources",
                        flush=True,
                    )
                    self.mtp_runner = None
                    torch.cuda.empty_cache()
        if getattr(config, "use_replayssm", True):
            self._configure_replayssm()
        self.sampler = Sampler(config.repetition_penalty)
        self.compress_stream = torch.cuda.Stream()
        self.run_stream = torch.cuda.Stream()
        print("[zipage] warming up ...", flush=True)
        t_warmup_start = perf_counter()
        self.warmup_model()
        t_warmup = perf_counter()
        print(
            f"[zipage] warmup done in {t_warmup - t_warmup_start:.1f}s, "
            f"allocating KV cache ...",
            flush=True,
        )
        self.allocate_kv_cache(
            self.score_window_tokens,
            self.max_blocks_per_seq,
        )
        self.warmup_kernel_jit()
        t_kv = perf_counter()
        print(
            f"[zipage] KV cache allocated in {t_kv - t_warmup:.1f}s "
            f"(total startup {t_kv - t_start:.1f}s)",
            flush=True,
        )
        if not self.enforce_eager:
            self.capture_cudagraph()
        if getattr(config, "speculative_tokens", 0) >= 2:
            try:
                self.capture_spec_verify_graphs()
            except Exception as exc:
                print(
                    f"[zipage] speculative decoding disabled "
                    f"(verify graph setup failed: {exc})",
                    flush=True,
                )
                self._disable_speculation()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        self.time_record = defaultdict(int)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(
                    name=self.shm_name, create=True, size=self.shm_size
                )
                self.compress_shm = SharedMemory(
                    name=self.compress_shm_name,
                    create=True,
                    size=self.shm_size,
                )
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name=self.shm_name)
                self.compress_shm = SharedMemory(name=self.compress_shm_name)
                self.loop()

    def exit(self):
        # Let background D2H snapshots finish before tearing down GPU state.
        for thread in list(
            getattr(self, "_prefix_capture_threads", ()) or ()
        ):
            if thread is not threading.current_thread():
                thread.join()
        if self.world_size > 1:
            self.shm.close()
            self.compress_shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
                self.compress_shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def _disable_speculation(self):
        """Drop all speculative resources and switch speculation off."""
        self.config.speculative_tokens = 0
        self.draft_runner = None
        self.mtp_runner = None
        self._verify_graphs = {}
        self._verify_vars = None
        self._verify_buffers = None
        self._verify_host = None
        self._verify_slot_ids = None
        self._slot_synced_rids = None
        self._spec_ws = None
        self._spec_surv = None
        self._spec_last_k = 0
        self._spec_steps = 0
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    def run_loop(self):
        torch.cuda.set_device(self.rank)
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def compress_loop(self):
        torch.cuda.set_device(self.rank)
        while True:
            method_name, args = self.read_shm(True)
            if method_name == "exit":
                self.compress_done_event.set()
                break
            self.call("compress", *args)
            self.compress_done_event.set()

    def loop(self):
        run_thread = threading.Thread(target=self.run_loop)
        compress_thread = threading.Thread(target=self.compress_loop)
        run_thread.start()
        compress_thread.start()
        compress_thread.join()
        run_thread.join()

    def read_shm(self, is_compress: bool = False):
        assert self.world_size > 1 and self.rank > 0
        if not is_compress:
            self.event.wait()
            n = int.from_bytes(self.shm.buf[0:4], "little")
            method_name, *args = pickle.loads(self.shm.buf[4 : n + 4])
            self.event.clear()
        else:
            self.compress_event.wait()
            n = int.from_bytes(self.compress_shm.buf[0:4], "little")
            method_name, *args = pickle.loads(self.compress_shm.buf[4 : n + 4])
            self.compress_event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        required = n + 4

        def write_payload(shm):
            if required > len(shm.buf):
                raise RuntimeError(
                    f"TP shared-memory message requires {required} bytes, "
                    f"exceeds capacity {len(shm.buf)}"
                )
            shm.buf[0:4] = n.to_bytes(4, "little")
            shm.buf[4 : n + 4] = data

        if method_name == "run":
            write_payload(self.shm)
            for event in self.event:
                event.set()
        elif method_name == "compress":
            write_payload(self.compress_shm)
            for event in self.compress_event:
                event.set()
        else:
            # exit
            write_payload(self.compress_shm)
            for event in self.compress_event:
                event.set()
            for event in self.compress_done_event:
                event.wait()
                event.clear()
            write_payload(self.shm)
            for event in self.event:
                event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        res = method(*args)

        if self.world_size > 1 and self.rank == 0 and method_name == "compress":
            for event in self.compress_done_event:
                event.wait()
                event.clear()
        return res

    def _configure_replayssm(self):
        """Enable ReplaySSM checkpoint+ring state on GDN linear-attention layers."""
        from zipage.models.qwen3_5 import ReplayStateManager

        config = self.config
        modules = [
            module
            for module in self.model.modules()
            if hasattr(module, "configure_replayssm")
        ]
        if not modules:
            return
        spec_tokens = int(getattr(config, "speculative_tokens", 0) or 0)
        max_spec_len = spec_tokens + 1 if spec_tokens >= 2 else 1
        buffer_len = int(getattr(config, "replayssm_buffer_len", 16))
        flush_threshold = buffer_len + max_spec_len
        ring_len = 1 << (flush_threshold - 1).bit_length()
        dtype = config.hf_config.dtype
        per_slot_bytes = 0
        for module in modules:
            per_slot_bytes += (
                module.num_v_heads
                * module.head_k_dim
                * module.head_v_dim
                * 4
            )
            per_slot_bytes += ring_len * (
                module.num_v_heads * module.head_v_dim
                + module.num_k_heads * module.head_k_dim
            ) * dtype.itemsize
            per_slot_bytes += module.num_v_heads * ring_len * 4
        free = int(torch.cuda.mem_get_info()[0])
        max_by_mem = max(1, int(free * 0.25) // max(per_slot_bytes, 1))
        requested = max(1, int(config.max_num_seqs))
        max_active = min(requested, max_by_mem)
        if max_active < requested:
            print(
                f"[zipage] ReplaySSM state pool capped at {max_active} active "
                f"requests (requested max_num_seqs={requested}); reducing "
                f"max_num_seqs to {max_active}",
                flush=True,
            )
            config.max_num_seqs = max_active
        manager = ReplayStateManager(max_active, max_spec_len, buffer_len)
        self._replay_manager = manager
        self._replay_modules = modules
        for module in modules:
            module.configure_replayssm(manager)
        print(
            f"[zipage] ReplaySSM enabled: {len(modules)} GDN layers, "
            f"{manager.total_slots - 1} slots, buffer_len={buffer_len}, "
            f"max_spec_len={max_spec_len}, ring={ring_len} "
            f"(~{per_slot_bytes * manager.total_slots / 2**20:.0f} MiB)",
            flush=True,
        )

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = (
            self.config.max_num_batched_tokens,
            self.config.max_model_len,
        )
        warmup_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = max(
            1,
            min(max_num_batched_tokens // warmup_len, self.config.max_num_seqs),
        )
        seqs = [Sequence([0] * warmup_len) for _ in range(num_seqs)]
        self._in_warmup = True
        try:
            self.run(seqs, True)
        finally:
            self._in_warmup = False
            self._last_prefill_meta = None
            self._last_decode_meta = None
        if self.is_hybrid:
            self.free_request_states([seq.request_id for seq in seqs])
        torch.cuda.empty_cache()

    def allocate_kv_cache(self, score_window_tokens=16, max_block_perseq=8):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = local_kv_head_count(
            hf_config.num_key_value_heads, self.world_size
        )

        assert hf_config.num_attention_heads % self.world_size == 0
        num_q_heads = hf_config.num_attention_heads // self.world_size
        num_kv_layers = self.num_kv_layers
        head_dim = getattr(hf_config, "head_dim", None) or (
            hf_config.hidden_size // hf_config.num_attention_heads
        )

        # Per KV token bytes: K + V (+ optional global score cache) plus the
        # fp32 forward-time attention score accumulator.
        slot_bytes = (
            (2 * head_dim + self.use_global_score)
            * hf_config.dtype.itemsize
            + 4
        )
        block_bytes = (
            num_kv_layers * self.block_size * num_kv_heads * slot_bytes
        )
        linear_state_bytes = 0
        if self.is_hybrid:
            layer_types = getattr(hf_config, "layer_types", None) or []
            n_lin = sum(1 for t in layer_types if t == "linear_attention")
            key_dim = hf_config.linear_num_key_heads * hf_config.linear_key_head_dim
            value_dim = hf_config.linear_num_value_heads * hf_config.linear_value_head_dim
            conv_dim = key_dim * 2 + value_dim
            conv_state_bytes = (
                conv_dim
                * max(hf_config.linear_conv_kernel_dim - 1, 0)
                * hf_config.dtype.itemsize
            )
            rec_state_bytes = (
                hf_config.linear_num_value_heads
                * hf_config.linear_key_head_dim
                * hf_config.linear_value_head_dim
                * 4
            )
            if self._replay_modules:
                state_bytes = conv_state_bytes
            else:
                state_bytes = rec_state_bytes + conv_state_bytes
            linear_state_bytes = n_lin * state_bytes
        available_bytes = int(
            total * config.gpu_memory_utilization - used - peak + current
        )
        kv_pages_per_seq = max(self.max_blocks_per_seq, self.min_cache_pages)
        if self.dynamic_cache_ratio > 0:
            kv_pages_per_seq = max(kv_pages_per_seq, self.min_cache_pages)
            configured_max = int(
                getattr(config, "max_cache_pages", 0) or 0
            )
            if configured_max > 0:
                kv_pages_per_seq = max(
                    kv_pages_per_seq,
                    planning_dynamic_pages(
                        configured_max,
                        available_bytes,
                        block_bytes,
                        linear_state_bytes,
                    ),
                )
        max_concurrency = available_bytes // (
            block_bytes * kv_pages_per_seq + linear_state_bytes
        )
        config.max_concurrency = min(config.max_num_seqs, max_concurrency)

        if self.world_size > 1:
            dist.barrier()
            local_max_conc = torch.tensor(
                [config.max_concurrency], dtype=torch.int32, device="cuda"
            )
            dist.all_reduce(local_max_conc, op=dist.ReduceOp.MIN)
            config.max_concurrency = int(local_max_conc.item())

        config.num_kvcache_blocks = (
            available_bytes - config.max_concurrency * linear_state_bytes
        ) // block_bytes

        if self.world_size > 1:
            dist.barrier()
            local_num_kvcache_blocks = torch.tensor(
                [config.num_kvcache_blocks], dtype=torch.int32, device="cuda"
            )
            dist.all_reduce(local_num_kvcache_blocks, op=dist.ReduceOp.MIN)
            config.num_kvcache_blocks = int(local_num_kvcache_blocks.item())

        if config.max_concurrency <= 0:
            raise RuntimeError(
                "Not enough GPU memory for KV cache after model weights and "
                "warmup peak: "
                f"available={available_bytes / 2**30:.2f} GiB, "
                f"per_request="
                f"{(block_bytes * kv_pages_per_seq + linear_state_bytes) / 2**20:.1f} MiB "
                f"(kv+score={block_bytes * kv_pages_per_seq / 2**20:.1f} MiB x "
                f"{kv_pages_per_seq} pages, "
                f"linear_state={linear_state_bytes / 2**20:.1f} MiB). "
                "Try reducing --max-num-batched-tokens (e.g. 4096/8192), "
                "--max-model-len, or --kv-budget."
            )
        if config.num_kvcache_blocks <= 0:
            raise RuntimeError(
                f"Not enough GPU memory for any KV cache page: "
                f"available={available_bytes / 2**30:.2f} GiB, "
                f"reserved={config.max_concurrency * linear_state_bytes / 2**30:.2f} GiB, "
                f"block_bytes={block_bytes / 2**20:.1f} MiB."
            )

        # Request-local score slots are only needed for shared KV prefix
        # blocks.  Reserve their memory before choosing the KV block count so
        # allocation never overcommits the GPU budget.
        score_block_bytes = self._score_block_bytes(
            num_kv_layers,
            self.block_size,
            num_kv_heads,
            self.use_global_score,
            hf_config.dtype,
        )
        extra_score_blocks = score_cache_extra_blocks(config)
        if extra_score_blocks:
            extra = min(config.num_kvcache_blocks, extra_score_blocks)
            reserve_blocks = (
                extra * score_block_bytes + block_bytes - 1
            ) // block_bytes
            config.num_kvcache_blocks = max(
                0, config.num_kvcache_blocks - reserve_blocks
            )
            extra = min(
                config.num_kvcache_blocks, extra_score_blocks
            )
        else:
            extra = 0
        # Extra score pages consumed KV-block budget above.  Recompute the
        # number of complete per-request budgets that now fit and keep the
        # scheduler's admission limit consistent with the final allocation.
        if config.num_kvcache_blocks > 0:
            effective_pages = min(
                kv_pages_per_seq, config.num_kvcache_blocks
            )
            config.max_concurrency = min(
                config.max_concurrency,
                max(1, config.num_kvcache_blocks // effective_pages),
            )
        else:
            config.max_concurrency = 0
        if config.max_concurrency < 1:
            raise RuntimeError(
                "Insufficient KV capacity after score reservation: "
                f"num_kvcache_blocks={config.num_kvcache_blocks}, "
                f"kv_pages_per_seq={kv_pages_per_seq}."
            )
        config.num_score_blocks = config.num_kvcache_blocks + extra
        self.num_score_blocks = config.num_score_blocks

        self.kv_cache = torch.empty(
            2,
            num_kv_layers,
            config.num_kvcache_blocks,
            self.block_size,
            num_kv_heads,
            head_dim,
            dtype=hf_config.dtype,
            device="cuda",
        )
        self.attn_score_cache = torch.zeros(
            (
                num_kv_layers,
                config.num_score_blocks,
                self.block_size,
                num_kv_heads,
            ),
            dtype=torch.float32,
            device="cuda",
        )
        if self.use_global_score:
            self.score_cache = torch.empty(
                num_kv_layers,
                config.num_score_blocks,
                self.block_size,
                num_kv_heads,
            )

        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                if hasattr(module, "score_cache"):
                    module.score_cache = self.attn_score_cache[layer_id]
                    module._kv_layer_idx = layer_id
                    module.score_block_size = self.block_size
                    module.score_tail_start = (
                        self.block_size - self.score_window_tokens
                    )
                layer_id += 1

    @torch.inference_mode()
    def warmup_kernel_jit(self):
        """Pre-compile Triton kernels used by attention scoring and
        compression so the first request does not pay JIT latency."""
        t0 = perf_counter()
        hf = self.config.hf_config
        dtype = hf.dtype
        device = "cuda"
        BS = self.block_size
        QCL = self.score_window_tokens
        tail = BS - QCL
        num_q_heads = hf.num_attention_heads // self.world_size
        num_kv_heads = local_kv_head_count(
            hf.num_key_value_heads, self.world_size
        )
        head_dim = getattr(hf, "head_dim", None) or (
            hf.hidden_size // hf.num_attention_heads
        )
        q_apply = torch.randn(QCL, num_q_heads, head_dim, device=device, dtype=dtype)
        q_dec = q_apply[:1].contiguous()
        k_dummy = torch.randn(2, BS, num_kv_heads, head_dim, device=device, dtype=dtype)
        v_dummy = torch.empty_like(k_dummy)
        score_dummy = torch.zeros(2, BS, num_kv_heads, device=device, dtype=torch.float32)
        row_q = torch.zeros(1, device=device, dtype=torch.int32)
        row_batch = torch.zeros(1, device=device, dtype=torch.int32)
        row_slots = torch.tensor([tail], device=device, dtype=torch.int32)
        scale = float(head_dim) ** -0.5
        # Two block-table stride classes (divisible / non-divisible by 16).
        for width in (9, 16):
            bt = torch.zeros((1, width), device=device, dtype=torch.int32)
            attn_score_rows_apply(
                q_apply,
                k_dummy,
                score_dummy,
                bt,
                bt,
                row_q,
                row_batch,
                row_slots,
                scale,
                BS,
                tail,
            )
            cl = torch.tensor([tail + 1], device=device, dtype=torch.int32)
            sm = torch.zeros(1, device=device, dtype=torch.int32)
            attn_score_decode_step(
                q_dec,
                k_dummy,
                score_dummy,
                cl,
                bt,
                bt,
                sm,
                scale,
                BS,
                tail,
            )
            read_attn_scores(score_dummy.unsqueeze(0), bt, QCL, dtype)
        if self.use_redundancy:
            k_comp = k_dummy.unsqueeze(0)
            v_comp = v_dummy.unsqueeze(0)
            target = torch.zeros((1, 1), device=device, dtype=torch.int32)
            for width in (9, 16):
                bt = torch.zeros((1, width), device=device, dtype=torch.int32)
                flag = torch.zeros(
                    (1, 1, num_kv_heads, width, BS), device=device, dtype=torch.bool
                )
                scores = torch.zeros(
                    (1, 1, num_kv_heads, width, BS), device=device, dtype=dtype
                )
                window_mask(scores, bt, QCL)
                # Warm the torch ops of the top-k mask stage (both keep/drop
                # paths and first-call CUDA op module loads).
                scores = scores.masked_fill(
                    (bt == -1).unsqueeze(1).unsqueeze(-1).unsqueeze(0),
                    -float("inf"),
                )
                flat_scores = scores.view(1, 1, num_kv_heads, -1)
                topk_mask(flat_scores, BS)
                topk_mask(flat_scores, BS * (width - 1))
                if self.lightning_redundancy:
                    lightning_redudancy_score(
                        k_comp, bt, temperature=self.redundancy_temperature
                    )
                elif getattr(self, "linear_redundancy", False):
                    linear_redudancy_score(
                        k_comp, bt, temperature=self.redundancy_temperature,
                    )
                else:
                    raw_redudancy_score(
                        k_comp, bt, temperature=self.redundancy_temperature
                    )
                compress_kv(k_comp, v_comp, flag, bt, target)
                if self.use_global_score:
                    sc = torch.zeros(
                        (1, 2, BS, num_kv_heads), device=device, dtype=dtype
                    )
                    global_score(
                        scores,
                        sc,
                        bt,
                        torch.zeros(1, device=device, dtype=torch.bool),
                        self.decay_factor,
                    )
                    compress_score(sc, flag, bt, target)
        torch.cuda.synchronize()
        dt = perf_counter() - t0
        if dt > 0.05:
            print(f"[zipage] pre-compiled attention/compression kernels in {dt:.1f}s", flush=True)

    def free_request_states(self, request_ids):
        if not request_ids:
            return
        if self._state_refs_cache is not None:
            for rid in request_ids:
                self._state_refs_cache.pop(rid, None)
        if self._real_linear_order_cache is not None:
            for rid in request_ids:
                self._real_linear_order_cache.pop(rid, None)
        if self._slot_synced_rids is not None:
            for rid in request_ids:
                for i, s in enumerate(self._slot_synced_rids):
                    if s == rid:
                        self._slot_synced_rids[i] = None
        if self._commit_src_cache is not None:
            # Commit source refs are indexed by (verify slot, accepted length),
            # so their size is bounded by B*(K+1) and is independent of
            # request churn / permutations.
            pass
        if hasattr(self.model, "model") and hasattr(
            self.model.model, "clear_request_states"
        ):
            self.model.model.clear_request_states(request_ids)
        if self.mtp_runner is not None:
            self.mtp_runner.free_requests(request_ids)
        if self._replay_manager is not None:
            for rid in request_ids:
                self._replay_manager.release(rid)

    @torch.inference_mode()
    def reset_state(self) -> None:
        """Clear all per-request state, pages, caches and offloaded snapshots."""
        torch.cuda.synchronize()
        gdn_modules = [m for m in self.model.modules() if hasattr(m, "snapshot_gdn_state")]
        rids = set()
        for module in gdn_modules:
            rids.update(getattr(module, "_states", {}).keys())
        if rids and hasattr(self.model, "model") and hasattr(
            self.model.model, "clear_request_states"
        ):
            self.model.model.clear_request_states(list(rids))
        if self._replay_manager is not None:
            self._replay_manager.reset()
        if self.mtp_runner is not None:
            self.mtp_runner.reset()
        if self.draft_runner is not None and hasattr(self.draft_runner, "reset"):
            try:
                self.draft_runner.reset()
            except Exception:
                pass
        if hasattr(self, "attn_score_cache") and self.attn_score_cache.numel():
            self.attn_score_cache.zero_()
        if self.score_cache is not None and self.score_cache.numel():
            self.score_cache.zero_()
        self._state_refs_cache.clear()
        self._real_linear_order_cache.clear()
        self._commit_src_cache.clear()
        self._slot_commit_dst_cache.clear()
        self._slot_commit_src_cache.clear()
        if self._slot_synced_rids is not None:
            self._slot_synced_rids[:] = [None] * len(self._slot_synced_rids)
        self._last_prefill_meta = None
        self._last_decode_meta = None
        self._spec_surv = None
        self._spec_last_k = 0
        self._spec_steps = 0
        with self._state_prefix_lock:
            self._prefix_cache_epoch += 1
            self._state_prefix_pending.clear()
            # Keep epoch invalidation and the CPU cache clear atomic with
            # respect to the snapshot writer's check-and-put section.
            self.memory_manager.clear_cpu()
        self.time_record = defaultdict(int)
        torch.cuda.synchronize()

    # ------------------------------------------------------------------
    # Block-hash prefix state snapshot cache
    # ------------------------------------------------------------------
    def lookup_state_prefix(self, block_hashes, budget=None):
        """Return the longest cached snapshot matching a block-hash chain.

        ``block_hashes`` contains the chain hashes of full blocks in logical
        order, so checking them from the end finds the longest cached,
        block-aligned prefix without re-hashing prompt tokens or scanning
        unrelated cache entries.
        """
        for block_hash in reversed(list(block_hashes)):
            key = (
                (block_hash, int(budget))
                if budget is not None
                else block_hash
            )
            entry = self.memory_manager.get(key)
            if entry is not None:
                return entry
        return None

    def _gdn_state_modules(self):
        if self._hybrid_gdn_modules is None:
            self._hybrid_gdn_modules = [
                module
                for module in self.model.modules()
                if hasattr(module, "snapshot_gdn_state")
            ]
        return self._hybrid_gdn_modules

    @torch.inference_mode()
    def capture_state_prefix(self, seq, prefix_len: int, key=None) -> bool:
        """Snapshot the hybrid state after prefilling ``prefix_len`` tokens.

        Large KV/score page tensors are cloned on GPU and copied to CPU by a
        background thread, so the request that creates the snapshot does not
        block on the D2H transfer.  GDN/MTP per-request state is small and is
        snapshotted synchronously before the next prefill step can modify it.
        """
        if prefix_len <= 0:
            return False
        if prefix_len > len(seq.token_ids):
            return False
        if not self.is_hybrid and not getattr(seq, "compressed", False):
            return False
        if key is None:
            from zipage.engine.block_manager import BlockManager

            if prefix_len % self.block_size != 0:
                return False
            key = -1
            for start in range(0, prefix_len, self.block_size):
                block = list(
                    seq.token_ids[start : start + self.block_size]
                )
                key = BlockManager.compute_hash(block, key)
            # Direct callers get the same budget-qualified key as the
            # coordinator so snapshots never cross dynamic-budget regimes.
            key = (key, int(self.max_pages_for(seq)))
        with self._state_prefix_lock:
            if self.memory_manager.contains(key) or key in self._state_prefix_pending:
                return True
            self._state_prefix_pending.add(key)
            epoch = self._prefix_cache_epoch
        n_pages = (int(seq.kv_len) + self.block_size - 1) // self.block_size
        if n_pages <= 0 or n_pages > len(seq.block_table):
            with self._state_prefix_lock:
                if epoch == self._prefix_cache_epoch:
                    self._state_prefix_pending.discard(key)
            return False
        pages = list(seq.block_table[:n_pages])
        score_table = getattr(seq, "score_block_table", None)
        if not score_table:
            score_table = seq.block_table
        score_pages = list(score_table[:n_pages])
        def page_bytes(tensor, count):
            return (
                int(tensor.shape[0])
                * int(count)
                * math.prod(int(v) for v in tensor.shape[2:])
                * int(tensor.element_size())
            )

        staging_bytes = (
            page_bytes(self.kv_cache[0], n_pages)
            + page_bytes(self.kv_cache[1], n_pages)
            + page_bytes(self.attn_score_cache, n_pages)
        )
        if self.score_cache is not None:
            staging_bytes += page_bytes(self.score_cache, n_pages)
        reserved_bytes = 0
        try:
            # Reserve before any advanced-indexing clone allocates staging
            # tensors; a failed reservation owns no GPU memory.
            if not self.memory_manager.reserve_gpu(staging_bytes):
                raise RuntimeError(
                    "GPU transient budget exhausted for prefix snapshot"
                )
            reserved_bytes = staging_bytes
            torch.cuda.synchronize()
            k = self.kv_cache[0][:, pages].detach()
            v = self.kv_cache[1][:, pages].detach()
            scores = self.attn_score_cache[:, score_pages].detach()
            global_scores = None
            if self.score_cache is not None:
                global_scores = self.score_cache[:, score_pages].detach()
            gdn = {}
            for module in self._gdn_state_modules():
                snap = module.snapshot_gdn_state(seq.request_id)
                if snap is None:
                    raise RuntimeError("missing GDN state for prefix snapshot")
                gdn[module.layer_idx] = snap
            mtp = None
            if self.mtp_runner is not None:
                mtp = self.mtp_runner.snapshot_prefix_state(seq.request_id)
            entry = {
                "key": key,
                "prefix_len": int(prefix_len),
                "kv_len": int(seq.kv_len),
                "compressed": bool(seq.compressed),
                "history_pages": int(
                    getattr(seq, "history_pages", 0) or 0
                ),
                "k": k,
                "v": v,
                "scores": scores,
                "global_scores": global_scores,
                "gdn": gdn,
                "mtp": mtp,
            }
            thread = threading.Thread(
                target=self._finish_state_prefix_capture,
                args=(key, entry, reserved_bytes, epoch),
                name="zipage-prefix-cache",
                daemon=True,
            )
            with self._state_prefix_lock:
                self._prefix_capture_threads.add(thread)
            try:
                thread.start()
            except Exception:
                with self._state_prefix_lock:
                    self._prefix_capture_threads.discard(thread)
                raise
            return True
        except Exception as exc:
            if reserved_bytes:
                self.memory_manager.release_gpu(reserved_bytes)
            with self._state_prefix_lock:
                if epoch == self._prefix_cache_epoch:
                    self._state_prefix_pending.discard(key)
                threads = getattr(self, "_prefix_capture_threads", None)
                if threads is not None:
                    threads.discard(threading.current_thread())
            print(
                f"[zipage] state prefix cache capture failed: {exc}",
                flush=True,
            )
            return False

    def _finish_state_prefix_capture(
        self, key, entry, staging_bytes=0, epoch=0
    ) -> None:
        """Background D2H copy for a GPU-cloned hybrid prefix snapshot."""
        try:
            for name in ("k", "v", "scores", "global_scores"):
                value = entry.get(name)
                if value is not None:
                    entry[name] = value.to("cpu", copy=True)
            nbytes = tensor_nbytes(entry)
            accepted = False
            with self._state_prefix_lock:
                # Check and publish under the same lock as reset_state(), so
                # an old-epoch entry can never be inserted after cache clear.
                if epoch == self._prefix_cache_epoch:
                    accepted = self.memory_manager.put(key, entry, nbytes)
                    rejected = not accepted and epoch == self._prefix_cache_epoch
                else:
                    rejected = False
            if rejected:
                print(
                    "[zipage] state prefix cache entry rejected: "
                    f"{nbytes / 2**20:.1f} MiB exceeds CPU budget",
                    flush=True,
                )
        except Exception as exc:
            print(
                f"[zipage] state prefix cache D2H copy failed: {exc}",
                flush=True,
            )
        finally:
            if staging_bytes:
                self.memory_manager.release_gpu(staging_bytes)
            with self._state_prefix_lock:
                if epoch == self._prefix_cache_epoch:
                    self._state_prefix_pending.discard(key)
                threads = getattr(self, "_prefix_capture_threads", None)
                if threads is not None:
                    threads.discard(threading.current_thread())

    @torch.inference_mode()
    def restore_state_prefix(self, seq, entry) -> bool:
        """Restore a cached hybrid prefix into a freshly allocated sequence."""
        k = entry["k"]
        n_pages = int(k.shape[1])
        if n_pages > len(seq.block_table):
            return False
        pages = list(seq.block_table[:n_pages])
        score_table = getattr(seq, "score_block_table", None)
        if not score_table:
            score_table = seq.block_table
        score_pages = list(score_table[:n_pages])
        try:
            torch.cuda.synchronize()
            for i, (page, score_page) in enumerate(zip(pages, score_pages)):
                self.kv_cache[0][:, page].copy_(k[:, i])
                self.kv_cache[1][:, page].copy_(entry["v"][:, i])
                self.attn_score_cache[:, score_page].copy_(entry["scores"][:, i])
                if (
                    entry.get("global_scores") is not None
                    and self.score_cache is not None
                ):
                    self.score_cache[:, score_page].copy_(
                        entry["global_scores"][:, i]
                    )
            gdn = entry.get("gdn") or {}
            for module in self._gdn_state_modules():
                snap = gdn.get(module.layer_idx)
                if snap is None:
                    return False
                module.restore_gdn_state(seq.request_id, snap)
            mtp_snap = entry.get("mtp")
            if self.mtp_runner is not None and mtp_snap is not None:
                if not self.mtp_runner.restore_prefix_state(
                    seq.request_id, mtp_snap
                ):
                    self.mtp_runner.free_requests([seq.request_id])
            seq.history_pages = min(
                int(entry.get("history_pages", 0) or 0),
                n_pages,
            )
            torch.cuda.synchronize()
            return True
        except Exception as exc:
            print(
                f"[zipage] state prefix cache restore failed: {exc}",
                flush=True,
            )
            return False

    def max_pages_for(self, seq: Sequence) -> int:
        if self.dynamic_cache_ratio > 0:
            configured_max = int(
                getattr(self.config, "max_cache_pages", 0) or 0
            )
            physical_max = int(
                getattr(self.config, "num_kvcache_blocks", 0) or 0
            )
            if configured_max <= 0:
                upper = physical_max or self.max_blocks_per_seq
            elif physical_max > 0:
                upper = min(configured_max, physical_max)
            else:
                upper = configured_max
            return dynamic_kv_page_limit(
                seq.num_tokens,
                self.dynamic_cache_ratio,
                self.block_size,
                self.min_cache_pages,
                upper,
            )
        return self.max_blocks_per_seq

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [
            seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs
        ]
        block_tables = torch.tensor(
            block_tables, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        return block_tables

    def prepare_score_block_tables(self, seqs: list[Sequence]):
        raw_tables = []
        for seq in seqs:
            table = getattr(seq, "score_block_table", None)
            if not table:
                table = seq.block_table
            raw_tables.append(list(table))
        max_len = max((len(table) for table in raw_tables), default=0)
        max_len = max(max_len, 1)
        score_tables = [
            table + [-1] * (max_len - len(table)) for table in raw_tables
        ]
        return torch.tensor(
            score_tables, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        score_row_q = []
        score_row_batch = []
        score_row_slots = []
        block_tables = None
        prefill_meta = [] if (self.mtp_runner is not None and not self._in_warmup) else None
        if self.is_hybrid:
            self.free_request_states(
                [seq.request_id for seq in seqs if seq.prefill_pos == 0]
            )
        for batch_idx, seq in enumerate(seqs):
            chunk_len = seq.prefill_chunk_len
            if chunk_len <= 0:
                chunk_len = len(seq) - seq.prefill_pos
            mixed_decode = bool(getattr(seq, "_mixed_decode", False))
            if mixed_decode:
                seq._mixed_decode = False
            else:
                seq._turn_prefill_tokens = int(
                    getattr(seq, "_turn_prefill_tokens", 0) or 0
                ) + int(chunk_len)
            start_pos = seq.prefill_pos
            end_pos = start_pos + chunk_len
            kv_start = seq.kv_len
            seqlen_q = chunk_len
            seqlen_k = kv_start + chunk_len

            if mixed_decode:
                query_tokens = [seq.last_token]
            elif getattr(seq, "token_ids", None):
                query_tokens = seq.token_ids[start_pos:end_pos]
            else:
                # Worker-side Sequence only carries the current chunk tokens;
                # the absolute logical positions remain in prefill_pos/
                # prefill_chunk_len.
                query_tokens = list(getattr(seq, "input_tokens", ()))
            input_ids.extend(query_tokens)
            positions.extend(range(start_pos, end_pos))
            q_base = cu_seqlens_q[-1]
            if prefill_meta is not None:
                prefill_meta.append(
                    {
                        "seq": seq,
                        "tokens": list(query_tokens),
                        "start_pos": start_pos,
                        "row_start": q_base,
                        "row_len": seqlen_q,
                    }
                )
            # Forward-time attention-score accumulation only needs the last
            # score_window_tokens slots of the last block touched by this chunk
            # (earlier blocks' tail queries are superseded by later blocks).
            if chunk_len > 0 and seq.block_table:
                last_logical = kv_start + chunk_len - 1
                last_block_idx = last_logical // self.block_size
                qcache_start = (
                    last_block_idx * self.block_size
                    + self.block_size
                    - self.score_window_tokens
                )
                start_logical = max(kv_start, qcache_start)
                end_logical = kv_start + chunk_len
                for logical in range(start_logical, end_logical):
                    score_row_q.append(q_base + logical - kv_start)
                    score_row_batch.append(batch_idx)
                    score_row_slots.append(logical)
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)

            if seq.block_table:  # skip for warmup (no allocated KV cache)
                logical = kv_start
                logical_end = kv_start + chunk_len
                while logical < logical_end:
                    block_idx = logical // self.block_size
                    slot = logical % self.block_size
                    take = min(self.block_size - slot, logical_end - logical)
                    phys_start = (
                        seq.block_table[block_idx] * self.block_size + slot
                    )
                    slot_mapping.extend(range(phys_start, phys_start + take))
                    logical += take
            seq.prefill_pos = end_pos
            seq.kv_len = seqlen_k
            seq.num_cached_tokens = seq.kv_len
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:  # cached prefix / earlier chunk
            block_tables = self.prepare_block_tables(seqs)
        score_block_tables = None
        score_kv_block_tables = None
        if score_row_q:
            score_kv_block_tables = (
                block_tables
                if block_tables is not None
                else self.prepare_block_tables(seqs)
            )
            score_block_tables = self.prepare_score_block_tables(seqs)
            score_row_q = torch.tensor(
                score_row_q, dtype=torch.int32, pin_memory=True
            ).cuda(non_blocking=True)
            score_row_batch = torch.tensor(
                score_row_batch, dtype=torch.int32, pin_memory=True
            ).cuda(non_blocking=True)
            score_row_slots = torch.tensor(
                score_row_slots, dtype=torch.int32, pin_memory=True
            ).cuda(non_blocking=True)
        else:
            score_row_q = score_row_batch = score_row_slots = None
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        cu_seqlens_q_host = list(cu_seqlens_q)
        cu_seqlens_q = torch.tensor(
            cu_seqlens_q, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(
            cu_seqlens_k, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        slot_mapping = torch.tensor(
            slot_mapping, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        self._last_prefill_meta = prefill_meta
        if self._slot_synced_rids is not None:
            self._slot_synced_rids[:] = [None] * len(self._slot_synced_rids)
        set_context(
            True,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            slot_mapping,
            context_lens=None,
            block_tables=block_tables,
            seq_ids=[seq.request_id for seq in seqs],
            score_block_tables=score_block_tables,
            score_kv_block_tables=score_kv_block_tables,
            score_row_q=score_row_q,
            score_row_batch=score_row_batch,
            score_row_slots=score_row_slots,
            cu_seqlens_q_list=cu_seqlens_q_host,
        )
        return input_ids, positions

    @staticmethod
    def _history_score_block_table(seq):
        score_table = getattr(seq, "score_block_table", None)
        if not score_table:
            score_table = seq.block_table
        history_pages = max(
            0, int(getattr(seq, "history_pages", 0) or 0)
        )
        history_pages = min(
            history_pages, max(0, len(score_table) - 1)
        )
        return [
            bid if i < history_pages else -bid - 2
            for i, bid in enumerate(score_table)
        ]

    def _dynamic_decay_table(self):
        """Optional per-layer/per-KV sigmoid decay from model parameters.

        Zipage falls back to the scalar ``decay_factor`` for any layer that
        does not expose a compatible ``attn_decay_logit``.
        """
        if not self.use_global_score:
            return None
        modules = [
            m for m in self.model.modules()
            if hasattr(m, "k_cache") and hasattr(m, "v_cache")
        ]
        if not modules:
            return None
        any_dynamic = False
        rows = []
        for module in modules[: self.num_kv_layers]:
            hkv = getattr(module, "num_kv_heads", None)
            if hkv is None:
                hkv = (getattr(self.config.hf_config, "num_key_value_heads", None)
                       or getattr(self.config.hf_config, "num_attention_heads"))
            hkv = int(hkv)
            fallback = torch.full(
                (hkv,), float(self.decay_factor),
                device=next(module.parameters()).device,
                dtype=torch.float32,
            ) if any(p.requires_grad for p in module.parameters()) else torch.full(
                (hkv,), float(self.decay_factor), device="cuda",
                dtype=torch.float32,
            )
            logit = getattr(module, "attn_decay_logit", None)
            if logit is not None:
                alpha = torch.sigmoid(logit.detach().float().reshape(-1))
                if alpha.numel() == 1:
                    alpha = alpha.expand(hkv)
                if alpha.numel() == hkv:
                    fallback = alpha.to(device=fallback.device)
                    any_dynamic = True
            rows.append(fallback)
        if not any_dynamic:
            return None
        return torch.stack(rows, 0)

    def _compress_group(
        self, seqs: list[Sequence], max_pages: int, record
    ):
        if not seqs:
            return []
        # prepare
        max_len_block_table = 0
        block_tables = []
        score_block_tables = []
        compressed = []
        target_block_tables = []
        for seq in seqs:
            max_len_block_table = max(max_len_block_table, len(seq.block_table))
            # < 0 and !=-1 means the last block
            block_tables.append(seq.block_table[:-1] + [-seq.block_table[-1] - 2])
            score_block_tables.append(
                self._history_score_block_table(seq)
            )
            compressed.append(seq.compressed)
            target_block_tables.append(seq.new_block_table)
        max_len_target_table = max(len(t) for t in target_block_tables)
        assert max_len_target_table >= max_pages

        times = []
        decay_table = self._dynamic_decay_table()
        compressed = torch.tensor(
            compressed, dtype=torch.bool, pin_memory=True
        ).cuda(non_blocking=True)
        for i in range(len(target_block_tables)):
            target_block_tables[i] = target_block_tables[i] + [-1] * (
                max_len_target_table - len(target_block_tables[i])
            )
        target_block_tables = torch.tensor(
            target_block_tables, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        for i in range(len(block_tables)):
            block_tables[i] = block_tables[i] + [-1] * (
                max_len_block_table - len(block_tables[i])
            )
            score_block_tables[i] = score_block_tables[i] + [-1] * (
                max_len_block_table - len(score_block_tables[i])
            )
        block_tables = torch.tensor(
            block_tables, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        score_block_tables = torch.tensor(
            score_block_tables, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        # self.compress_stream.synchronize()

        for layer_id in range(0, self.num_kv_layers, self.layer_stride):
            k_cache = self.kv_cache[0, layer_id : layer_id + self.layer_stride]
            v_cache = self.kv_cache[1, layer_id : layer_id + self.layer_stride]
            score_cache = self.attn_score_cache[
                layer_id : layer_id + self.layer_stride
            ]

            # attention score (accumulated during forward passes)
            st, ed, name = record("attention_score")
            scores = read_attn_scores(
                score_cache,
                score_block_tables,
                self.score_window_tokens,
                k_cache.dtype,
            )
            ed.record(self.compress_stream)
            times.append((name, st, ed))

            num_layers, bsz, num_kv_heads, num_blocks, block_size = scores.shape

            # global score
            if self.use_global_score:
                st, ed, name = record("global_score")
                if self.max_norm:
                    scores = scores.view(num_layers, bsz, num_kv_heads, -1)
                    scores = scores.div_(scores.max(dim=-1, keepdim=True).values)
                    scores = scores.view(
                        num_layers, bsz, num_kv_heads, num_blocks, block_size
                    )
                scores = global_score(
                    scores,
                    self.score_cache[layer_id : layer_id + self.layer_stride],
                    score_block_tables,
                    compressed,
                    self.decay_factor,
                    decay=(decay_table[layer_id:layer_id + num_layers]
                           if decay_table is not None else None),
                )
                ed.record(self.compress_stream)
                times.append((name, st, ed))

            # seqnence dimension max pooling
            scores = scores.view(num_layers * bsz, num_kv_heads, -1)
            if self.enable_pooling:
                if not self.continues_pooling and torch.all(compressed):
                    pass
                else:
                    st, ed, name = record("pooling")
                    pooledscores = F.max_pool1d(
                        scores,
                        kernel_size=self.pooling_size,
                        stride=1,
                        padding=self.pooling_size // 2,
                    )
                    if not self.continues_pooling:
                        compressed_mask = (
                            compressed.unsqueeze(0)
                            .expand(num_layers, bsz)
                            .unsqueeze(-1)
                            .unsqueeze(-1)
                        )
                        compressed_mask = compressed_mask.reshape(
                            num_layers * bsz, 1, 1
                        )

                        scores = torch.where(
                            compressed_mask,
                            scores,
                            pooledscores,
                        )
                    else:
                        scores = pooledscores
                    ed.record(self.compress_stream)
                    times.append((name, st, ed))

            scores = scores.view(
                num_layers, bsz, num_kv_heads, num_blocks, block_size
            )

            # redudancy score
            if self.use_redundancy:
                st, ed, name = record("redudancy_score")
                if self.lightning_redundancy:
                    redudancy = lightning_redudancy_score(
                        k_cache,
                        block_tables,
                        temperature=self.redundancy_temperature,
                    )
                elif getattr(self, "linear_redundancy", False):
                    redudancy = linear_redudancy_score(
                        k_cache,
                        block_tables,
                        temperature=self.redundancy_temperature,
                    )
                else:
                    redudancy = raw_redudancy_score(
                        k_cache,
                        block_tables,
                        temperature=self.redundancy_temperature,
                    )
                if self.use_global_score and self.max_norm:
                    redudancy = redudancy.view(num_layers, bsz, num_kv_heads, -1)
                    redudancy = redudancy.div_(
                        redudancy.max(dim=-1, keepdim=True).values
                    )
                    redudancy = redudancy.reshape(
                        num_layers, bsz, num_kv_heads, num_blocks, block_size
                    )
                scores.mul_(self.redundancy_lambda)
                scores.add_(redudancy, alpha=-(1 - self.redundancy_lambda))
                ed.record(self.compress_stream)
                times.append((name, st, ed))

            # attention sink
            if self.use_attention_sink:
                st, ed, name = record("attention_sink")
                scores = scores.view(num_layers, bsz, num_kv_heads, -1)
                mask = (
                    torch.arange(block_size * num_blocks, device=scores.device)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    < self.sink_len
                )
                scores = scores.masked_fill_(mask, float("inf"))
                ed.record(self.compress_stream)
                times.append((name, st, ed))

            scores = scores.view(
                num_layers, bsz, num_kv_heads, num_blocks, block_size
            )

            # window mask
            st, ed, name = record("window_mask")
            scores = window_mask(scores, block_tables, self.score_window_tokens)
            ed.record(self.compress_stream)
            times.append((name, st, ed))

            # top-k mask
            st, ed, name = record("topk_mask")
            mask = (block_tables == -1).unsqueeze(1).unsqueeze(-1).unsqueeze(0)
            scores = scores.masked_fill_(mask, -float("inf"))
            scores = scores.view(num_layers, bsz, num_kv_heads, -1)
            keep_flag = topk_mask(
                scores, self.block_size * (max_pages - 1)
            )
            keep_flag = keep_flag.view(
                num_layers, bsz, num_kv_heads, num_blocks, block_size
            )
            ed.record(self.compress_stream)
            times.append((name, st, ed))

            # compress kv
            st, ed, name = record("compress_kv")
            compress_kv(
                k_cache, v_cache, keep_flag, block_tables, target_block_tables
            )
            ed.record(self.compress_stream)
            times.append((name, st, ed))

            # compress global score
            if self.use_global_score:
                st, ed, name = record("compress_global_score")
                compress_score(
                    self.score_cache[layer_id : layer_id + self.layer_stride],
                    keep_flag,
                    score_block_tables,
                    target_block_tables,
                )
                ed.record(self.compress_stream)
                times.append((name, st, ed))
        return times

    def compress(self, seqs: list[Sequence]):
        def record(name):
            if not self.profile_compression:
                event = _NoopCudaEvent()
                return event, event, name
            st = torch.cuda.Event(enable_timing=True)
            ed = torch.cuda.Event(enable_timing=True)
            st.record(self.compress_stream)
            return st, ed, name

        groups: dict[int, list[Sequence]] = {}
        for seq in seqs:
            pages = seq.compress_pages or self.max_pages_for(seq)
            groups.setdefault(pages, []).append(seq)

        times = []
        # Forward-time attention-score updates run on run_stream; make sure
        # they are visible before compression reads the score cache.
        self.compress_stream.wait_stream(self.run_stream)
        with torch.cuda.stream(self.compress_stream):
            for max_pages, group in groups.items():
                times.extend(self._compress_group(group, max_pages, record))
        self.compress_stream.synchronize()
        if self.profile_compression:
            avg_time = defaultdict(list)
            for name, st, ed in times:
                t = st.elapsed_time(ed) / 1000
                avg_time[name].append(t)
                self.time_record[name + "_sum"] += t
            for name in avg_time:
                self.time_record[name] = sum(avg_time[name]) / len(avg_time[name])
        return seqs

    def prepare_decode(self, seqs: list[Sequence], fixed_query_mapping: bool = False):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for i, seq in enumerate(seqs):
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            logical = seq.kv_len
            context_lens.append(logical + 1)
            block_idx = logical // self.block_size
            slot = logical % self.block_size
            assert block_idx < len(seq.block_table)
            slot_mapping.append(seq.block_table[block_idx] * self.block_size + slot)
            seq.kv_len = logical + 1
            # prefill_pos tracks the original-token frontier whose KV/query
            # has been processed. Advance it for decode too so a persistent
            # session can suffix-prefill from the first unprocessed token
            # (including the final sampled token of the previous turn).
            seq.prefill_pos = len(seq)
            seq.num_cached_tokens = seq.kv_len
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(
            non_blocking=True
        )
        slot_mapping = torch.tensor(
            slot_mapping, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        context_lens = torch.tensor(
            context_lens, dtype=torch.int32, pin_memory=True
        ).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        score_block_tables = self.prepare_score_block_tables(seqs)
        replay_kwargs = {}
        if self._replay_manager is not None:
            rows = [self._replay_manager.cursor(seq.request_id) for seq in seqs]
            replay_kwargs = dict(
                replay_indices=torch.tensor(
                    [r[0] for r in rows], dtype=torch.int32, pin_memory=True
                ).cuda(non_blocking=True),
                replay_write_pos=torch.tensor(
                    [r[1] for r in rows], dtype=torch.int32, pin_memory=True
                ).cuda(non_blocking=True),
                replay_cache_base=torch.tensor(
                    [r[2] for r in rows], dtype=torch.int32, pin_memory=True
                ).cuda(non_blocking=True),
                replay_is_flush=torch.tensor(
                    [r[3] for r in rows], dtype=torch.int8, pin_memory=True
                ).cuda(non_blocking=True),
            )
        self._last_decode_meta = (
            [(seq.request_id, seq.last_token) for seq in seqs]
            if (self.mtp_runner is not None and not self._in_warmup)
            else None
        )
        if self._slot_synced_rids is not None:
            self._slot_synced_rids[:] = [None] * len(self._slot_synced_rids)
        set_context(
            False,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            score_block_tables=score_block_tables,
            seq_ids=[seq.request_id for seq in seqs],
            **replay_kwargs,
        )
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence], recent_token_len: int = 32):
        token_ids = None
        token_lengths = None
        if self.sampler.repetition_penalty_processor is not None:
            histories = [
                seq.last_n_completion_tokens(recent_token_len)
                for seq in seqs
            ]
            lengths = [len(history) for history in histories]
            max_len = max(lengths, default=0)
            if max_len > 0:
                padded = []
                for history, length in zip(histories, lengths):
                    if length > 0:
                        # Repeating a valid token from this row keeps the set
                        # of penalized tokens unchanged and avoids config.pad
                        # (which may be None or the EOS token).
                        fill = history[-1]
                        padded.append(history + [fill] * (max_len - length))
                    else:
                        # Empty-history rows are skipped by Sampler using the
                        # lengths tensor below.
                        padded.append([0] * max_len)
                token_ids = torch.tensor(
                    padded, dtype=torch.int64, pin_memory=True
                ).cuda(non_blocking=True)
                token_lengths = torch.tensor(
                    lengths, dtype=torch.int32, pin_memory=True
                ).cuda(non_blocking=True)
        temperatures = []
        for seq in seqs:
            temperatures.append(seq.temperature)
        temperatures = torch.tensor(
            temperatures, dtype=torch.float32, pin_memory=True
        ).cuda(non_blocking=True)
        if token_ids is not None:
            assert token_ids.shape[0] == temperatures.shape[0]
        return token_ids, temperatures, token_lengths

    def _get_state_refs(self, rid):
        refs = self._state_refs_cache.get(rid)
        if refs is None:
            conv = []
            rec = []
            device = torch.device("cuda")
            dtype = self.config.hf_config.dtype
            for module in self._graph_state_modules:
                states = getattr(module, "_states", None)
                if states is None:
                    continue
                state = states.get(rid)
                if state is None:
                    state = module._init_state(rid, device, dtype)
                conv.append(state["conv"])
                if not getattr(module, "replayssm_enabled", False) and "recurrent" in state:
                    rec.append(state["recurrent"])
            refs = (conv, rec)
        self._state_refs_cache[rid] = refs
        return refs

    def _get_real_linear_state_refs(self, rid):
        refs = self._real_linear_order_cache.get(rid)
        if refs is None:
            rec, conv = [], []
            device = torch.device("cuda")
            dtype = self.config.hf_config.dtype
            for module in self._linear_state_modules:
                state = module._states.get(rid)
                if state is None:
                    state = module._init_state(rid, device, dtype)
                if (
                    not getattr(module, "replayssm_enabled", False)
                    and "recurrent" in state
                ):
                    rec.append(state["recurrent"])
                conv.append(state["conv"])
            refs = (rec, conv)
            self._real_linear_order_cache[rid] = refs
        return refs

    def _get_verify_commit_src_refs(self, ps):
        rec_src, conv_src = [], []
        vbuf_rec = self._verify_buffers["rec"]
        vbuf_conv = self._verify_buffers["conv"]
        for i, p_i in enumerate(ps):
            key = (i, int(p_i))
            refs = self._commit_src_cache.get(key)
            if refs is None:
                rec, conv = [], []
                for module in self._linear_state_modules:
                    idx = module.layer_idx
                    if not getattr(module, "replayssm_enabled", False):
                        rec.append(vbuf_rec[idx][i][p_i - 1])
                    conv.append(vbuf_conv[idx][i][p_i - 1])
                refs = (rec, conv)
                self._commit_src_cache[key] = refs
            rec_src.extend(refs[0])
            conv_src.extend(refs[1])
        return rec_src, conv_src

    def _graph_copy_states(
        self, real_ids: list[int], slot_ids: list[int], copy_in: bool
    ):
        if not self._graph_state_modules:
            return
        if len(real_ids) == 1:
            rc, rr = self._get_state_refs(real_ids[0])
            sc, sr = self._get_state_refs(slot_ids[0])
            if not rc:
                return
            if copy_in:
                dst_c, dst_r, src_c, src_r = sc, sr, rc, rr
            else:
                dst_c, dst_r, src_c, src_r = rc, rr, sc, sr
            if dst_c[0].is_cuda:
                torch._foreach_copy_(dst_c, src_c)
                if dst_r:
                    torch._foreach_copy_(dst_r, src_r)
            else:
                for d, src in zip(dst_c, src_c):
                    d.copy_(src)
                for d, src in zip(dst_r, src_r):
                    d.copy_(src)
            return
        conv_dst, conv_src = [], []
        rec_dst, rec_src = [], []
        for rid, sid in zip(real_ids, slot_ids):
            rc, rr = self._get_state_refs(rid)
            sc, sr = self._get_state_refs(sid)
            if copy_in:
                dst_c, dst_r, src_c, src_r = sc, sr, rc, rr
            else:
                dst_c, dst_r, src_c, src_r = rc, rr, sc, sr
            conv_dst.extend(dst_c)
            conv_src.extend(src_c)
            rec_dst.extend(dst_r)
            rec_src.extend(src_r)
        if not conv_dst:
            return
        if conv_dst[0].is_cuda:
            torch._foreach_copy_(conv_dst, conv_src)
            if rec_dst:
                torch._foreach_copy_(rec_dst, rec_src)
        else:
            for d, s in zip(conv_dst, conv_src):
                d.copy_(s)
            for d, s in zip(rec_dst, rec_src):
                d.copy_(s)

    def _can_use_graph_fast(self, seqs: list[Sequence]) -> bool:
        if (
            self.enforce_eager
            or self.graph_vars is None
            or self.rank != 0
            or not seqs
            or len(seqs) > self.graph_max_bs
            or self.sampler.repetition_penalty_processor is not None
        ):
            return False
        try:
            bucket = next(x for x in self.graph_bs if x >= len(seqs))
        except StopIteration:
            return False
        if bucket not in self.graphs:
            return False
        width = self.graph_vars["block_tables"].size(1)
        for seq in seqs:
            if len(seq.block_table) > width:
                return False
            if not seq.block_table:
                return False
            block_idx = seq.kv_len // self.block_size
            if block_idx >= len(seq.block_table):
                return False
        return True

    def _ensure_graph_host(self):
        if self._graph_host is not None:
            return
        gv = self.graph_vars
        max_bs = self.graph_vars["input_ids"].size(0)
        width = gv["block_tables"].size(1)
        self._graph_host = dict(
            input_ids=torch.zeros(max_bs, dtype=torch.int64, pin_memory=True),
            positions=torch.zeros(max_bs, dtype=torch.int64, pin_memory=True),
            slot_mapping=torch.full((max_bs,), -1, dtype=torch.int32, pin_memory=True),
            context_lens=torch.ones(max_bs, dtype=torch.int32, pin_memory=True),
            block_tables=torch.zeros(
                (max_bs, width), dtype=torch.int32, pin_memory=True
            ),
            score_block_tables=torch.zeros(
                (max_bs, width), dtype=torch.int32, pin_memory=True
            ),
            temperatures=torch.zeros(max_bs, dtype=torch.float32, pin_memory=True),
            replay_indices=torch.zeros(max_bs, dtype=torch.int32, pin_memory=True),
            replay_write_pos=torch.zeros(
                max_bs, dtype=torch.int32, pin_memory=True
            ),
            replay_cache_base=torch.zeros(
                max_bs, dtype=torch.int32, pin_memory=True
            ),
            replay_is_flush=torch.zeros(max_bs, dtype=torch.int8, pin_memory=True),
        )

    @torch.inference_mode()
    def _run_decode_graph_fast(self, seqs: list[Sequence]) -> list[int]:
        bs = len(seqs)
        bucket = next(x for x in self.graph_bs if x >= bs)
        graph = self.graphs[bucket]
        gv = self.graph_vars
        self._ensure_graph_host()
        host = self._graph_host
        # Reset padded rows to harmless defaults before filling real rows.
        if bucket > bs:
            host["input_ids"][bs:bucket].zero_()
            host["positions"][bs:bucket].zero_()
            host["slot_mapping"][bs:bucket].fill_(-1)
            host["context_lens"][bs:bucket].fill_(1)
            host["block_tables"][bs:bucket].zero_()
            host["score_block_tables"][bs:bucket].zero_()
            host["temperatures"][bs:bucket].zero_()
        host["block_tables"][:bs].zero_()
        host["score_block_tables"][:bs].zero_()
        consumed_tokens = []
        for i, seq in enumerate(seqs):
            consumed_tokens.append(seq.last_token)
            logical = seq.kv_len
            block_idx = logical // self.block_size
            slot = logical % self.block_size
            host["input_ids"][i] = seq.last_token
            host["positions"][i] = len(seq) - 1
            host["slot_mapping"][i] = seq.block_table[block_idx] * self.block_size + slot
            host["context_lens"][i] = logical + 1
            row = host["block_tables"][i]
            for j, page in enumerate(seq.block_table):
                row[j] = page
            score_row = host["score_block_tables"][i]
            score_table = getattr(seq, "score_block_table", None)
            if not score_table:
                score_table = seq.block_table
            for j, score_slot in enumerate(score_table):
                score_row[j] = score_slot
            host["temperatures"][i] = seq.temperature
            seq.kv_len = logical + 1
            seq.prefill_pos = len(seq)
            seq.num_cached_tokens = seq.kv_len
        gv["input_ids"][:bucket].copy_(host["input_ids"][:bucket], non_blocking=True)
        gv["positions"][:bucket].copy_(host["positions"][:bucket], non_blocking=True)
        gv["slot_mapping"][:bucket].copy_(host["slot_mapping"][:bucket], non_blocking=True)
        gv["context_lens"][:bucket].copy_(host["context_lens"][:bucket], non_blocking=True)
        gv["block_tables"][:bucket].copy_(host["block_tables"][:bucket], non_blocking=True)
        gv["score_block_tables"][:bucket].copy_(
            host["score_block_tables"][:bucket], non_blocking=True
        )
        gv["temperatures"][:bucket].copy_(host["temperatures"][:bucket], non_blocking=True)
        mgr = self._replay_manager
        if mgr is not None:
            if bucket > bs:
                host["replay_indices"][bs:bucket].zero_()
                host["replay_write_pos"][bs:bucket].zero_()
                host["replay_cache_base"][bs:bucket].zero_()
                host["replay_is_flush"][bs:bucket].zero_()
            for i, seq in enumerate(seqs):
                slot, wp, cb, fl = mgr.cursor(seq.request_id)
                host["replay_indices"][i] = slot
                host["replay_write_pos"][i] = wp
                host["replay_cache_base"][i] = cb
                host["replay_is_flush"][i] = fl
            gv["replay_indices"][:bucket].copy_(
                host["replay_indices"][:bucket], non_blocking=True
            )
            gv["replay_write_pos"][:bucket].copy_(
                host["replay_write_pos"][:bucket], non_blocking=True
            )
            gv["replay_cache_base"][:bucket].copy_(
                host["replay_cache_base"][:bucket], non_blocking=True
            )
            gv["replay_is_flush"][:bucket].copy_(
                host["replay_is_flush"][:bucket], non_blocking=True
            )
        real_ids = [seq.request_id for seq in seqs]
        slot_ids = self.graph_slot_ids[:bs]
        # Graph fast decode reuses the same physical slots as speculative
        # verify.  Invalidate the verify-side slot ownership cache before
        # mutating those slots below.
        if self._slot_synced_rids is not None:
            self._slot_synced_rids[:] = [None] * len(self._slot_synced_rids)
        self._graph_copy_states(real_ids, slot_ids, True)
        graph.replay()
        self._graph_copy_states(real_ids, slot_ids, False)
        if mgr is not None:
            for seq in seqs:
                mgr.commit(seq.request_id, 1)
        if self.mtp_runner is not None and not self._in_warmup:
            self.mtp_runner.on_normal_decode(
                real_ids, consumed_tokens, gv["outputs"][:bs]
            )
        if "logits" in gv:
            logits = gv["logits"][:bs]
        else:
            logits = self.model.compute_logits(gv["outputs"][:bs])
        greedy = all(float(seq.temperature) <= 1e-8 for seq in seqs)
        return self.sampler(
            logits, gv["temperatures"][:bs], None, greedy=greedy
        ).tolist()

    def _run_eager(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
    ):
        hidden = self.model(input_ids, positions)
        logits = self.model.compute_logits(hidden)
        if self.mtp_runner is not None and not self._in_warmup:
            if is_prefill and self._last_prefill_meta:
                self.mtp_runner.on_prefill_hidden(
                    self._last_prefill_meta, hidden
                )
                self._last_prefill_meta = None
            elif not is_prefill and self._last_decode_meta:
                self.mtp_runner.on_normal_decode(
                    [rid for rid, _ in self._last_decode_meta],
                    [tok for _, tok in self._last_decode_meta],
                    hidden,
                )
                self._last_decode_meta = None
        return logits

    @torch.inference_mode()
    def run_model(
        self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool
    ):
        if (
            is_prefill
            or self.enforce_eager
            or self.graph_vars is None
            or input_ids.size(0) > self.graph_max_bs
        ):
            return self._run_eager(input_ids, positions, is_prefill)
        context = get_context()
        bs = input_ids.size(0)
        block_tables = context.block_tables
        score_block_tables = context.score_block_tables
        if (
            block_tables is None
            or score_block_tables is None
            or block_tables.size(0) != bs
            or score_block_tables.size(0) != bs
            or block_tables.size(1) > self.graph_vars["block_tables"].size(1)
            or score_block_tables.size(1)
            > self.graph_vars["score_block_tables"].size(1)
            or context.slot_mapping is None
            or context.context_lens is None
        ):
            return self._run_eager(input_ids, positions, is_prefill)
        bucket = next(x for x in self.graph_bs if x >= bs)
        graph = self.graphs[bucket]
        gv = self.graph_vars
        gv["input_ids"].zero_()
        gv["input_ids"][:bs].copy_(input_ids)
        gv["positions"].zero_()
        gv["positions"][:bs].copy_(positions)
        gv["slot_mapping"].fill_(-1)
        gv["slot_mapping"][:bs].copy_(context.slot_mapping)
        gv["context_lens"].fill_(1)
        gv["context_lens"][:bs].copy_(context.context_lens)
        gv["block_tables"].zero_()
        width = block_tables.size(1)
        gv["block_tables"][:bs, :width].copy_(block_tables)
        gv["score_block_tables"].zero_()
        gv["score_block_tables"][:bs, :width].copy_(score_block_tables)
        if self._replay_manager is not None:
            if bucket > bs:
                # Padding rows from the previous graph replay may carry a
                # real ReplaySSM slot id.  Zero them so the kernel's
                # NULL_BLOCK_ID check skips padding instead of mutating
                # another request's checkpoint / ring buffers.
                gv["replay_indices"][bs:bucket].zero_()
                gv["replay_write_pos"][bs:bucket].zero_()
                gv["replay_cache_base"][bs:bucket].zero_()
                gv["replay_is_flush"][bs:bucket].zero_()
            if context.replay_indices is not None:
                gv["replay_indices"][:bs].copy_(context.replay_indices)
                gv["replay_write_pos"][:bs].copy_(context.replay_write_pos)
                gv["replay_cache_base"][:bs].copy_(context.replay_cache_base)
                gv["replay_is_flush"][:bs].copy_(context.replay_is_flush)
        real_ids = (
            context.seq_ids[:bs]
            if context.seq_ids is not None
            else list(range(bs))
        )
        slot_ids = self.graph_slot_ids[:bs]
        self._graph_copy_states(real_ids, slot_ids, True)
        graph.replay()
        self._graph_copy_states(real_ids, slot_ids, False)
        if self.mtp_runner is not None and not self._in_warmup and self._last_decode_meta:
            self.mtp_runner.on_normal_decode(
                [rid for rid, _ in self._last_decode_meta],
                [tok for _, tok in self._last_decode_meta],
                gv["outputs"][:bs],
            )
            self._last_decode_meta = None
        if "logits" in gv:
            return gv["logits"][:bs]
        return self.model.compute_logits(gv["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int | None]:
        if not is_prefill and self._can_use_graph_fast(seqs):
            with torch.cuda.stream(self.run_stream):
                return self._run_decode_graph_fast(seqs)
        with torch.cuda.stream(self.run_stream):
            input_ids, positions = (
                self.prepare_prefill(seqs)
                if is_prefill
                else self.prepare_decode(
                    seqs, fixed_query_mapping=self.graph_vars is not None
                )
            )
            recent_token_ids, temperatures, recent_token_lengths = (
                self.prepare_sample(seqs)
                if self.rank == 0
                else (None, None, None)
            )
            logits = self.run_model(input_ids, positions, is_prefill)
            if self._replay_manager is not None:
                if is_prefill:
                    # All GDN layers share one ring cursor.  A layer-local
                    # reset would hide the unmerged decode tail from later
                    # layers, so reset only after the whole model forward.
                    for seq in seqs:
                        self._replay_manager.reset_cursor(seq.request_id)
                else:
                    for seq in seqs:
                        self._replay_manager.commit(seq.request_id, 1)
            if self.rank == 0:
                if is_prefill:
                    complete_indices = [
                        i for i, seq in enumerate(seqs) if seq.prefill_pos >= len(seq)
                    ]
                else:
                    complete_indices = list(range(len(seqs)))
                if len(complete_indices) == len(seqs):
                    token_ids = self.sampler(
                        logits,
                        temperatures,
                        recent_token_ids,
                        past_token_lengths=recent_token_lengths,
                        greedy=all(
                            float(seq.temperature) <= 1e-8 for seq in seqs
                        ),
                    ).tolist()
                else:
                    token_ids = [None] * len(seqs)
                    if complete_indices:
                        sel_logits = logits[complete_indices]
                        sel_temps = temperatures[complete_indices]
                        sel_recent = (
                            recent_token_ids[complete_indices]
                            if recent_token_ids is not None
                            else None
                        )
                        sel_lengths = (
                            recent_token_lengths[complete_indices]
                            if recent_token_lengths is not None
                            else None
                        )
                        sampled = self.sampler(
                            sel_logits,
                            sel_temps,
                            sel_recent,
                            past_token_lengths=sel_lengths,
                            greedy=all(
                                float(seqs[i].temperature) <= 1e-8
                                for i in complete_indices
                            ),
                        ).tolist()
                        for idx, tok in zip(complete_indices, sampled):
                            token_ids[idx] = tok
            else:
                token_ids = None
            reset_context()
        return token_ids

    @staticmethod
    def _graph_buckets(max_bs: int) -> list[int]:
        return sorted(
            {b for b in (1, 2, 4, 8) if b <= max_bs} | {max_bs}
        )

    @staticmethod
    def _score_block_bytes(
        num_kv_layers: int,
        block_size: int,
        num_kv_heads: int,
        use_global_score: bool,
        dtype,
    ) -> int:
        score_slot_bytes = 4 + int(use_global_score) * dtype.itemsize
        return num_kv_layers * block_size * num_kv_heads * score_slot_bytes

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        # Graph slots duplicate per-sequence recurrent states, so cap the
        # captured batch size to keep the extra static state memory bounded.
        max_bs = min(self.config.max_num_seqs, 8)
        max_num_blocks = (
            config.max_model_len + self.block_size - 1
        ) // self.block_size
        device = torch.device("cuda", self.rank)
        input_ids = torch.zeros(max_bs, dtype=torch.int64, device=device)
        positions = torch.zeros(max_bs, dtype=torch.int64, device=device)
        slot_mapping = torch.full(
            (max_bs,), -1, dtype=torch.int32, device=device
        )
        context_lens = torch.ones(max_bs, dtype=torch.int32, device=device)
        block_tables = torch.zeros(
            max_bs, max_num_blocks, dtype=torch.int32, device=device
        )
        score_block_tables = torch.zeros_like(block_tables)
        outputs = torch.zeros(
            max_bs, hf_config.hidden_size, dtype=hf_config.dtype, device=device
        )
        has_logits = self.world_size == 1
        logits = (
            torch.zeros(
                max_bs,
                int(getattr(hf_config, "vocab_size", 0)),
                dtype=hf_config.dtype,
                device=device,
            )
            if has_logits
            else None
        )
        temperatures = torch.zeros(max_bs, dtype=torch.float32, device=device)
        replay_indices = torch.zeros(max_bs, dtype=torch.int32, device=device)
        replay_write_pos = torch.zeros(max_bs, dtype=torch.int32, device=device)
        replay_cache_base = torch.zeros(max_bs, dtype=torch.int32, device=device)
        replay_is_flush = torch.zeros(max_bs, dtype=torch.int8, device=device)
        buckets = self._graph_buckets(max_bs)
        self.graph_bs = buckets
        self.graphs = {}
        self.graph_pool = None
        graph_slot_base = 1 << 60
        self.graph_slot_ids = [graph_slot_base + i for i in range(max_bs)]
        self._graph_state_modules = [
            module
            for module in self.model.modules()
            if hasattr(module, "graph_init_states")
        ]
        for module in self._graph_state_modules:
            module.graph_init_states(
                self.graph_slot_ids, device, hf_config.dtype
            )
        capture_stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(
                False,
                slot_mapping=slot_mapping[:bs],
                context_lens=context_lens[:bs],
                block_tables=block_tables[:bs],
                score_block_tables=score_block_tables[:bs],
                seq_ids=self.graph_slot_ids[:bs],
                replay_indices=replay_indices[:bs],
                replay_write_pos=replay_write_pos[:bs],
                replay_cache_base=replay_cache_base[:bs],
                replay_is_flush=replay_is_flush[:bs],
            )
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
                if has_logits:
                    logits[:bs] = self.model.compute_logits(outputs[:bs])
            torch.cuda.current_stream().wait_stream(capture_stream)
            torch.cuda.synchronize()
            with torch.cuda.graph(
                graph, self.graph_pool, stream=capture_stream
            ):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
                if has_logits:
                    logits[:bs] = self.model.compute_logits(outputs[:bs])
            torch.cuda.synchronize()
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            reset_context()
        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            score_block_tables=score_block_tables,
            outputs=outputs,
            temperatures=temperatures,
            replay_indices=replay_indices,
            replay_write_pos=replay_write_pos,
            replay_cache_base=replay_cache_base,
            replay_is_flush=replay_is_flush,
        )
        if has_logits:
            self.graph_vars["logits"] = logits
        self._graph_host = None
        self.graph_max_bs = max(self.graph_bs)

    @torch.inference_mode()
    def capture_spec_verify_graphs(self):
        """Capture CUDA graphs for multi-token speculative verification."""
        config = self.config
        hf_config = config.hf_config
        linear_modules = [
            module
            for module in self.model.modules()
            if hasattr(module, "commit_verify_state")
        ]
        if not linear_modules:
            raise RuntimeError("model has no linear-attention state modules")
        self._linear_state_modules = linear_modules
        max_draft = int(config.speculative_tokens)
        max_T = max_draft + 1
        max_num_blocks = (
            config.max_model_len + self.block_size - 1
        ) // self.block_size
        device = torch.device("cuda", self.rank)
        dtype = hf_config.dtype
        num_layers = hf_config.num_hidden_layers

        desired_batch = max(
            1,
            min(
                int(getattr(config, "speculative_max_batch", 1) or 1),
                int(config.max_num_seqs),
                8,
            ),
        )
        per_seq_bytes = 0
        for module in linear_modules:
            if not getattr(module, "replayssm_enabled", False):
                per_seq_bytes += (
                    max_T
                    * module.num_v_heads
                    * module.head_k_dim
                    * module.head_v_dim
                    * 4
                )
            per_seq_bytes += (
                max_T
                * module.conv_dim
                * max(module.conv_kernel_size - 1, 0)
                * dtype.itemsize
            )
        if desired_batch > 1 and per_seq_bytes > 0:
            free, _ = torch.cuda.mem_get_info()
            reserve = 1 << 30
            while (
                desired_batch > 1
                and desired_batch * per_seq_bytes > max(free - reserve, 0)
            ):
                desired_batch -= 1
        max_spec_bs = desired_batch
        self.spec_max_batch = max_spec_bs

        rec_bufs = [None] * num_layers
        conv_bufs = [None] * num_layers
        for module in linear_modules:
            if not getattr(module, "replayssm_enabled", False):
                rec_bufs[module.layer_idx] = torch.empty(
                    (
                        max_spec_bs,
                        max_T,
                        module.num_v_heads,
                        module.head_k_dim,
                        module.head_v_dim,
                    ),
                    dtype=torch.float32,
                    device=device,
                )
            conv_bufs[module.layer_idx] = torch.empty(
                (
                    max_spec_bs,
                    max_T,
                    module.conv_dim,
                    module.conv_kernel_size - 1,
                ),
                dtype=dtype,
                device=device,
            )
        verify_buffers = {
            "rec": rec_bufs,
            "conv": conv_bufs,
            "max_T": max_T,
            "max_batch": max_spec_bs,
        }
        self._verify_buffers = verify_buffers

        if self.graph_slot_ids and len(self.graph_slot_ids) >= max_spec_bs:
            verify_slot_ids = list(self.graph_slot_ids[:max_spec_bs])
        else:
            base = (1 << 60) + 100000
            verify_slot_ids = [base + i for i in range(max_spec_bs)]
            for module in self._graph_state_modules:
                module.graph_init_states(verify_slot_ids, device, dtype)
        self._verify_slot_ids = verify_slot_ids
        self._slot_synced_rids = [None] * max_spec_bs

        rows_max = max_spec_bs * max_T
        input_ids = torch.zeros(rows_max, dtype=torch.int64, device=device)
        positions = torch.zeros(rows_max, dtype=torch.int64, device=device)
        slot_mapping = torch.full((rows_max,), -1, dtype=torch.int32, device=device)
        context_lens = torch.full(
            (max_spec_bs,), 1, dtype=torch.int32, device=device
        )
        block_tables = torch.zeros(
            (max_spec_bs, max_num_blocks), dtype=torch.int32, device=device
        )
        logits = torch.zeros(
            (rows_max, int(getattr(hf_config, "vocab_size", 0))),
            dtype=dtype,
            device=device,
        )
        hidden_out = torch.zeros(
            (rows_max, int(hf_config.hidden_size)), dtype=dtype, device=device
        )
        temperatures = torch.zeros(rows_max, dtype=torch.float32, device=device)
        replay_indices = torch.zeros(
            max_spec_bs, dtype=torch.int32, device=device
        )
        replay_write_pos = torch.zeros(
            max_spec_bs, dtype=torch.int32, device=device
        )
        replay_cache_base = torch.zeros(
            max_spec_bs, dtype=torch.int32, device=device
        )
        replay_is_flush = torch.zeros(
            max_spec_bs, dtype=torch.int8, device=device
        )
        num_q_heads = hf_config.num_attention_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", None) or (
            hf_config.hidden_size // hf_config.num_attention_heads
        )
        verify_q = torch.zeros(
            (self.num_kv_layers, rows_max, num_q_heads, head_dim),
            dtype=dtype,
            device=device,
        )
        if self.kv_cache.numel() > 0:
            self.kv_cache[:, :, 0].zero_()
        graphs = {}
        pool = None
        capture_stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        for bs in range(1, max_spec_bs + 1):
            for T in range(2, max_T + 1):
                graph = torch.cuda.CUDAGraph()
                rows = bs * T
                context_lens[:bs].fill_(T)
                set_context(
                    False,
                    slot_mapping=slot_mapping[:rows],
                    context_lens=context_lens[:bs],
                    block_tables=block_tables[:bs],
                    seq_ids=verify_slot_ids[:bs],
                    is_spec_verify=True,
                    verify_buffers=verify_buffers,
                    q_capture=verify_q,
                    replay_indices=replay_indices[:bs],
                    replay_write_pos=replay_write_pos[:bs],
                    replay_cache_base=replay_cache_base[:bs],
                    replay_is_flush=replay_is_flush[:bs],
                )
                capture_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(capture_stream):
                    hidden_out[:rows] = self.model(
                        input_ids[:rows], positions[:rows]
                    )
                    logits[:rows] = self.model.compute_logits(hidden_out[:rows])
                torch.cuda.current_stream().wait_stream(capture_stream)
                torch.cuda.synchronize()
                with torch.cuda.graph(graph, pool, stream=capture_stream):
                    hidden_out[:rows] = self.model(
                        input_ids[:rows], positions[:rows]
                    )
                    logits[:rows] = self.model.compute_logits(hidden_out[:rows])
                torch.cuda.synchronize()
                if pool is None:
                    pool = graph.pool()
                graphs[(bs, T)] = graph
                reset_context()
        self._verify_graphs = graphs
        self._verify_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            score_block_tables=torch.zeros_like(block_tables),
            logits=logits,
            hidden=hidden_out,
            temperatures=temperatures,
            q_capture=verify_q,
            replay_indices=replay_indices,
            replay_write_pos=replay_write_pos,
            replay_cache_base=replay_cache_base,
            replay_is_flush=replay_is_flush,
        )
        self._verify_host = None
        if self.mtp_runner is not None:
            vocab = int(logits.shape[1])
            rows_max = int(logits.shape[0])
            nblk = (vocab + 4095) // 4096
            mtp = self.mtp_runner
            nblk_w = (mtp.draft_vocab_size + 4095) // 4096
            draft_rows = max(mtp.max_T * mtp.max_batch, 1)
            self._spec_ws = {
                "p_lse": torch.empty(rows_max, dtype=torch.float32, device=device),
                "q_lse": torch.empty(draft_rows, dtype=torch.float32, device=device),
                "p_part_max": torch.empty(
                    (rows_max, nblk), dtype=torch.float32, device=device
                ),
                "p_part_sum": torch.empty(
                    (rows_max, nblk), dtype=torch.float32, device=device
                ),
                "q_part_max": torch.empty(
                    (draft_rows, nblk_w), dtype=torch.float32, device=device
                ),
                "q_part_sum": torch.empty(
                    (draft_rows, nblk_w), dtype=torch.float32, device=device
                ),
                "draft_temps_full": mtp._draft_temps_full,
                "ratio": torch.empty(rows_max, dtype=torch.float32, device=device),
                "ratio_host": torch.empty(
                    rows_max,
                    dtype=torch.float32,
                    device="cpu",
                    pin_memory=True,
                ),
                "resid": torch.empty(rows_max, dtype=torch.int64, device=device),
                "resid_host": torch.empty(
                    rows_max,
                    dtype=torch.int64,
                    device="cpu",
                    pin_memory=True,
                ),
                "r_part_val": torch.empty(
                    (rows_max, nblk), dtype=torch.float32, device=device
                ),
                "r_part_idx": torch.empty(
                    (rows_max, nblk), dtype=torch.int64, device=device
                ),
            }
        batch_note = (
            f", batch up to {max_spec_bs}" if max_spec_bs > 1 else ""
        )
        print(
            f"[zipage] captured speculative verify graphs for T=2..{max_T} "
            f"(up to {max_draft} draft tokens + bonus{batch_note})",
            flush=True,
        )

    def _ensure_verify_host(self):
        if self._verify_host is not None:
            return
        vv = self._verify_vars
        rows_max = vv["input_ids"].size(0)
        max_bs = vv["context_lens"].size(0)
        width = vv["block_tables"].size(1)
        self._verify_host = dict(
            input_ids=torch.zeros(rows_max, dtype=torch.int64, pin_memory=True),
            positions=torch.zeros(rows_max, dtype=torch.int64, pin_memory=True),
            slot_mapping=torch.full(
                (rows_max,), -1, dtype=torch.int32, pin_memory=True
            ),
            context_lens=torch.ones(max_bs, dtype=torch.int32, pin_memory=True),
            block_tables=torch.zeros(
                (max_bs, width), dtype=torch.int32, pin_memory=True
            ),
            score_block_tables=torch.zeros(
                (max_bs, width), dtype=torch.int32, pin_memory=True
            ),
            temperatures=torch.zeros(
                rows_max, dtype=torch.float32, pin_memory=True
            ),
            replay_indices=torch.zeros(
                max_bs, dtype=torch.int32, pin_memory=True
            ),
            replay_write_pos=torch.zeros(
                max_bs, dtype=torch.int32, pin_memory=True
            ),
            replay_cache_base=torch.zeros(
                max_bs, dtype=torch.int32, pin_memory=True
            ),
            replay_is_flush=torch.zeros(
                max_bs, dtype=torch.int8, pin_memory=True
            ),
        )

    def _ngram_draft(self, seq: Sequence, k: int, window: int = 512):
        tokens = seq.token_ids
        L = len(tokens)
        if L < 2 or k < 2:
            return None
        start = max(0, L - window)
        max_n = min(8, L - 1, k - 1) if L > 2 else 1
        for n in range(max_n, 0, -1):
            suffix = tokens[L - n :]
            upper = L - n  # search end (exclusive)
            for pos in range(upper - 1, start - 1, -1):
                if tokens[pos : pos + n] == suffix:
                    cand = tokens[pos + n : pos + n + k]
                    if len(cand) >= 2:
                        return list(cand)
                    # This match is too short; keep looking for an earlier
                    # occurrence with a complete candidate.
                    continue
        return None

    @torch.inference_mode()
    def _apply_verify_attn_scores_batch(self, seqs, kv0s, ps, T):
        """Accumulate attention scores for accepted tail queries captured by
        the speculative verify graph (batched over sequences)."""
        if not hasattr(self, "attn_score_cache") or self.attn_score_cache.numel() == 0:
            return
        tail_start = self.block_size - self.score_window_tokens
        q_rows = []
        row_batch = []
        row_slots = []
        for i, (seq, kv0, p) in enumerate(zip(seqs, kv0s, ps)):
            if p <= 0:
                continue
            base_row = i * T
            # Only the last score window touched by the accepted tokens is
            # live.  Earlier tail queries are superseded by a later block's
            # window, and keeping them across a page boundary would add stale
            # scores to the new window after the reset kernel runs.
            last = kv0 + p - 1
            last_block = last // self.block_size
            window_start = last_block * self.block_size + tail_start
            for logical in range(max(kv0, window_start), kv0 + p):
                q_rows.append(base_row + logical - kv0)
                row_batch.append(i)
                row_slots.append(logical)
        if not q_rows:
            return
        vv = self._verify_vars
        q_capture = vv.get("q_capture")
        if q_capture is None:
            return
        device = q_capture.device
        row_q = torch.tensor(q_rows, dtype=torch.int32, device=device)
        row_b = torch.tensor(row_batch, dtype=torch.int32, device=device)
        row_slots_t = torch.tensor(row_slots, dtype=torch.int32, device=device)
        scale = float(q_capture.shape[-1]) ** -0.5
        block_tables = vv["block_tables"][: len(seqs)]
        score_block_tables = vv.get("score_block_tables")
        if score_block_tables is None:
            score_block_tables = block_tables
        else:
            score_block_tables = score_block_tables[: len(seqs)]
        for layer in range(self.num_kv_layers):
            attn_score_rows_apply(
                q_capture[layer],
                self.kv_cache[0, layer],
                self.attn_score_cache[layer],
                block_tables,
                score_block_tables,
                row_q,
                row_b,
                row_slots_t,
                scale,
                self.block_size,
                tail_start,
            )
        # No host sync here: compress_stream waits on run_stream before reading
        # the accumulated scores.

    def _next_stochastic_seed(self) -> int:
        state = getattr(self, "_stoch_seed_state", 2463534242)
        state = (state * 1664525 + 1013904223) & 0x7FFFFFFF
        self._stoch_seed_state = state
        return state

    def _choose_spec_k(self, max_allowed: int) -> int:
        """Choose draft length maximizing expected tokens / step cost.

        Tracks per-position conditional acceptance probabilities (draft j is
        accepted given drafts 1..j-1 were accepted) with Beta smoothing so a
        single miss cannot permanently collapse the draft length, then turns
        them into survival probabilities for a simple cost model.
        """
        if max_allowed <= 0:
            return 0
        if self.mtp_runner is None or not getattr(
            self.config, "speculative_adaptive", True
        ):
            return max_allowed
        cfg_max = max(int(self.config.speculative_tokens), max_allowed)
        if self._spec_surv is None or len(self._spec_surv) <= cfg_max:
            self._spec_surv = [0.75] * (cfg_max + 1)
            self._spec_surv[0] = 1.0
            self._spec_succ = [0.0] * (cfg_max + 1)
            self._spec_fail = [0.0] * (cfg_max + 1)
        if getattr(self, "_spec_succ", None) is None or len(
            self._spec_succ
        ) <= cfg_max:
            self._spec_succ = [0.0] * (cfg_max + 1)
            self._spec_fail = [0.0] * (cfg_max + 1)
        succ = self._spec_succ
        fail = self._spec_fail
        last_obs = self._spec_last_k
        prior_mean, prior_strength = 0.75, 2.0

        def p_est(j: int) -> float:
            denom = succ[j] + fail[j] + prior_strength
            return (succ[j] + prior_mean * prior_strength) / denom

        alpha = float(
            getattr(self.mtp_runner, "draft_cost_ratio", 0.16) or 0.16
        )
        alpha = max(0.01, alpha * 1.5)
        if last_obs <= 0:
            eff_max = min(max_allowed, 6)
        else:
            eff_max = min(max_allowed, last_obs + 1)
        # k=0 is ordinary decode: one token at baseline cost.  Only choose a
        # speculative length when its expected-token speedup beats that.
        best_k = 0
        best_score = 1.0
        tok = 1.0
        surv = 1.0
        for cand in range(1, eff_max + 1):
            surv *= p_est(cand)
            tok += surv
            score = tok / (1.0 + alpha * cand)
            if score > best_score:
                best_score = score
                best_k = cand
        if (
            best_k < eff_max
            and self._spec_steps % 8 == 7
        ):
            best_k = eff_max
        # Increment for every decision (including a fallback to k=0) so
        # periodic exploration still fires when speculation is mostly off.
        self._spec_steps += 1
        return best_k

    def _update_spec_acceptance(
        self,
        k: int,
        accepted_list: list[int],
        observed_list: list[int] | None = None,
    ) -> None:
        if self.mtp_runner is None or not accepted_list:
            return
        if self._spec_surv is None:
            n = int(self.config.speculative_tokens) + 1
            self._spec_surv = [0.75] * n
            self._spec_surv[0] = 1.0
            self._spec_succ = [0.0] * n
            self._spec_fail = [0.0] * n
        succ = getattr(self, "_spec_succ", None)
        fail = getattr(self, "_spec_fail", None)
        if succ is None or fail is None or len(succ) != len(self._spec_surv):
            n = len(self._spec_surv)
            succ = [0.0] * n
            fail = [0.0] * n
            self._spec_succ = succ
            self._spec_fail = fail
        if len(succ) <= k:
            add = k + 1 - len(succ)
            succ.extend([0.0] * add)
            fail.extend([0.0] * add)
            self._spec_surv.extend([0.75] * add)
        # Slow forgetting keeps the estimate responsive to distribution drift
        # while retaining enough samples to suppress single-step noise.
        for j in range(1, len(succ)):
            succ[j] *= 0.97
            fail[j] *= 0.97
        for j in range(1, k + 1):
            n_reach = 0
            n_succ = 0
            for idx, a in enumerate(accepted_list):
                observed = (
                    observed_list[idx]
                    if observed_list is not None
                    else k
                )
                # A request stopped by EOS/stop/max-length never evaluated
                # later draft positions; do not count those as failures.
                if j > observed:
                    continue
                if a >= j - 1:
                    n_reach += 1
                    if a >= j:
                        n_succ += 1
            if n_reach == 0:
                continue
            succ[j] += n_succ
            fail[j] += n_reach - n_succ
        self._spec_last_k = k

    @torch.inference_mode()
    def spec_decode_batch(self, seqs: list[Sequence], max_k: int):
        with torch.cuda.stream(self.run_stream):
            return self._spec_decode_batch_impl(seqs, max_k)

    @torch.inference_mode()
    def spec_decode(self, seq: Sequence, max_k: int):
        """Try one speculative decoding step for a single sequence."""
        with torch.cuda.stream(self.run_stream):
            out = self._spec_decode_batch_impl([seq], max_k)
            return out[0] if out else None

    @torch.inference_mode()
    def _spec_decode_batch_impl(self, seqs: list[Sequence], max_k: int):
        self._last_spec_stats = None
        graphs = self._verify_graphs
        if not graphs or self._verify_vars is None or not seqs:
            return None
        B = len(seqs)
        if B > getattr(self, "spec_max_batch", 1):
            return None
        vv = self._verify_vars
        max_draft = int(self.config.speculative_tokens)
        max_T = max_draft + 1
        caps = []
        for seq in seqs:
            if not seq.block_table:
                return None
            if len(seq.block_table) > vv["block_tables"].size(1):
                return None
            cap = (
                min(
                    len(seq.block_table) * self.block_size,
                    self.max_pages_for(seq) * self.block_size,
                )
                - seq.kv_len
            )
            caps.append(cap)
        max_allowed = min(int(max_k), max_draft, min(caps) - 1)
        if max_allowed < 1:
            return None
        k = self._choose_spec_k(max_allowed)
        if k <= 0:
            return None
        T = k + 1
        if T > max_T or (B, T) not in graphs:
            return None

        draft_gpu = None
        draft_host = None
        draft_tokens_batch = None
        use_stochastic = (
            self.mtp_runner is not None
            and getattr(self.config, "speculative_stochastic", True)
            and all(float(getattr(seq, "temperature", 0.0)) > 1e-8 for seq in seqs)
        )
        if self.mtp_runner is not None:
            res = self.mtp_runner.draft_async_batch(
                seqs, k, greedy_draft=not use_stochastic
            )
            if res is None:
                return None
            draft_gpu, draft_host = res
        elif self.draft_runner is not None:
            if B != 1:
                return None
            drafts = self.draft_runner.draft(seqs[0], k)
            if not drafts:
                return None
            if len(drafts) > k:
                drafts = drafts[:k]
            k = len(drafts)
            T = k + 1
            if T > max_T or (B, T) not in graphs:
                return None
            draft_tokens_batch = [drafts]
        else:
            if B != 1:
                return None
            drafts = self._ngram_draft(seqs[0], k)
            if not drafts:
                return None
            if len(drafts) > k:
                drafts = drafts[:k]
            k = len(drafts)
            T = k + 1
            if T > max_T or (B, T) not in graphs:
                return None
            draft_tokens_batch = [drafts]

        rows = B * T
        self._ensure_verify_host()
        host = self._verify_host
        old_lens = []
        kv0s = []
        position0s = []
        for i, seq in enumerate(seqs):
            old_len = len(seq)
            kv0 = seq.kv_len
            position0 = old_len - 1
            old_lens.append(old_len)
            kv0s.append(kv0)
            position0s.append(position0)
            base_row = i * T
            host["input_ids"][base_row] = seq.last_token
            if draft_gpu is None:
                drafts = draft_tokens_batch[i]
                for j in range(1, T):
                    host["input_ids"][base_row + j] = drafts[j - 1]
            for j in range(T):
                logical = kv0 + j
                block_idx = logical // self.block_size
                slot = logical % self.block_size
                host["positions"][base_row + j] = position0 + j
                host["slot_mapping"][base_row + j] = (
                    seq.block_table[block_idx] * self.block_size + slot
                )
                host["temperatures"][base_row + j] = float(seq.temperature)
            host["block_tables"][i].zero_()
            for j, page in enumerate(seq.block_table):
                host["block_tables"][i, j] = page
            host["score_block_tables"][i].zero_()
            score_table = getattr(seq, "score_block_table", None)
            if not score_table:
                score_table = seq.block_table
            for j, score_slot in enumerate(score_table):
                host["score_block_tables"][i, j] = score_slot
            host["context_lens"][i] = kv0 + T
        vv["input_ids"][:rows].copy_(host["input_ids"][:rows], non_blocking=True)
        vv["positions"][:rows].copy_(host["positions"][:rows], non_blocking=True)
        vv["slot_mapping"][:rows].copy_(
            host["slot_mapping"][:rows], non_blocking=True
        )
        vv["temperatures"][:rows].copy_(
            host["temperatures"][:rows], non_blocking=True
        )
        vv["context_lens"][:B].copy_(
            host["context_lens"][:B], non_blocking=True
        )
        vv["block_tables"][:B].copy_(
            host["block_tables"][:B], non_blocking=True
        )
        vv["score_block_tables"][:B].copy_(
            host["score_block_tables"][:B], non_blocking=True
        )
        mgr = self._replay_manager
        if mgr is not None:
            for i, seq in enumerate(seqs):
                slot, wp, cb, fl = mgr.cursor(seq.request_id)
                host["replay_indices"][i] = slot
                host["replay_write_pos"][i] = wp
                host["replay_cache_base"][i] = cb
                host["replay_is_flush"][i] = fl
            vv["replay_indices"][:B].copy_(
                host["replay_indices"][:B], non_blocking=True
            )
            vv["replay_write_pos"][:B].copy_(
                host["replay_write_pos"][:B], non_blocking=True
            )
            vv["replay_cache_base"][:B].copy_(
                host["replay_cache_base"][:B], non_blocking=True
            )
            vv["replay_is_flush"][:B].copy_(
                host["replay_is_flush"][:B], non_blocking=True
            )
        if draft_gpu is not None:
            for i in range(B):
                vv["input_ids"][i * T + 1 : i * T + T].copy_(
                    draft_gpu[i, :k], non_blocking=True
                )
        real_ids = [seq.request_id for seq in seqs]
        slot_ids = self._verify_slot_ids[:B]
        synced = self._slot_synced_rids
        if synced is None:
            self._graph_copy_states(real_ids, slot_ids, True)
        else:
            unsynced = [i for i in range(B) if synced[i] != real_ids[i]]
            if unsynced:
                self._graph_copy_states(
                    [real_ids[i] for i in unsynced],
                    [slot_ids[i] for i in unsynced],
                    True,
                )
        graphs[(B, T)].replay()
        if use_stochastic:
            mtp = self.mtp_runner
            ws = self._spec_ws
            ratio_g, resid_g = spec_verify_sample(
                vv["logits"][:rows],
                vv["temperatures"][:rows],
                mtp._draft_logits.view(-1, mtp.draft_vocab_size),
                mtp._draft_temps,
                mtp._draft_tokens_gpu,
                B,
                k,
                T,
                mtp.max_batch,
                ws,
                seed=self._next_stochastic_seed(),
                draft_local_tokens=(
                    mtp._draft_local_tokens_gpu if mtp.candidate_mode else None
                ),
                inv_map=mtp._draft_inv_map if mtp.candidate_mode else None,
            )
            ws["ratio_host"][: B * k].copy_(ratio_g, non_blocking=True)
            ws["resid_host"][: B * k].copy_(resid_g, non_blocking=True)
        y_flat = self.sampler(
            vv["logits"][:rows],
            vv["temperatures"][:rows],
            None,
            greedy=all(float(seq.temperature) <= 1e-8 for seq in seqs),
        ).tolist()
        if draft_host is not None:
            draft_tokens_batch = [
                draft_host[i, :k].tolist() for i in range(B)
            ]
        ratio_list = None
        resid_list = None
        if use_stochastic:
            ws = self._spec_ws
            ratio_list = ws["ratio_host"][: B * k].tolist()
            resid_list = ws["resid_host"][: B * k].tolist()

        kept_batch = []
        accepted_list = []
        observed_list = []
        eos = getattr(self.config, "eos", -1)
        for i, seq in enumerate(seqs):
            yi = y_flat[i * T : i * T + T]
            drafts = draft_tokens_batch[i]
            accepted = 0
            if use_stochastic:
                rng = self._spec_rng
                vocab = int(vv["logits"].shape[1])
                for j in range(k):
                    lr = ratio_list[i * k + j]
                    u = rng.random()
                    if math.log(u) < min(0.0, lr):
                        accepted += 1
                    else:
                        break
                if accepted == k:
                    cand = list(drafts) + [int(yi[k])]
                else:
                    res_tok = int(resid_list[i * k + accepted])
                    if res_tok >= vocab or res_tok < 0:
                        res_tok = int(yi[accepted])
                    cand = list(drafts[:accepted]) + [res_tok]
            else:
                while accepted < k and yi[accepted] == drafts[accepted]:
                    accepted += 1
                if accepted == k:
                    cand = list(drafts) + [int(yi[k])]
                else:
                    cand = list(drafts[:accepted]) + [int(yi[accepted])]
            remaining = seq.max_tokens - seq.num_completion_tokens
            if remaining <= 0:
                return None
            limit = min(len(cand), remaining)
            kept = []
            stop_ids = getattr(seq, "stop_token_ids", ())
            for tok in cand[:limit]:
                kept.append(tok)
                hit_eos = (not getattr(seq, "ignore_eos", False)) and tok == eos
                hit_stop = tok in stop_ids
                hit_len = seq.num_completion_tokens + len(kept) == seq.max_tokens
                if hit_eos or hit_stop or hit_len:
                    break
            if not kept:
                return None
            kept_batch.append(kept)
            observed_list.append(min(k, len(kept)))
            accepted_list.append(min(accepted, len(kept)))
        if self.mtp_runner is not None:
            self._update_spec_acceptance(
                k, accepted_list, observed_list
            )
        ps = [len(k) for k in kept_batch]
        if self._replay_manager is not None:
            for seq, p_i in zip(seqs, ps):
                self._replay_manager.commit(seq.request_id, p_i)

        if self._linear_state_modules:
            real_key = tuple(seq.request_id for seq in seqs)
            rec_dst, conv_dst = [], []
            for rid in real_key:
                rec, conv = self._get_real_linear_state_refs(rid)
                rec_dst.extend(rec)
                conv_dst.extend(conv)
            slot_rec_dst, slot_conv_dst = [], []
            for i in range(B):
                slot_conv, slot_rec = self._get_state_refs(slot_ids[i])
                slot_rec_dst.extend(slot_rec)
                slot_conv_dst.extend(slot_conv)
            rec_src, conv_src = self._get_verify_commit_src_refs(ps)
            # Copy snapshots into both the real request states and the verify
            # slot states so the next verify step can skip its copy-in.
            comb_dst = (
                list(rec_dst) + slot_rec_dst,
                list(conv_dst) + slot_conv_dst,
            )
            comb_src = (
                list(rec_src) + list(rec_src),
                list(conv_src) + list(conv_src),
            )
            rec_dst, conv_dst = comb_dst
            rec_src, conv_src = comb_src
            if conv_dst:
                if rec_dst:
                    torch._foreach_copy_(rec_dst, rec_src)
                torch._foreach_copy_(conv_dst, conv_src)
            if synced is not None:
                for i in range(B):
                    synced[i] = real_ids[i]

        hidden_all = vv["hidden"]
        if self.mtp_runner is not None:
            hidden_slices = [
                hidden_all[i * T : i * T + T] for i in range(B)
            ]
            self.mtp_runner.commit_batch(
                seqs, ps, draft_tokens_batch, hidden_slices
            )
        elif self.draft_runner is not None:
            for i, seq in enumerate(seqs):
                drafts = draft_tokens_batch[i]
                if ps[i] <= k:
                    self.draft_runner.commit(seq, ps[i])
                else:
                    self.draft_runner.commit(seq, k)
                    self.draft_runner.advance_one(drafts[k - 1])

        self._last_spec_stats = {
            "draft": k * B,
            "accepted": sum(accepted_list),
            "bonus": sum(
                1
                for accepted, p_i in zip(accepted_list, ps)
                if accepted == k and p_i == k + 1
            ),
            "tokens": sum(ps),
            "batch": B,
        }
        for i, seq in enumerate(seqs):
            seq.kv_len = kv0s[i] + ps[i]
            seq.prefill_pos = old_lens[i] + ps[i] - 1
            seq.num_cached_tokens = seq.kv_len
        self._apply_verify_attn_scores_batch(seqs, kv0s, ps, T)
        return kept_batch
