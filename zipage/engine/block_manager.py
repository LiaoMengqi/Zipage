from collections import OrderedDict, deque
import threading
import xxhash
import numpy as np

from zipage.config import dynamic_kv_page_limit
from zipage.engine.sequence import Sequence


class Block:
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_count = 0
        self.token_ids = []
        self.hash = -1

    def update(self, hash: int, token_ids: list[int]):
        self.token_ids = token_ids
        self.hash = hash

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        max_blocks_per_seq: int = 4,
        enable_prefix_cache: bool = False,
        dynamic_ratio: float = 0.0,
        min_cache_pages: int = 0,
        num_score_blocks: int | None = None,
        max_cache_pages: int = 0,
    ):
        self.block_size = block_size
        self.num_kvcache_blocks = num_blocks
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: OrderedDict[int, int] = OrderedDict()
        # Bound the token-block prefix hash registry on long-running servers.
        self.max_hash_entries = max(1024, num_blocks * 4)
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()
        self.num_score_blocks = (
            num_blocks if num_score_blocks is None else int(num_score_blocks)
        )
        assert self.num_score_blocks >= num_blocks
        # Extra score slots beyond the KV block ids are request-local sidecar
        # storage used only when a prefix block is shared by multiple requests.
        self.free_score_block_ids: deque[int] = deque(
            range(num_blocks, self.num_score_blocks)
        )

        self.max_blocks_per_seq = max_blocks_per_seq
        self.dynamic_ratio = float(dynamic_ratio)
        self.min_cache_pages = int(min_cache_pages)
        configured_max = int(max_cache_pages or 0)
        self.max_cache_pages = (
            num_blocks
            if configured_max <= 0
            else min(num_blocks, configured_max)
        )
        self.enable_prefix_cache = enable_prefix_cache
        # Re-entrant because atomic multi-page helpers call _allocate_block()
        # while holding the allocation lock.
        self.block_lock = threading.RLock()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def max_pages_for(self, seq: Sequence) -> int:
        if self.dynamic_ratio > 0:
            return dynamic_kv_page_limit(
                seq.num_tokens,
                self.dynamic_ratio,
                self.block_size,
                self.min_cache_pages,
                self.max_cache_pages,
            )
        return self.max_blocks_per_seq

    @property
    def block_occupancy(self):
        return len(self.used_block_ids) / (
            len(self.used_block_ids) + len(self.free_block_ids)
        )

    def reset(self):
        """Discard every block, hash mapping and reference count."""
        with self.block_lock:
            self.blocks = [Block(i) for i in range(len(self.blocks))]
            self.hash_to_block_id.clear()
            self.free_block_ids = deque(range(len(self.blocks)))
            self.free_score_block_ids = deque(
                range(len(self.blocks), self.num_score_blocks)
            )
            self.used_block_ids.clear()

    def _allocate_block(self, block_id: int) -> Block:
        with self.block_lock:
            self.free_block_ids.remove(block_id)
            self.used_block_ids.add(block_id)
            block = self.blocks[block_id]
            assert block.ref_count == 0
            self._reset_block(block_id)
        return block

    def _reset_block(self, block_id: int) -> None:
        """Clear a block's old hash mapping before reusing its contents."""
        block = self.blocks[block_id]
        old_hash = block.hash
        if (
            old_hash != -1
            and self.hash_to_block_id.get(old_hash) == block_id
        ):
            del self.hash_to_block_id[old_hash]
        block.reset()

    def _deallocate_block(self, block_id: int):
        with self.block_lock:
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self.used_block_ids.remove(block_id)
                self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= seq.num_blocks

    def _register_block_hash(self, seq: Sequence, block_idx: int):
        if (
            not self.enable_prefix_cache
            or seq.compressed
            or seq.session_id is not None
        ):
            return
        if block_idx < 0 or block_idx >= len(seq.block_table):
            return
        if block_idx < len(seq.block_hashes) and seq.block_hashes[block_idx] != -1:
            return
        if block_idx > 0 and (
            block_idx - 1 >= len(seq.block_hashes)
            or seq.block_hashes[block_idx - 1] == -1
        ):
            self._register_block_hash(seq, block_idx - 1)
        prev_hash = (
            seq.block_hashes[block_idx - 1]
            if block_idx > 0
            and block_idx - 1 < len(seq.block_hashes)
            and seq.block_hashes[block_idx - 1] != -1
            else -1
        )
        if block_idx > 0 and prev_hash == -1:
            return
        start = block_idx * self.block_size
        token_ids = seq.token_ids[start : start + self.block_size]
        if len(token_ids) != self.block_size:
            return
        h = self.compute_hash(token_ids, prev_hash)
        while len(seq.block_hashes) <= block_idx:
            seq.block_hashes.append(-1)
        seq.block_hashes[block_idx] = h
        block_id = seq.block_table[block_idx]
        self.blocks[block_id].update(h, token_ids)
        self._store_hash(h, block_id)

    def _store_hash(self, h: int, block_id: int) -> None:
        self.hash_to_block_id[h] = block_id
        self.hash_to_block_id.move_to_end(h)
        while len(self.hash_to_block_id) > self.max_hash_entries:
            self.hash_to_block_id.popitem(last=False)

    def try_allocate_prefix(self, seq: Sequence):
        """Match and attach as many leading full prompt blocks as possible.

        Used when a sequence enters chunked prefill. Matched blocks are added
        to the sequence block table and advance prefill_pos/kv_len.
        """
        if (
            not self.enable_prefix_cache
            or seq.session_id is not None
            or seq.block_table
            or seq.prefill_pos != 0
            or seq.kv_len != 0
        ):
            return
        limit = self.max_pages_for(seq)
        h = -1
        for i in range(seq.num_blocks):
            # Always leave at least one unshared page for the active prefill
            # window.  Sharing all ``limit`` pages leaves may_compress() with
            # no unshared block to keep when the prefix is full, which trips
            # its invariant assertion (and would overwrite shared KV pages).
            if len(seq.block_table) >= limit - 1:
                break
            # Never share the final full block; the caller still needs to run
            # its queries to obtain logits for the next token.
            if i == seq.num_blocks - 1:
                break
            token_ids = seq.block(i)
            if len(token_ids) != self.block_size:
                break
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            may_save_query = (
                i == seq.num_blocks - 1 and seq.num_blocks >= limit
            )
            if (
                block_id == -1
                or self.blocks[block_id].hash != h
                or self.blocks[block_id].token_ids != token_ids
                or may_save_query
            ):
                break
            if block_id in self.used_block_ids:
                if not self.free_score_block_ids:
                    break
                score_block_id = self.free_score_block_ids.popleft()
                block = self.blocks[block_id]
                block.ref_count += 1
            else:
                if block_id not in self.free_block_ids:
                    break
                block = self._allocate_block(block_id)
                score_block_id = block_id
            block.update(h, token_ids)
            # Re-register in the free-block-hit case: _allocate_block clears
            # the old mapping before resetting the block metadata.
            self._store_hash(h, block_id)
            seq.block_table.append(block_id)
            seq.score_block_table.append(score_block_id)
            seq.block_hashes.append(h)
            seq.kv_len += self.block_size
            seq.prefill_pos += self.block_size
            seq.num_cached_tokens = seq.kv_len
            seq.prefix_hit_tokens = (
                int(getattr(seq, "prefix_hit_tokens", 0) or 0)
                + self.block_size
            )
        # Shared prefix blocks already have valid chain hashes.  Do not make
        # the next postprocess walk them again.
        seq.committed_blocks = max(
            int(getattr(seq, "committed_blocks", 0) or 0),
            len(seq.block_table),
        )

    def ensure_prefill_blocks(self, seq: Sequence, target_kv_len: int) -> bool:
        """Atomically allocate blocks needed for target_kv_len cached tokens."""
        with self.block_lock:
            needed_blocks = (
                target_kv_len + self.block_size - 1
            ) // self.block_size
            if needed_blocks > self.max_pages_for(seq):
                return False
            additional = needed_blocks - len(seq.block_table)
            if additional <= 0:
                return True
            # Check capacity before touching any block; a failed allocation
            # must not leave a partially filled block_table/score table.
            if additional > len(self.free_block_ids):
                return False
            for _ in range(additional):
                block_id = self.free_block_ids[0]
                self._allocate_block(block_id)
                seq.block_table.append(block_id)
                seq.score_block_table.append(block_id)
                seq.block_hashes.append(-1)
            return True

    def deallocate_blocks(self, block_ids: list[int]):
        for block_id in block_ids:
            self._deallocate_block(block_id)

    def deallocate(self, seq: Sequence):
        self.deallocate_blocks(reversed(seq.block_table))
        self._release_extra_score_slots(seq)
        seq.num_cached_tokens = 0
        seq.kv_len = 0
        seq.prefill_pos = 0
        seq.prefill_chunk_len = 0
        seq.prefilled = False
        seq.committed_blocks = 0
        seq.history_pages = 0
        seq.block_table.clear()
        seq.block_hashes.clear()

    def _release_extra_score_slots(self, seq: Sequence) -> None:
        base = len(self.blocks)
        for score_block_id in getattr(seq, "score_block_table", ()) or ():
            if score_block_id >= base:
                self.free_score_block_ids.append(score_block_id)
        if hasattr(seq, "score_block_table"):
            seq.score_block_table.clear()

    def commit_compression_score_table(self, seq: Sequence) -> None:
        """After compression, all target KV blocks are private; use their ids."""
        self._release_extra_score_slots(seq)
        seq.score_block_table = list(seq.block_table)
        seq.history_pages = max(0, len(seq.block_table) - 1)

    def deallocate_block_to_release(self, seq: Sequence):
        self.deallocate_blocks(reversed(seq.block_to_release))
        seq.block_to_release.clear()

    def may_compress(self, seq: Sequence, reserve_blocks: int = 0) -> bool:
        limit = self.max_pages_for(seq)
        if seq.compressed:
            seq.new_block_table = seq.block_table[:limit]
            seq.block_to_release = seq.block_table[limit:]
            seq.compress_pages = limit
            seq.require_compress = True
        else:
            # Shared physical pages can occur at arbitrary logical positions:
            # two requests may combine pages from different owners.  Never
            # assume shared pages form a contiguous leading prefix.
            targets = list(seq.block_table[:limit])
            shared_indices = [
                idx
                for idx, block_id in enumerate(targets)
                if self.blocks[block_id].ref_count > 1
            ]
            if (
                len(shared_indices) + max(0, reserve_blocks)
                > len(self.free_block_ids)
            ):
                return False
            new_table = list(targets)
            release = list(seq.block_table[limit:])
            for idx in shared_indices:
                old_block_id = targets[idx]
                block_id = self.free_block_ids[0]
                self._allocate_block(block_id)
                new_table[idx] = block_id
                release.append(old_block_id)
            shared_set = set(shared_indices)
            for idx, block_id in enumerate(targets):
                if idx not in shared_set:
                    self._reset_block(block_id)
            assert len(new_table) == limit
            seq.new_block_table = new_table
            seq.block_to_release = release
            seq.compress_pages = limit
            seq.require_compress = True
        return True

    def can_append_or_compress(self, seq: Sequence) -> bool:
        if seq.require_compress:
            # asynchronous compression not finished, this step's compression will be skipped
            return True
        block_table = seq.block_table
        limit = self.max_pages_for(seq)
        block_idx = seq.kv_len // self.block_size
        if block_idx < len(block_table):
            return True
        if len(block_table) < limit:
            return len(self.free_block_ids) > 0
        return self.may_compress(seq)

    def may_append(self, seq: Sequence):
        if seq.require_compress:
            return
        block_table = seq.block_table
        block_idx = seq.kv_len // self.block_size
        if block_idx >= len(block_table):
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            seq.block_table.append(block_id)
            seq.score_block_table.append(block_id)
            seq.block_hashes.append(-1)

    def commit_prefix_hashes(self, seq: Sequence) -> None:
        """Register only KV blocks whose prefill/decode computation finished.

        Hash registration must happen after the forward pass, never when a
        block is merely allocated: prompt token ids exist on the CPU before
        the corresponding KV values have been written on the GPU.
        """
        if not self.enable_prefix_cache or seq.compressed:
            return
        if seq.session_id is not None:
            return
        cursor = int(getattr(seq, "committed_blocks", 0) or 0)
        end = min(
            int(seq.kv_len) // self.block_size,
            len(seq.token_ids) // self.block_size,
            len(seq.block_table),
        )
        while cursor < end:
            if (
                cursor < len(seq.block_hashes)
                and seq.block_hashes[cursor] != -1
            ):
                cursor += 1
                continue
            self._register_block_hash(seq, cursor)
            if (
                cursor < len(seq.block_hashes)
                and seq.block_hashes[cursor] != -1
            ):
                cursor += 1
            else:
                # Leave the cursor on the first block that could not be
                # published yet instead of skipping it forever.
                break
        seq.committed_blocks = cursor


class BlockPrefixIndex:
    """Recent prompts stored as per-block hash chains.

    This mirrors the existing ``BlockManager`` prefix-hash chain (xxhash of
    each full block, chained from the previous block hash) but stores only
    the hashes, not KV blocks.  It is used by the hybrid state cache to find
    the longest block-aligned prefix shared with recent requests without
    keeping or comparing full prompt token lists.
    """

    def __init__(
        self,
        block_size: int,
        max_prompts: int = 32,
        window_tokens: int = 32768,
    ):
        self.block_size = max(1, int(block_size))
        self.max_prompts = max(1, int(max_prompts))
        self.window_tokens = max(1, int(window_tokens))
        self._lock = threading.Lock()
        self._chains: deque[tuple[int, ...]] = deque(maxlen=self.max_prompts)

    def chain_hashes(self, token_ids) -> list[int]:
        limit = min(len(token_ids), self.window_tokens)
        n_blocks = limit // self.block_size
        hashes: list[int] = []
        prefix_hash = -1
        for i in range(n_blocks):
            start = i * self.block_size
            block_tokens = list(token_ids[start : start + self.block_size])
            prefix_hash = BlockManager.compute_hash(block_tokens, prefix_hash)
            hashes.append(prefix_hash)
        return hashes

    def common_prefix_tokens_from_hashes(self, hashes) -> int:
        if not hashes:
            return 0
        with self._lock:
            chains = list(self._chains)
        best = 0
        for chain in chains:
            n = min(len(hashes), len(chain))
            i = 0
            while i < n and hashes[i] == chain[i]:
                i += 1
            if i > best:
                best = i
        return best * self.block_size

    def common_prefix_tokens(self, token_ids) -> int:
        """Longest block-aligned prefix shared with a recent prompt."""
        return self.common_prefix_tokens_from_hashes(
            self.chain_hashes(token_ids)
        )

    def add_hashes(self, hashes) -> None:
        with self._lock:
            self._chains.append(tuple(hashes))

    def add(self, token_ids) -> None:
        self.add_hashes(self.chain_hashes(token_ids))

    def hash_prefix(self, token_ids, prefix_len: int) -> int:
        """Block-chain hash at a block-aligned prefix length."""
        prefix_hash = -1
        for start in range(0, prefix_len, self.block_size):
            block = list(token_ids[start : start + self.block_size])
            prefix_hash = BlockManager.compute_hash(block, prefix_hash)
        return prefix_hash

    def clear(self) -> None:
        with self._lock:
            self._chains.clear()

    def stats(self) -> dict:
        with self._lock:
            return {
                "prompts": len(self._chains),
                "window_tokens": self.window_tokens,
                "block_size": self.block_size,
            }
