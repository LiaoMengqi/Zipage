"""Unified accounting for offloaded state and transient GPU snapshot buffers.

Zipage keeps CPU copies of prefix states so that later requests can skip
prefilling a shared block-aligned prefix.  Those copies can be large (KV
pages, score caches, GDN checkpoints and MTP context), so
they need the same explicit budgets and LRU eviction as GPU pools instead of
an unbounded dictionary.
"""

from __future__ import annotations

from collections import OrderedDict
import threading


def tensor_nbytes(obj) -> int:
    """Recursively sum tensor storage bytes for snapshot accounting."""
    if isinstance(obj, dict):
        return sum(tensor_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(tensor_nbytes(v) for v in obj)
    numel = getattr(obj, "numel", None)
    element_size = getattr(obj, "element_size", None)
    if callable(numel) and callable(element_size):
        try:
            return int(numel()) * int(element_size())
        except Exception:
            return 0
    return 0


class MemoryManager:
    """Byte-budgeted LRU cache for CPU-offloaded state plus GPU staging limits."""

    def __init__(
        self,
        cpu_budget_bytes: int = 2 * 1024 * 1024 * 1024,
        gpu_transient_budget_bytes: int = 512 * 1024 * 1024,
    ):
        self.cpu_budget_bytes = max(0, int(cpu_budget_bytes))
        self.gpu_transient_budget_bytes = max(0, int(gpu_transient_budget_bytes))
        self._lock = threading.RLock()
        self._entries: OrderedDict[bytes, dict] = OrderedDict()
        self.cpu_used_bytes = 0
        self.cpu_peak_bytes = 0
        self.gpu_transient_used_bytes = 0
        self.gpu_transient_peak_bytes = 0
        self.entries_evicted = 0
        self.rejections = 0

    # ---------------------------------------------------------------- CPU cache
    def contains(self, key) -> bool:
        with self._lock:
            return key in self._entries

    def keys(self):
        with self._lock:
            return list(self._entries.keys())

    def items(self):
        with self._lock:
            return list(self._entries.items())

    def touch(self, key) -> None:
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)

    def get(self, key, touch: bool = True):
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and touch:
                self._entries.move_to_end(key)
            return entry

    def put(self, key, entry, nbytes: int) -> bool:
        """Insert/replace an entry, evicting least-recently-used entries if needed."""
        nbytes = max(0, int(nbytes))
        with self._lock:
            old = self._entries.get(key)
            old_bytes = (
                int(old.get("_cpu_bytes", 0)) if old is not None else 0
            )
            if nbytes > self.cpu_budget_bytes:
                self.rejections += 1
                return False
            # Account for the replacement before selecting victims; the old
            # entry of ``key`` is not itself a victim and stays visible until
            # the new entry is committed.
            required = self.cpu_used_bytes - old_bytes + nbytes
            for victim_key in list(self._entries.keys()):
                if required <= self.cpu_budget_bytes:
                    break
                if victim_key == key:
                    continue
                victim = self._entries.pop(victim_key)
                self.cpu_used_bytes = max(
                    0,
                    self.cpu_used_bytes - int(victim.get("_cpu_bytes", 0)),
                )
                self.entries_evicted += 1
                required -= int(victim.get("_cpu_bytes", 0))
            if required > self.cpu_budget_bytes:
                self.rejections += 1
                return False
            if old is not None:
                self._entries.pop(key, None)
                self.cpu_used_bytes = max(
                    0, self.cpu_used_bytes - old_bytes
                )
            entry["_cpu_bytes"] = nbytes
            self._entries[key] = entry
            self.cpu_used_bytes += nbytes
            self.cpu_peak_bytes = max(self.cpu_peak_bytes, self.cpu_used_bytes)
            return True

    def remove(self, key) -> bool:
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return False
            self.cpu_used_bytes = max(
                0, self.cpu_used_bytes - int(entry.get("_cpu_bytes", 0))
            )
            return True

    def clear_cpu(self) -> None:
        with self._lock:
            self._entries.clear()
            self.cpu_used_bytes = 0

    # --------------------------------------------------------- GPU staging bytes
    def reserve_gpu(self, nbytes: int) -> bool:
        nbytes = max(0, int(nbytes))
        with self._lock:
            if (
                self.gpu_transient_budget_bytes <= 0
                or self.gpu_transient_used_bytes + nbytes
                > self.gpu_transient_budget_bytes
            ):
                self.rejections += 1
                return False
            self.gpu_transient_used_bytes += nbytes
            self.gpu_transient_peak_bytes = max(
                self.gpu_transient_peak_bytes,
                self.gpu_transient_used_bytes,
            )
            return True

    def release_gpu(self, nbytes: int) -> None:
        nbytes = max(0, int(nbytes))
        with self._lock:
            self.gpu_transient_used_bytes = max(
                0, self.gpu_transient_used_bytes - nbytes
            )

    # ----------------------------------------------------------------- reporting
    def stats(self) -> dict:
        with self._lock:
            return {
                "cpu_budget_bytes": self.cpu_budget_bytes,
                "cpu_used_bytes": self.cpu_used_bytes,
                "cpu_peak_bytes": self.cpu_peak_bytes,
                "cpu_entries": len(self._entries),
                "gpu_transient_budget_bytes": self.gpu_transient_budget_bytes,
                "gpu_transient_used_bytes": self.gpu_transient_used_bytes,
                "gpu_transient_peak_bytes": self.gpu_transient_peak_bytes,
                "evictions": self.entries_evicted,
                "rejections": self.rejections,
            }
