import json
import os
import time
from glob import glob

import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


# Vision towers / MTP heads in multimodal checkpoints are not used by the
# text-only Zipage engine.
_SKIP_PREFIXES = (
    "model.visual.",
    "model.vision_tower.",
    "model.vision.",
    "model.merger.",
    "mtp.",
)


def _map_weight_name(weight_name: str) -> str | None:
    if weight_name.startswith(_SKIP_PREFIXES):
        return None
    if weight_name.startswith("model.language_model."):
        return "model." + weight_name[len("model.language_model."):]
    return weight_name


def resolve_checkpoint_files(path: str):
    """Return checkpoint shard paths and optional weight map from the index."""
    index_path = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            index = json.load(f)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(
                f"Invalid safetensors index (empty weight_map): {index_path}"
            )
        files = sorted(
            {
                os.path.join(path, name)
                for name in weight_map.values()
            }
        )
        missing_files = [file for file in files if not os.path.isfile(file)]
        if missing_files:
            raise FileNotFoundError(
                "Checkpoint index references missing shard(s): "
                + ", ".join(os.path.basename(f) for f in missing_files)
            )
        return files, weight_map
    files = sorted(glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {path}")
    return files, None


class _WeightTracker:
    def __init__(self):
        self.keys: set[tuple[str, object]] = set()
        self.full: set[str] = set()
        self.partial: dict[str, set[object]] = {}

    def mark(self, param_name: str, shard_id):
        if shard_id is None:
            if param_name in self.partial:
                raise RuntimeError(
                    f"Conflicting weights for {param_name}: "
                    "whole fused tensor mixed with shard weights"
                )
            if param_name in self.full:
                raise RuntimeError(
                    f"Duplicate weight: {(param_name, None)}"
                )
            self.full.add(param_name)
            self.keys.add((param_name, None))
            return
        if param_name in self.full:
            raise RuntimeError(
                f"Duplicate weight: {(param_name, shard_id)}"
            )
        key = (param_name, shard_id)
        if key in self.keys:
            raise RuntimeError(f"Duplicate weight: {key}")
        self.keys.add(key)
        self.partial.setdefault(param_name, set()).add(shard_id)


def _resolve_weight_target(mapped_name, packed_modules_mapping, fused_targets):
    parts = mapped_name.split(".")
    if len(parts) >= 2:
        module_name = parts[-2]
        if module_name in packed_modules_mapping:
            target, shard_id = packed_modules_mapping[module_name]
            parts[-2] = target
            return ".".join(parts), shard_id, False
        if module_name in fused_targets:
            return mapped_name, None, True
    return mapped_name, None, False


def _load_shard(
    model: nn.Module,
    packed_modules_mapping,
    file: str,
    file_idx: int,
    num_files: int,
    tracker=None,
    seen_raw=None,
    fused_targets=None,
):
    if tracker is None:
        tracker = _WeightTracker()
    if seen_raw is None:
        seen_raw = set()
    if fused_targets is None:
        fused_targets = {
            target for target, _ in packed_modules_mapping.values()
        }
    start = time.perf_counter()
    print(
        f"[zipage] loading weights shard {file_idx}/{num_files}: "
        f"{os.path.basename(file)} ...",
        flush=True,
    )
    with safe_open(file, "pt", "cpu") as f:
        for weight_name in f.keys():
            if weight_name in seen_raw:
                raise RuntimeError(
                    f"Duplicate checkpoint weight {weight_name!r} "
                    f"in {os.path.basename(file)}"
                )
            seen_raw.add(weight_name)
            mapped_name = _map_weight_name(weight_name)
            if mapped_name is None:
                continue
            param_name, shard_id, direct_fused = _resolve_weight_target(
                mapped_name,
                packed_modules_mapping,
                fused_targets,
            )
            try:
                param = model.get_parameter(param_name)
            except AttributeError as exc:
                raise RuntimeError(
                    f"Unexpected checkpoint weight {weight_name!r} "
                    f"(resolved to {param_name!r})"
                ) from exc
            weight = f.get_tensor(weight_name)
            if direct_fused:
                # A checkpoint may already contain Zipage's fused layout.
                # Its whole tensor must match the parameter shape directly.
                if tuple(param.shape) != tuple(weight.shape):
                    raise RuntimeError(
                        f"Fused checkpoint weight {weight_name!r} has shape "
                        f"{tuple(weight.shape)}, expected {tuple(param.shape)}"
                    )
                param.data.copy_(weight)
                tracker.mark(param_name, None)
                continue
            if shard_id is not None:
                weight_loader = getattr(param, "weight_loader", None)
                if weight_loader is None:
                    raise RuntimeError(
                        f"Parameter {param_name!r} has no shard weight loader"
                    )
                weight_loader(param, weight, shard_id)
                tracker.mark(param_name, shard_id)
                continue
            weight_loader = getattr(
                param, "weight_loader", default_weight_loader
            )
            weight_loader(param, weight)
            tracker.mark(param_name, None)
    print(
        f"[zipage] loaded shard {file_idx}/{num_files} in "
        f"{time.perf_counter() - start:.1f}s",
        flush=True,
    )


def _validate_loaded_weights(model, packed_modules_mapping, tracker):
    target_shards = {}
    for target, shard_id in packed_modules_mapping.values():
        target_shards.setdefault(target, set()).add(shard_id)
    params = dict(model.named_parameters())
    expected = {}
    for name in params:
        if name.startswith(_SKIP_PREFIXES):
            continue
        parts = name.split(".")
        module_name = parts[-2] if len(parts) >= 2 else ""
        shards = target_shards.get(module_name)
        expected[name] = set(shards) if shards else {None}
    missing = []
    covered = set()
    for name, needed in expected.items():
        if name in tracker.full:
            covered.add(name)
            continue
        got = tracker.partial.get(name, set())
        if needed - got:
            missing.append((name, needed - got))
        else:
            covered.add(name)
    if missing:
        covered_ptrs = {
            params[name].data_ptr() for name in covered
        }
        remaining = []
        for name, absent in missing:
            # Tied embeddings share storage with a fully loaded parameter and
            # may legitimately have no separate checkpoint entry (lm_head).
            if params[name].data_ptr() in covered_ptrs:
                continue
            remaining.append(
                (name, sorted(str(shard) for shard in absent))
            )
        if remaining:
            raise RuntimeError(f"Missing model weights: {remaining}")


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    files, _ = resolve_checkpoint_files(path)
    fused_targets = {
        target for target, _ in packed_modules_mapping.values()
    }
    tracker = _WeightTracker()
    seen_raw = set()
    for idx, file in enumerate(files, 1):
        _load_shard(
            model,
            packed_modules_mapping,
            file,
            idx,
            len(files),
            tracker=tracker,
            seen_raw=seen_raw,
            fused_targets=fused_targets,
        )
    _validate_loaded_weights(model, packed_modules_mapping, tracker)
