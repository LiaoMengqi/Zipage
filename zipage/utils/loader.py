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


def _load_shard(model: nn.Module, packed_modules_mapping, file: str, file_idx: int, num_files: int):
    start = time.perf_counter()
    print(
        f"[zipage] loading weights shard {file_idx}/{num_files}: "
        f"{os.path.basename(file)} ...",
        flush=True,
    )
    with safe_open(file, "pt", "cpu") as f:
        for weight_name in f.keys():
            mapped_name = _map_weight_name(weight_name)
            if mapped_name is None:
                continue
            for k in packed_modules_mapping:
                if k in mapped_name:
                    v, shard_id = packed_modules_mapping[k]
                    param_name = mapped_name.replace(k, v)
                    param = model.get_parameter(param_name)
                    weight_loader = getattr(param, "weight_loader")
                    weight_loader(param, f.get_tensor(weight_name), shard_id)
                    break
            else:
                param = model.get_parameter(mapped_name)
                weight_loader = getattr(
                    param, "weight_loader", default_weight_loader
                )
                weight_loader(param, f.get_tensor(weight_name))
    print(
        f"[zipage] loaded shard {file_idx}/{num_files} in "
        f"{time.perf_counter() - start:.1f}s",
        flush=True,
    )


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    files = sorted(glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {path}")
    for idx, file in enumerate(files, 1):
        _load_shard(model, packed_modules_mapping, file, idx, len(files))
