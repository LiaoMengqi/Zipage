import json
import os

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from zipage.utils.loader import load_model


class _Packed(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(6, 2))
        self.weight.weight_loader = self._load

    def _load(self, param, loaded_weight, shard_id):
        offsets = {"q": 0, "k": 2, "v": 4}
        offset = offsets[shard_id]
        param.data[offset : offset + 2].copy_(loaded_weight)


class _FakeModel(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
    }

    def __init__(self):
        super().__init__()
        self.qkv_proj = _Packed()


def _write(path, tensors):
    save_file(tensors, path)


def test_loader_rejects_missing_packed_shard(tmp_path):
    path = str(tmp_path)
    _write(
        os.path.join(path, "model.safetensors"),
        {
            "q_proj.weight": torch.ones(2, 2),
            "k_proj.weight": torch.full((2, 2), 2.0),
        },
    )
    with pytest.raises(RuntimeError, match="Missing model weights"):
        load_model(_FakeModel(), path)


def test_loader_loads_all_packed_shards(tmp_path):
    path = str(tmp_path)
    _write(
        os.path.join(path, "model.safetensors"),
        {
            "q_proj.weight": torch.ones(2, 2),
            "k_proj.weight": torch.full((2, 2), 2.0),
            "v_proj.weight": torch.full((2, 2), 3.0),
        },
    )
    model = _FakeModel()
    load_model(model, path)
    assert model.qkv_proj.weight[:2].tolist() == [[1, 1], [1, 1]]
    assert model.qkv_proj.weight[2:4].tolist() == [[2, 2], [2, 2]]
    assert model.qkv_proj.weight[4:].tolist() == [[3, 3], [3, 3]]


def test_loader_rejects_duplicate_weights_without_index(tmp_path):
    path = str(tmp_path)
    _write(
        os.path.join(path, "a.safetensors"),
        {
            "q_proj.weight": torch.ones(2, 2),
            "k_proj.weight": torch.ones(2, 2),
            "v_proj.weight": torch.ones(2, 2),
        },
    )
    _write(
        os.path.join(path, "b.safetensors"),
        {"q_proj.weight": torch.full((2, 2), 9.0)},
    )
    with pytest.raises(RuntimeError, match="Duplicate checkpoint weight"):
        load_model(_FakeModel(), path)


def test_loader_uses_index_and_ignores_stale_safetensors(tmp_path):
    path = str(tmp_path)
    _write(
        os.path.join(path, "model-00001-of-00001.safetensors"),
        {
            "q_proj.weight": torch.ones(2, 2),
            "k_proj.weight": torch.ones(2, 2),
            "v_proj.weight": torch.ones(2, 2),
        },
    )
    _write(
        os.path.join(path, "model.safetensors"),
        {"q_proj.weight": torch.full((2, 2), 9.0)},
    )
    with open(
        os.path.join(path, "model.safetensors.index.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                "weight_map": {
                    "q_proj.weight": "model-00001-of-00001.safetensors",
                    "k_proj.weight": "model-00001-of-00001.safetensors",
                    "v_proj.weight": "model-00001-of-00001.safetensors",
                }
            },
            f,
        )
    model = _FakeModel()
    load_model(model, path)
    assert model.qkv_proj.weight[:2].tolist() == [[1, 1], [1, 1]]


def test_loader_accepts_already_fused_checkpoint_weights(tmp_path):
    path = str(tmp_path)
    weight = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    _write(
        os.path.join(path, "model.safetensors"),
        {"qkv_proj.weight": weight},
    )
    model = _FakeModel()
    load_model(model, path)
    assert torch.equal(model.qkv_proj.weight, weight)


def test_loader_allows_tied_embedding_missing_lm_head(tmp_path):
    path = str(tmp_path)
    _write(
        os.path.join(path, "model.safetensors"),
        {"embed": torch.ones(2, 3)},
    )

    class TiedModel(nn.Module):
        packed_modules_mapping = {}

        def __init__(self):
            super().__init__()
            self.embed = nn.Parameter(torch.empty(2, 3))
            self.lm_head = nn.Parameter(torch.empty(2, 3))
            self.lm_head.data = self.embed.data

    model = TiedModel()
    load_model(model, path)
    assert model.embed.tolist() == [[1, 1, 1], [1, 1, 1]]
