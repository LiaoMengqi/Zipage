import pytest
import torch

from zipage.kernel.linear_redudancy_score import linear_redudancy_score


cuda_available = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not cuda_available, reason="CUDA required")


def test_linear_redundancy_is_compression_default():
    from zipage.config import CompressionConfig

    compression = CompressionConfig()
    assert compression.linear_redundancy is True
    assert compression.lightning_redundancy is False


def test_linear_redundancy_matches_dsa_formula():
    torch.manual_seed(0)
    layers, blocks, bs, heads, dim = 2, 8, 16, 2, 32
    key_cache = torch.randn(
        layers, blocks, bs, heads, dim, device="cuda", dtype=torch.float32
    )
    block_table = torch.tensor(
        [[2, 5, -9], [1, -4, -1]], device="cuda", dtype=torch.int32
    )
    temperature = 0.4
    logits, probs = linear_redudancy_score(
        key_cache, block_table, temperature=temperature, return_logits=True
    )
    ref_logits = torch.full_like(logits, float("-inf"))
    for b in range(2):
        valid_keys = []
        valid_meta = []
        for bi in range(3):
            raw = int(block_table[b, bi])
            if raw == -1:
                continue
            bid = raw if raw >= 0 else -raw - 2
            k = key_cache[:, bid].float().transpose(1, 2)  # [L,H,BS,D]
            valid_keys.append(k)
            valid_meta.append((b, bi))
        keys = torch.cat(valid_keys, dim=2)  # [L,H,N,D]
        u = keys / keys.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        total = u.sum(dim=2, keepdim=True)
        score = (u * total).sum(-1) - (u * u).sum(-1)
        offset = 0
        for bi in range(3):
            raw = int(block_table[b, bi])
            if raw == -1:
                continue
            ref_logits[:, b, :, bi, :] = score[:, :, offset : offset + bs]
            offset += bs
    torch.testing.assert_close(logits, ref_logits, atol=2e-4, rtol=2e-4)
    seq_len = (block_table != -1).sum(dim=1) * bs
    ref_probs = ref_logits.reshape(2, 2, 2, -1)
    ref_probs = ref_probs / (temperature * seq_len.unsqueeze(-1).unsqueeze(-1))
    ref_probs = ref_probs.softmax(dim=-1).reshape_as(probs)
    torch.testing.assert_close(probs, ref_probs, atol=2e-5, rtol=2e-5)


def test_block_local_linear_redundancy_matches_dsa_selection_block():
    torch.manual_seed(3)
    layers, blocks, bs, heads, dim = 2, 8, 16, 2, 32
    key_cache = torch.randn(
        layers, blocks, bs, heads, dim, device="cuda", dtype=torch.float32
    )
    block_table = torch.tensor(
        [[2, 5, -9], [1, -4, -1]], device="cuda", dtype=torch.int32
    )
    block_r = 8
    temperature = 0.4
    logits, probs = linear_redudancy_score(
        key_cache,
        block_table,
        temperature=temperature,
        return_logits=True,
        block_r=block_r,
    )
    ref_logits = torch.full_like(logits, float("-inf"))
    for b in range(2):
        for bi in range(3):
            raw = int(block_table[b, bi])
            if raw == -1:
                continue
            bid = raw if raw >= 0 else -raw - 2
            for start in range(0, bs, block_r):
                k = key_cache[:, bid, start:start + block_r].float()
                k = k.transpose(1, 2)  # [L,H,r,D]
                u = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                score = (u * u.sum(dim=2, keepdim=True)).sum(-1) - (
                    u * u
                ).sum(-1)
                ref_logits[:, b, :, bi, start:start + block_r] = score
    torch.testing.assert_close(logits, ref_logits, atol=2e-4, rtol=2e-4)
    seq_len = (block_table != -1).sum(dim=1) * bs
    ref_probs = ref_logits.reshape(2, 2, 2, -1)
    ref_probs = ref_probs / (
        temperature * seq_len.unsqueeze(-1).unsqueeze(-1)
    )
    ref_probs = ref_probs.softmax(dim=-1).reshape_as(probs)
    torch.testing.assert_close(probs, ref_probs, atol=2e-5, rtol=2e-5)
