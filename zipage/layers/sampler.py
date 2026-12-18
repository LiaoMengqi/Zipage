import torch
from torch import nn
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

from zipage.kernel.sampling import sample_logits


def _sample_probs_cpu(probs: torch.Tensor) -> torch.Tensor:
    # Match the GPU Gumbel path: float64 exponential noise avoids the old
    # 1e-10 clamp that truncated the upper tail and made rare tokens
    # unreachable on the CPU path.
    noise = torch.empty_like(probs, dtype=torch.float64).exponential_(1)
    noise.clamp_min_(torch.finfo(torch.float64).tiny)
    return probs.to(torch.float64).div(noise).argmax(dim=-1)


class Sampler(nn.Module):

    def __init__(self, repetition_penalty: float = 1.0):
        super().__init__()
        if repetition_penalty != 1.0:
            self.repetition_penalty_processor = RepetitionPenaltyLogitsProcessor(
                repetition_penalty
            )
        else:
            self.repetition_penalty_processor = None
        self._seed = 1
        self._sample_ws = {}

    @torch.compile
    def calculate_probs(self, logits: torch.Tensor, temperatures: torch.Tensor):
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)
        return probs

    @torch.compile
    def calculate_entropy(self, probs: torch.Tensor):
        return -torch.sum(probs * torch.log(probs + 1e-6), dim=-1)

    @torch.compile
    def sample(self, probs: torch.Tensor):
        return _sample_probs_cpu(probs)

    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        past_tokens: torch.Tensor = None,
        greedy: bool = False,
        past_token_lengths: torch.Tensor = None,
    ):
        """
        logits: [batch, vocab_size]
        temperatures: [batch]
        past_tokens: [batch, prev_seq_len] or None
        """
        if past_tokens is not None and self.repetition_penalty_processor is not None:
            if past_tokens.numel() > 0:
                if past_token_lengths is None:
                    logits = self.repetition_penalty_processor(past_tokens, logits)
                else:
                    valid_rows = past_token_lengths > 0
                    if bool(valid_rows.all()):
                        logits = self.repetition_penalty_processor(
                            past_tokens, logits
                        )
                    elif bool(valid_rows.any()):
                        logits = logits.clone()
                        logits[valid_rows] = self.repetition_penalty_processor(
                            past_tokens[valid_rows], logits[valid_rows]
                        )
        if greedy:
            return logits.argmax(dim=-1)
        if logits.is_cuda:
            self._seed = (self._seed * 1103515245 + 12345) & 0x7FFFFFFF
            rows, vocab = logits.shape
            key = (rows, vocab, logits.device)
            ws = self._sample_ws.get(key)
            if ws is None:
                num_blocks = (vocab + 4095) // 4096
                ws = (
                    torch.empty((rows,), dtype=torch.int64, device=logits.device),
                    torch.empty(
                        (rows, num_blocks),
                        dtype=torch.float32,
                        device=logits.device,
                    ),
                    torch.empty(
                        (rows, num_blocks),
                        dtype=torch.int64,
                        device=logits.device,
                    ),
                )
                self._sample_ws[key] = ws
            out, part_val, part_idx = ws
            return sample_logits(
                logits,
                temperatures,
                seed=self._seed,
                out=out,
                part_val=part_val,
                part_idx=part_idx,
            )
        temperatures_safe = temperatures.clamp_min(1e-8)
        probs = self.calculate_probs(logits, temperatures_safe)
        sample_tokens = self.sample(probs)
        greedy_rows = temperatures <= 1e-8
        if bool(greedy_rows.any()):
            sample_tokens = torch.where(
                greedy_rows, logits.argmax(dim=-1), sample_tokens
            )
        return sample_tokens
