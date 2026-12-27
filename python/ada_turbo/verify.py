"""Greedy verification with fixed-size outputs suitable for CUDA graph replay."""
import torch


def verify_greedy(draft: torch.Tensor, logits: torch.Tensor, *, eos_id: int | None = None):
    """Return (token IDs padded with -1, committed length) on the input device.

    Row i must contain the target scores after the accepted history and
    draft[:i]. The final row supplies a bonus prediction for a perfect draft.
    The caller owns any KV cache rollback, generation limit and stopping rules.
    """
    if draft.ndim != 1 or draft.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a vector of int32 or int64 draft IDs")
    if (logits.ndim != 2 or logits.shape[0] != draft.numel() + 1 or not logits.shape[1]
            or not logits.is_floating_point() or logits.device != draft.device):
        raise ValueError("Expected [draft length + 1, vocabulary] floating-point logits on the draft device")
    if eos_id is not None and not (0 <= eos_id < logits.shape[1]):
        raise ValueError("EOS must be a token in the vocabulary")

    target = logits.argmax(dim=1)
    matched = target[:-1] == draft
    if eos_id is not None:
        matched.logical_and_(draft != eos_id)
    # Position zero is always valid. Each subsequent prediction is valid
    # only if every preceding token matched and none ended the sequence.
    valid = torch.cat((matched.new_ones(1), matched)).cumprod(0)
    return target.masked_fill(valid == 0, -1), valid.sum()
