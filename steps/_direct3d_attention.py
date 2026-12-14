"""Packed attention for the pinned Direct3D runtime, using PyTorch's native kernels."""

from itertools import pairwise

import torch
from torch.nn.functional import scaled_dot_product_attention

try:
    from torch.nn.attention.varlen import varlen_attn
except ImportError:
    varlen_attn = None


def attention_backend(device) -> str:
    """Torch 2.11's variable-length FlashAttention supports Ampere and later CUDA GPUs."""
    device = torch.device(device)
    native = (
        device.type == "cuda"
        and varlen_attn is not None
        and torch.backends.cuda.is_flash_attention_available()
        and torch.cuda.get_device_capability(device)[0] >= 8
    )
    return "pytorch_varlen" if native else "pytorch_sdpa"


def _sdpa(q, k, v, mask=None):
    return scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
    ).transpose(1, 2)


def flash_attn_qkvpacked_func(qkv):
    return _sdpa(*qkv.unbind(2))


def flash_attn_varlen_kvpacked_func(q, kv, cq, ck, max_q, max_k):
    k, v = kv.unbind(1)
    # Single-image inference: cross-attention has one full sequence. No padding or host sync.
    if len(cq) == 2:
        return _sdpa(q[None], k[None], v[None])[0]
    if attention_backend(q.device) == "pytorch_varlen":
        return varlen_attn(q, k, v, cq, ck, max_q, max_k)
    qs, ks = cq.tolist(), ck.tolist()
    return torch.cat(
        [
            _sdpa(q[None, a:b], k[None, c:d], v[None, c:d])[0]
            for (a, b), (c, d) in zip(pairwise(qs), pairwise(ks), strict=True)
        ]
    )


def flash_attn_varlen_qkvpacked_func(qkv, offsets, longest):
    if attention_backend(qkv.device) == "pytorch_varlen":
        return varlen_attn(*qkv.unbind(1), offsets, offsets, longest, longest)
    # Some Windows builds lack the variable-length CUDA kernel. Group sparse windows
    # into power-of-two buckets. Mask every padded key, discard padded queries.
    buckets = {}
    starts = offsets.tolist()
    for a, b in pairwise(starts):
        width = 1 << (b - a - 1).bit_length()
        buckets.setdefault(width, []).append((a, b - a))
    out = torch.empty_like(qkv[:, 0])
    for width, spans in buckets.items():
        cols = torch.arange(width, device=qkv.device)
        batch = max(1, 8192 // width)
        for i in range(0, len(spans), batch):
            first, lengths = torch.tensor(spans[i : i + batch], device=qkv.device).unbind(1)
            valid = cols < lengths[:, None]
            indices = (first[:, None] + cols).masked_fill(~valid, 0)
            values = _sdpa(*qkv[indices].unbind(2), mask=valid[:, None, None, :])
            out[indices[valid]] = values[valid]
    return out
