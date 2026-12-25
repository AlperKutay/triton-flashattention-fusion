"""Fused attention forward pass in Triton, plus the two baselines.

Tensors are FP16 with shape (heads, N, d), where heads = batch * n_heads.
Tile sizes, warps and stages are always given by hand; there is no autotuner.
"""
import math
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.nn.attention import SDPBackend, sdpa_kernel


@dataclass(frozen=True)
class Config:
    br: int          # query rows per program
    bc: int          # key/value rows per loop step
    num_warps: int
    num_stages: int = 2


@triton.jit
def fused_attention_kernel(Q, K, V, O, scale, N,
                           D: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr,
                           CAUSAL: tl.constexpr):
    # program_id(0) runs fastest, so query blocks of one head are launched
    # together and can share that head's K and V in the L2.
    i = tl.program_id(0)
    head = tl.program_id(1)
    base = head * N * D
    rows = i * BR + tl.arange(0, BR)
    dims = tl.arange(0, D)

    q_off = base + rows[:, None] * D + dims[None, :]
    q = tl.load(Q + q_off)

    m = tl.full([BR], float("-inf"), tl.float32)     # running row max
    l = tl.zeros([BR], tl.float32)                   # running row sum
    acc = tl.zeros([BR, D], tl.float32)

    end = (i + 1) * BR if CAUSAL else N              # causal: stop at the diagonal
    for j in range(0, end, BC):
        cols = j + tl.arange(0, BC)
        k = tl.load(K + base + dims[:, None] + cols[None, :] * D)     # D x BC
        v = tl.load(V + base + cols[:, None] * D + dims[None, :])     # BC x D
        s = tl.dot(q, k, out_dtype=tl.float32) * scale
        if CAUSAL:
            s = tl.where(cols[None, :] <= rows[:, None], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)
        l = l * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v, out_dtype=tl.float32)
        m = m_new

    tl.store(O + q_off, (acc / l[:, None]).to(tl.float16))


def fused_attention(q, k, v, cfg, causal=False):
    """Run the Triton kernel. Returns (output, compiled kernel)."""
    heads, n, d = q.shape
    assert n % cfg.br == 0 and n % cfg.bc == 0, "N must be a multiple of Br and Bc"
    assert all(t.dtype == torch.float16 and t.is_contiguous() and t.shape == q.shape
               for t in (q, k, v))
    out = torch.empty_like(q)
    kernel = fused_attention_kernel[(n // cfg.br, heads)](
        q, k, v, out, 1.0 / math.sqrt(d), n,
        D=d, BR=cfg.br, BC=cfg.bc, CAUSAL=causal,
        num_warps=cfg.num_warps, num_stages=cfg.num_stages)
    return out, kernel


@lru_cache(maxsize=1)
def future_mask(n):
    """Built once per N, so that making the mask is not part of the run time."""
    return torch.ones(n, n, dtype=torch.bool, device="cuda").triu(1)


def unfused_attention(q, k, v, causal=False):
    """Baseline 1: separate QK^T, softmax and PV, with full N x N matrices."""
    # Scale Q, not S: scaling S would be one more pass over an N x N matrix.
    s = (q / math.sqrt(q.shape[-1])) @ k.transpose(-1, -2)
    if causal:
        s.masked_fill_(future_mask(q.shape[1]), float("-inf"))
    return torch.softmax(s, -1) @ v


def sdpa_flash(q, k, v, causal=False):
    """Baseline 2: PyTorch SDPA, forced onto the FlashAttention backend."""
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=causal)[0]


def reference_fp32(q, k, v, causal=False, chunk=1024):
    """FP32 reference, computed a few query rows at a time to save memory."""
    q, k, v = q.float(), k.float(), v.float()
    n, out = q.shape[1], torch.empty_like(q)
    keys = torch.arange(n, device=q.device)
    for a in range(0, n, chunk):
        s = q[:, a:a + chunk] @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        if causal:
            s.masked_fill_(keys[None, :] > keys[a:a + chunk, None], float("-inf"))
        out[:, a:a + chunk] = torch.softmax(s, -1) @ v
    return out
