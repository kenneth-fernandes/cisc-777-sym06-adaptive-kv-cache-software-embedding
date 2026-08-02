"""The Reader -- attention that consumes quantized blocks without rebuilding the cache.

THE COMPONENT THIS REPLACES
----------------------------
`SwitchableKVCache._assemble()` must hand PyTorch's standard attention routine
full-precision keys and values, because that routine cannot read 8-bit or 4-bit storage.
So on every forward pass the entire cache is expanded back to 16-bit floating point,
handed over, and discarded.

That single fact is why compressed storage made decoding slower rather than faster in the
measured run:

    Llama-3.2-3B    FP16 9.15 tok/s    INT8 4.28 (0.47x)    INT4 1.55 (0.17x)

Low-bit storage added unpacking work and saved no data movement at all, because the full
FP16 copy was rebuilt regardless.

WHAT THIS DOES INSTEAD
-----------------------
`fused_attention` walks the cache a GROUP of blocks at a time, expanding only that group,
folding it into a running softmax, and releasing it before the next group. The full cache
is never materialised at full precision.

The arithmetic is the online-softmax formulation from FlashAttention, which lets a softmax
be computed in pieces without ever holding all the scores:

    m   running maximum score          (for numerical stability)
    l   running sum of exponentials    (the softmax denominator)
    acc running weighted sum of values (the numerator)

For each group, the running state is rescaled by exp(m_old - m_new) before the new
contribution is added, which makes the result identical to a single full-length softmax.
`test_reader_matches_reference` in the self-test asserts that identity numerically.

SCOPE -- READ THIS BEFORE QUOTING ANY NUMBER FROM IT
-----------------------------------------------------
This measures the ATTENTION STEP, not end-to-end generation. Swapping it into a Hugging
Face model requires patching `LlamaAttention.forward`, which differs between Transformers
versions and would put the whole notebook at risk of breaking on an upgrade.

Measuring the attention step directly answers the question that matters -- does reading
compressed blocks avoid the full-precision rebuild, and what does that cost or save --
without that fragility. Any figure from here is a component-level result and must be
labelled as such. It is NOT an end-to-end tokens-per-second claim.
"""
from __future__ import annotations

import math
import time

import torch

from .core import dequantize, reset_peak, used_bytes


@torch.no_grad()
def fused_attention(query: torch.Tensor, key_blocks: list, value_blocks: list,
                    residual_k: torch.Tensor | None = None,
                    residual_v: torch.Tensor | None = None,
                    group: int = 8, scale: float | None = None) -> torch.Tensor:
    """Attention over quantized blocks, expanding only `group` blocks at a time.

    query        [batch, heads, queries, head_dim], full precision
    key_blocks   list of QTensor, each covering block_size tokens
    value_blocks list of QTensor, matching key_blocks
    residual_k/v full-precision tail not yet committed to a block, or None
    group        blocks expanded per iteration. Peak extra memory is O(group x block).

    Returns [batch, heads, queries, head_dim].
    """
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    device, dtype = query.device, torch.float32
    b, h, q, d = query.shape
    qf = query.to(dtype)

    # Online-softmax state. Starting the maximum at -inf makes the first rescale a no-op.
    m = torch.full((b, h, q, 1), float("-inf"), device=device, dtype=dtype)
    l = torch.zeros((b, h, q, 1), device=device, dtype=dtype)
    acc = torch.zeros((b, h, q, d), device=device, dtype=dtype)

    def absorb(k_chunk: torch.Tensor, v_chunk: torch.Tensor):
        nonlocal m, l, acc
        s = torch.matmul(qf, k_chunk.to(dtype).transpose(-1, -2)) * scale
        m_new = torch.maximum(m, s.amax(dim=-1, keepdim=True))
        alpha = torch.exp(m - m_new)            # rescales everything accumulated so far
        p = torch.exp(s - m_new)
        l = l * alpha + p.sum(dim=-1, keepdim=True)
        acc = acc * alpha + torch.matmul(p, v_chunk.to(dtype))
        m = m_new

    for start in range(0, len(key_blocks), group):
        ks = [dequantize(x) for x in key_blocks[start:start + group]]
        vs = [dequantize(x) for x in value_blocks[start:start + group]]
        if not ks:
            continue
        absorb(torch.cat(ks, dim=-2), torch.cat(vs, dim=-2))
        del ks, vs                               # release before the next group

    if residual_k is not None and residual_k.shape[-2] > 0:
        absorb(residual_k, residual_v)

    return (acc / l.clamp(min=1e-30)).to(query.dtype)


@torch.no_grad()
def reference_attention(query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
                        scale: float | None = None) -> torch.Tensor:
    """The current path: one full-precision cache, one softmax over all of it.

    This is what `_assemble()` plus PyTorch's attention routine actually do, written out
    so the Reader can be compared against it on identical inputs.
    """
    if scale is None:
        scale = 1.0 / math.sqrt(query.shape[-1])
    s = torch.matmul(query.float(), keys.float().transpose(-1, -2)) * scale
    return torch.matmul(s.softmax(dim=-1), values.float()).to(query.dtype)


def _peak_extra(fn) -> tuple:
    """Run `fn`, returning (result, peak extra bytes above the pre-call baseline)."""
    if not torch.cuda.is_available():
        return fn(), 0
    torch.cuda.synchronize()
    reset_peak()
    base, _ = used_bytes()
    out = fn()
    torch.cuda.synchronize()
    _, peak = used_bytes()
    return out, max(0, peak - base)


@torch.no_grad()
def compare_paths(cache, layer_idx: int = 0, n_queries: int = 1, group: int = 8,
                  repeats: int = 5) -> dict:
    """Measure both attention paths on the SAME cache, and check they agree.

    Reports, for each path, median milliseconds per call and peak extra memory. The
    agreement figure matters most: a faster path that computes a different answer is not
    a faster path.
    """
    kb, vb = cache._kb[layer_idx], cache._vb[layer_idx]
    rk, rv = cache._kr[layer_idx], cache._vr[layer_idx]
    if not kb:
        raise ValueError("cache has no committed blocks; feed it more tokens first")

    probe = dequantize(kb[0])
    b, h, _, d = probe.shape
    query = torch.randn(b, h, n_queries, d, device=probe.device, dtype=probe.dtype)
    del probe

    # --- current path: rebuild the whole cache at full precision, then one softmax ----
    def rebuild_then_attend():
        keys, values = cache._assemble(layer_idx)
        return reference_attention(query, keys, values)

    ref_out, ref_peak = _peak_extra(rebuild_then_attend)

    # --- Reader: expand a group of blocks at a time ----------------------------------
    def read_blocks():
        return fused_attention(query, kb, vb, rk, rv, group=group)

    rdr_out, rdr_peak = _peak_extra(read_blocks)

    diff = (rdr_out.float() - ref_out.float())
    rel = (diff.norm() / ref_out.float().norm().clamp(min=1e-30)).item()
    cos = torch.nn.functional.cosine_similarity(
        rdr_out.float().flatten(), ref_out.float().flatten(), dim=0).item()

    def timed(fn):
        for _ in range(2):
            fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1e3)
        samples.sort()
        return samples[len(samples) // 2]

    return dict(
        seq_len=cache.get_seq_length(), nbits=cache.nbits, blocks=len(kb), group=group,
        rebuild_ms=round(timed(rebuild_then_attend), 3),
        reader_ms=round(timed(read_blocks), 3),
        rebuild_peak_mb=round(ref_peak / 1e6, 2),
        reader_peak_mb=round(rdr_peak / 1e6, 2),
        memory_saving=(round(ref_peak / rdr_peak, 2) if rdr_peak > 0 else None),
        speed_ratio=None,          # filled by the caller once both timings are known
        rel_error=rel, cosine=cos,
        agrees=bool(rel < 2e-2 and cos > 0.999),
    )
