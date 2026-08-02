"""Answer-quality measurement -- the gap that mattered most.

The study measured how much memory shrinking the notes saves and how far the model can
get before crashing. It never measured whether the ANSWERS get worse. The stated
objective says "preserving task accuracy", and the adaptive claim is that it "retains
quality early", so both rested on an argument about storage rather than on evidence.

Two levels, deliberately:

    kv_drift()     seconds. How far quantization moves the attention output. Cheap
                   enough to record for every configuration in a sweep.
    perplexity()   minutes. Teacher-forced perplexity on real text, run through the
                   actual cache. This is the number that gates which precisions the
                   system is allowed to use.

`derive_quality_floor` turns those measurements into the `quality_floor` the controller
consumes, so the safety rule is set by evidence instead of being hard-coded to the bottom
of the ladder -- which is what made it inert in earlier runs.
"""
from __future__ import annotations

import math

import torch

from .core import CHANNEL, TOKEN, dequantize, quantize

from . import corpus


def load_text(n_chars: int = 120_000, seed: int = 0) -> tuple:
    """Text for the accuracy measurement. See kvlab/corpus.py for why this is not trivial.

    Returns (text, source_label, is_real_prose).
    """
    return corpus.load_text(n_chars, seed)


@torch.no_grad()
def kv_drift(k: torch.Tensor, v: torch.Tensor, nbits: int,
             k_axis: str = CHANNEL, v_axis: str = TOKEN, n_queries: int = 8) -> dict:
    """How far quantized keys/values move the ATTENTION OUTPUT, not just the stored bytes.

    Comparing stored tensors would be misleading: softmax can amplify or absorb
    quantization error, so the only error that matters is the one that survives to the
    output the model actually consumes.
    """
    if nbits == 16:
        return dict(attn_rel_l2=0.0, attn_cosine=1.0)
    b, h, s, d = k.shape
    q = torch.randn(b, h, n_queries, d, dtype=k.dtype, device=k.device)
    scale = 1.0 / math.sqrt(d)

    def attend(kk, vv):
        logits = torch.einsum("bhqd,bhsd->bhqs", q.float(), kk.float()) * scale
        return torch.einsum("bhqs,bhsd->bhqd", logits.softmax(-1), vv.float())

    ref = attend(k, v)
    got = attend(dequantize(quantize(k, nbits, k_axis)),
                 dequantize(quantize(v, nbits, v_axis)))
    return dict(
        attn_rel_l2=((got - ref).norm() / ref.norm().clamp(min=1e-12)).item(),
        attn_cosine=torch.nn.functional.cosine_similarity(
            got.flatten(), ref.flatten(), dim=0).item())


@torch.no_grad()
def perplexity(model, tokenizer, text: str, cache_factory, seq_len: int = 4096,
               stride: int = 512) -> float:
    """Teacher-forced perplexity with the text held in a given cache configuration.

    `cache_factory()` returns a fresh cache, so the same passage can be scored under
    FP16, INT8 and INT4 storage and compared directly. Lower is better.

    The text is fed in `stride`-sized chunks through the transformer body, exactly as the
    real experiments do, so the perplexity reflects the same code path the memory results
    came from rather than a separate idealised one.
    """
    from .runtime import _body, _call_body

    dev = next(model.parameters()).device
    ids = tokenizer(text, return_tensors="pt").input_ids.to(dev)
    if ids.shape[1] < seq_len + 1:
        ids = ids.repeat(1, math.ceil((seq_len + 1) / max(ids.shape[1], 1)))
    ids = ids[:, :seq_len + 1]

    cache, body = cache_factory(), _body(model)
    total_nll, total_tok = 0.0, 0
    for start in range(0, seq_len, stride):
        piece = ids[:, start:start + stride]
        if piece.shape[1] < 2:
            break
        out = _call_body(body, piece, cache, past_len=start)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        logits = model.lm_head(hidden).float()
        target = ids[:, start + 1:start + 1 + piece.shape[1]]
        n = min(logits.shape[1], target.shape[1])
        if n < 1:
            break
        nll = torch.nn.functional.cross_entropy(
            logits[:, :n].reshape(-1, logits.shape[-1]),
            target[:, :n].reshape(-1), reduction="sum")
        total_nll += nll.item()
        total_tok += n * piece.shape[0]
        del out, hidden, logits
    del cache
    return math.exp(total_nll / max(total_tok, 1))


def describe_perplexity(p: float) -> str:
    """Perplexity stated in words rather than as a bare number.

    Perplexity is not merely 'a quality score' -- it is, by definition, the effective
    number of equally-likely next words the model was choosing between. A perplexity of
    12 means the model was as uncertain as if picking uniformly among twelve candidates.
    Saying so turns an opaque figure into one a reader can check against intuition:
    a value near 1 means the text was memorised, and a value in the thousands means the
    input was not really language.
    """
    if p < 1.5:
        return f"~{p:.1f} choices (reciting memorised text)"
    if p < 5:
        return f"~{p:.0f} choices (very predictable text)"
    if p < 30:
        return f"~{p:.0f} choices (normal for real prose)"
    if p < 200:
        return f"~{p:.0f} choices (model is struggling)"
    return f"~{p:.0f} choices (not natural language for this tokenizer)"


def quality_cost(ppl: dict, nbits: int) -> float:
    """Percentage by which storing at `nbits` raises perplexity above full precision.

    This is the number the decision actually turns on. 'Perplexity 13.11' means nothing
    on its own; 'INT4 costs 5.6% more uncertainty than FP16' is directly comparable
    against the budget the Quality Guard enforces.
    """
    base = ppl.get(16)
    if not base:
        return float("nan")
    return (ppl[nbits] - base) / base * 100


def guard_verdict(ppl: dict, text: str, window_chars: int,
                  tolerance: float = 0.02, is_real_prose: bool = True) -> dict:
    """Run the Quality Guard AND judge whether its input was fit to be judged on.

    This exists because the first accuracy run produced a clean-looking verdict from
    text the model had memorised. A guard that cannot fail is not a guard, so the
    corpus and the full-precision score are both checked before any floor is trusted.
    """
    assessment = corpus.assess_corpus(text, window_chars)
    plausible, why = corpus.perplexity_is_plausible(ppl.get(16, 0.0))
    floor, rows = derive_quality_floor(ppl, tolerance)
    trustworthy = bool(assessment["adequate"] and plausible and is_real_prose)
    reasons = []
    if not assessment["adequate"]:
        reasons.append(f"corpus repeats {assessment['repeats_in_window']}x inside the "
                       f"scored window (needs ratio >= 0.95, got "
                       f"{assessment['repetition_ratio']})")
    if not plausible:
        reasons.append(why)
    if not is_real_prose:
        reasons.append("synthetic text was used; treat the verdict as indicative only")
    return dict(floor=floor, rows=rows, assessment=assessment,
                plausible=plausible, trustworthy=trustworthy,
                reasons=reasons, tolerance=tolerance)


def derive_quality_floor(ppl: dict, tolerance: float = 0.02) -> tuple:
    """Lowest precision whose perplexity stays within `tolerance` of full precision.

    This is what makes the safety rule real. Hard-coding `quality_floor=4` sets the limit
    to the bottom of the ladder, so it can never refuse anything -- the component exists
    but is inert. Deriving it from measured perplexity means a precision that genuinely
    damages answers is excluded, and the exclusion is evidence-based.

    Returns (floor_nbits, table) where table has one row per precision for reporting.
    """
    base = ppl.get(16)
    rows, floor = [], 16
    for nb in (16, 8, 4):
        if nb not in ppl:
            continue
        delta = (ppl[nb] - base) / base * 100 if base else float("nan")
        ok = base is not None and (ppl[nb] - base) / base <= tolerance
        rows.append(dict(nbits=nb, perplexity=round(ppl[nb], 4),
                         vs_fp16_pct=round(delta, 2), admissible=bool(ok)))
        if ok:
            floor = nb
    return floor, rows


def outlier_profile(x: torch.Tensor) -> dict:
    """How much a single channel dominates -- the reason keys want a per-channel scale.

    A high ratio means one channel is far larger than the rest, so a per-token scale
    (shared across all channels of a token) would be destroyed by it. This is KIVI's
    finding, and measuring it justifies the axis choice rather than asserting it.
    """
    per_channel_max = x.float().abs().amax(dim=(0, 1, 2))
    med = per_channel_max.median().clamp(min=1e-12)
    return dict(max_over_median=(per_channel_max.max() / med).item(),
                p99_over_median=(per_channel_max.quantile(0.99) / med).item())
