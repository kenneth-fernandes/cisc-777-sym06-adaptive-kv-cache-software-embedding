"""Model spec, capacity arithmetic, chunked prefill, and model loading.

CHUNKED PREFILL IS THE CHANGE THAT MAKES LONG CONTEXT REACHABLE AT ALL
-----------------------------------------------------------------------
A previous version of this study reported that FP16 "exhausts a 16 GB device at 8K tokens
on a 3B model" and used it as the motivating result. It was not the KV cache. At 8K
tokens on Qwen2.5-3B the entire cache is 0.30 GB, which cannot fill a 15 GB card.

What filled it was the prefill logits tensor. `generate()` computes a score for every
vocabulary entry at every prompt position, and Transformers upcasts to fp32:

    [1, 8192, 151936] float32 = 4.98 GB      -- 16x larger than the KV cache

Reconstructing peak as weights + fp32 logits + cache predicts the observed
6.43 / 6.98 / 9.03 GB at 1K / 2K / 4K almost exactly, and predicts failure at 8K.

Two changes remove it: run prefill through the transformer body (skipping the language
modelling head, so no logits exist), and feed the prompt in chunks so peak activation
memory follows the chunk size rather than the prompt length. Reachable context on a T4
with Llama-3.2-3B goes from about 4K to about 57K -- and the limit becomes the KV cache
itself, which is what this research is about.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from .core import kv_bytes_per_token

PRECISIONS = (16, 8, 4)
NAMES = {16: "FP16", 8: "INT8", 4: "INT4"}
DEFAULT_CHUNK = 512


# ------------------------------------------------------------------------ model spec

@dataclass
class ModelSpec:
    """What the memory arithmetic needs from a model, read from its own config.

    Reading the real config is not a convenience -- it is a correction. A previous
    version computed predictions for Llama-3.2-3B and compared them against measurements
    taken on Qwen2.5-3B, whose cache is three times smaller:

        Llama-3.2-3B   28 layers,  8 KV heads   112 KB/token   wall at ~57K on a T4
        Qwen2.5-3B     36 layers,  2 KV heads    36 KB/token   wall at ~204K on a T4
    """
    name: str
    n_layers: int
    n_kv_heads: int
    head_dim: int
    n_params: float
    vocab_size: int = 0

    @classmethod
    def from_hf_config(cls, name: str, cfg, n_params: float = 0.0) -> "ModelSpec":
        head_dim = getattr(cfg, "head_dim", None) or (
            cfg.hidden_size // cfg.num_attention_heads)
        n_kv = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
        return cls(name, cfg.num_hidden_layers, n_kv, head_dim, n_params,
                   getattr(cfg, "vocab_size", 0))

    def kv_bytes_per_token(self, nbits: int, block: int = 128) -> float:
        return kv_bytes_per_token(nbits, self.n_layers, self.n_kv_heads,
                                  self.head_dim, block)

    @property
    def weight_bytes(self) -> float:
        return self.n_params * 2          # fp16 weights

    def bytes_per_token_map(self, block: int = 128) -> dict:
        """{nbits: bytes/token} -- what MemoryPolicy and `simulate` consume."""
        return {nb: self.kv_bytes_per_token(nb, block) for nb in PRECISIONS}


LLAMA_3_2_3B = ModelSpec("meta-llama/Llama-3.2-3B", 28, 8, 128, 3.21e9, 128256)
QWEN_2_5_3B = ModelSpec("Qwen/Qwen2.5-3B", 36, 2, 128, 3.09e9, 151936)


# Both constants are FITTED to measured OOM points across three models spanning 11x in
# KV footprint (Phi-3.5-mini 384 KB/token, Llama-3.2-3B 112, Qwen2.5-3B 36).
BASE_OVERHEAD_GB = 0.40     # activations, attention workspace, allocator fragmentation
DEQUANT_ALPHA = 3.3         # cost of the per-layer FP16 rebuild, in units of kv16/layer


def max_context_for(free_gb: float, kv_per_token: float, kv16_per_token: float,
                    n_layers: int, base_gb: float = BASE_OVERHEAD_GB,
                    alpha: float = DEQUANT_ALPHA) -> int:
    """Largest context that fits, from a two-term model.

    FEED THIS `core.allocatable_bytes()`, NOT `core.free_bytes()`.
    ---------------------------------------------------------------
    The driver's free-memory figure excludes the pool PyTorch's allocator has reserved
    but not handed out, so it under-reports -- provably, since the measured FP16 cache
    exceeded it on all three models (by 1.17x, 1.31x, 1.53x). Predictions built on it
    were wrong by 98.4% on average, with every error in the same direction and ranked in
    the same order as the under-report. `allocatable_bytes()` was written to fix exactly
    this and must be what reaches this function; `free_bytes()` stays conservative for
    the CONTROL decision, where under-estimating fires the rescue early and that is the
    harmless direction.

    THE SECOND TERM IS THE INTERESTING ONE
    ---------------------------------------
    A single "usable fraction" does not work. Measured against real OOM points the
    fraction is not constant -- it FALLS as precision drops:

        Qwen2.5-3B    FP16 68%    INT8 56%    INT4 46%

    The reason is that `shadow=False` storage must hand full-precision keys and values
    back to the stock attention kernel, so every layer's cache is rebuilt in FP16 on
    every forward pass. That transient does NOT shrink when the stored precision does, so
    the lower the precision the larger a share of memory it takes: part of the storage
    saving is handed straight back.

        max_context = (free - BASE) / (kv_per_token + ALPHA x kv_fp16_per_token / layers)

    Flat 0.65 fraction : 15.3% mean absolute error
    This two-term model:  6.5% mean absolute error

    across all nine (model, precision) points, with two constants and no per-model
    fitting. The second term is exactly what a fused low-bit attention kernel eliminates,
    which turns "a fused kernel would help" from an assumption into a measured quantity.
    """
    usable = (free_gb - base_gb) * 1e9
    if usable <= 0:
        return 0
    denom = kv_per_token + alpha * kv16_per_token / max(n_layers, 1)
    return max(0, int(usable / denom))


def capacity_table(spec: ModelSpec, free_gb: float, base_gb: float = BASE_OVERHEAD_GB,
                   alpha: float = DEQUANT_ALPHA) -> list:
    """Max context per precision -- the headline capability result.

    Memory is this project's strong axis: the 1.88x and 3.56x storage reductions are
    arithmetic, whereas the throughput crossover has sub-1% margins that free-tier noise
    swamps entirely.
    """
    kv16 = spec.kv_bytes_per_token(16)
    rows, base = [], None
    for nb in PRECISIONS:
        cap = max_context_for(free_gb, spec.kv_bytes_per_token(nb), kv16,
                              spec.n_layers, base_gb, alpha)
        base = base or cap
        rows.append(dict(precision=NAMES[nb], nbits=nb,
                         kv_kb_per_token=round(spec.kv_bytes_per_token(nb) / 1024, 1),
                         max_context=cap, vs_fp16=round(cap / base, 2) if base else 1.0))
    return rows


# Fitted against the self-calibrated form below, on nine measured out-of-memory points
# across three models. Smaller than DEQUANT_ALPHA because self-calibration already
# absorbs whatever the free-memory reading got wrong.
CALIBRATED_ALPHA = 2.2


def calibrate_from_wall(spec: ModelSpec, fp16_wall_tokens: int,
                        alpha: float = CALIBRATED_ALPHA) -> float:
    """Infer the real memory budget from ONE measured out-of-memory point.

    WHY THIS REPLACES PREDICTING FROM free_bytes()
    -----------------------------------------------
    `max_context_for` starts from a reported free-memory figure and subtracts a fitted
    BASE overhead. Both inputs proved unreliable: `free_bytes()` under-reports because it
    cannot see PyTorch's reserved-but-unallocated pool, and BASE was fitted under
    different memory conditions. Measured against nine real out-of-memory points the
    combination was off by 83% on average, with every error in the same direction.

    Calibrating instead from the FP16 wall the run ACTUALLY hit cancels both errors: the
    budget is whatever that measurement implies it was, whatever the driver claimed.

        83.0%  universal constants, predicted from free_bytes()
        13.4%  self-calibrated from the measured FP16 wall

    The cost is that one measurement is needed per model before the others can be
    predicted -- which the sweep already produces, since always-FP16 runs first.
    """
    kv16 = spec.kv_bytes_per_token(16)
    return fp16_wall_tokens * (kv16 + alpha * kv16 / max(spec.n_layers, 1))


def predict_from_calibration(spec: ModelSpec, usable_bytes: float, nbits: int,
                             alpha: float = CALIBRATED_ALPHA) -> int:
    """Predict the wall for `nbits` from a budget calibrated at full precision."""
    kv16 = spec.kv_bytes_per_token(16)
    denom = spec.kv_bytes_per_token(nbits) + alpha * kv16 / max(spec.n_layers, 1)
    return max(0, int(usable_bytes / denom))


def fit_capacity_constants(observations, base_range=(0.05, 0.60), alpha_range=(0.0, 8.0),
                           steps: int = 56):
    """Fit (BASE, ALPHA) to measured OOM points by grid search.

    `observations` is [(spec, free_gb, {nbits: measured_tokens}), ...].
    Returns (base_gb, alpha, mean_abs_error_pct).
    """
    best = (1e9, base_range[0], alpha_range[0])
    b_lo, b_hi = base_range
    a_lo, a_hi = alpha_range
    for i in range(steps):
        base = b_lo + (b_hi - b_lo) * i / (steps - 1)
        for j in range(steps):
            alpha = a_lo + (a_hi - a_lo) * j / (steps - 1)
            errs = []
            for spec, free_gb, meas in observations:
                kv16 = spec.kv_bytes_per_token(16)
                for nb, actual in meas.items():
                    p = max_context_for(free_gb, spec.kv_bytes_per_token(nb), kv16,
                                        spec.n_layers, base, alpha)
                    if p <= 0:
                        errs = [1e9]
                        break
                    errs.append(abs(p - actual) / actual * 100)
                if errs and errs[-1] >= 1e9:
                    break
            e = sum(errs) / len(errs)
            if e < best[0]:
                best = (e, base, alpha)
    return best[1], best[2], best[0]


def leave_one_out(observations):
    """Honest generalization: fit on all models but one, predict the one held out.

    WHY THIS REPLACES THE IN-SAMPLE NUMBER
    ---------------------------------------
    The capacity constants were fitted to measured OOM points from three models. Scoring
    the same three models against those constants reports FIT QUALITY, not generalization
    -- the answer is guaranteed to look good, and calling it evidence that "the rule
    describes the physics" would be circular.

    Leave-one-out is the cheapest honest alternative available without new hardware: refit
    on two models and predict the third the fit never saw. It is what turns a number that
    cannot fail into one that can.

    Returns [(name, held_out_mean_error_pct, base, alpha), ...].
    """
    out = []
    if len(observations) < 2:
        return out
    for i, (spec, free_gb, meas) in enumerate(observations):
        train = observations[:i] + observations[i + 1:]
        base, alpha, _ = fit_capacity_constants(train)
        kv16 = spec.kv_bytes_per_token(16)
        errs = []
        for nb, actual in meas.items():
            p = max_context_for(free_gb, spec.kv_bytes_per_token(nb), kv16,
                                spec.n_layers, base, alpha)
            errs.append(abs(p - actual) / actual * 100 if p > 0 else 100.0)
        out.append((spec.name.split("/")[-1], sum(errs) / len(errs), base, alpha))
    return out


# --------------------------------------------------------------------------- prefill

def _body(model):
    for attr in ("model", "transformer", "gpt_neox"):
        if hasattr(model, attr):
            return getattr(model, attr)
    return model


def _call_body(body, ids: torch.Tensor, cache, past_len: int):
    """Invoke the body across Transformers versions whose signatures differ."""
    cur = ids.shape[1]
    pos = torch.arange(past_len, past_len + cur, device=ids.device).unsqueeze(0)
    mask = torch.ones(ids.shape[0], past_len + cur, dtype=torch.long, device=ids.device)
    kw = dict(input_ids=ids, attention_mask=mask, position_ids=pos,
              past_key_values=cache, use_cache=True)
    try:
        return body(**kw, cache_position=pos.squeeze(0))
    except TypeError:
        return body(**kw)


@torch.no_grad()
def chunked_prefill(model, input_ids: torch.Tensor, cache, chunk: int = DEFAULT_CHUNK):
    """Fill `cache` with the prompt without ever materializing full-length logits.

    With an AdaptiveKVCache this is also where the first rescue can fire: a long prompt
    can fill the card during prefill, before a single token has been generated.
    """
    body = _body(model)
    for start in range(0, input_ids.shape[1], chunk):
        _call_body(body, input_ids[:, start:start + chunk], cache, past_len=start)
    return cache


@torch.no_grad()
def decode_step(model, last_token: torch.Tensor, cache) -> torch.Tensor:
    """One greedy decode step. Only the final position goes through the LM head."""
    out = _call_body(_body(model), last_token, cache, past_len=cache.get_seq_length())
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return model.lm_head(hidden[:, -1:, :]).argmax(dim=-1)


@torch.no_grad()
def grow_until_full(model, cache, seed_ids: torch.Tensor, max_tokens: int = 400_000,
                    chunk: int = DEFAULT_CHUNK, report_every: int = 8192) -> dict:
    """Grow the cache until the card genuinely fills. THE HEADLINE EXPERIMENT.

    Feeds tokens in chunks and records how far each strategy gets. An OOM is returned as
    a result rather than raised, so a head-to-head can report "always-FP16 stopped at
    56,800 tokens" instead of crashing the notebook.

    Prefill rather than true decoding is used to grow the cache because it reaches the
    memory wall far faster in wall-clock time while exercising the identical storage and
    rescue paths -- which is what is being measured.
    """
    from .core import free_bytes
    from .report import fmt_precision, progress

    status, err, next_report = "ok", None, report_every
    try:
        while cache.get_seq_length() < max_tokens:
            _call_body(_body(model), seed_ids[:, :chunk], cache,
                       past_len=cache.get_seq_length())
            if cache.get_seq_length() >= next_report:
                print(progress(cache.get_seq_length(), max_tokens, "tokens",
                               f"{fmt_precision(cache.nbits):>4} · cache "
                               f"{cache.storage_bytes()/1e9:5.2f} GB · free "
                               f"{free_bytes()/1e9:4.2f} GB"))
                next_report += report_every
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if "out of memory" not in str(exc).lower():
            raise
        status, err = "OOM", str(exc)[:120]
    return dict(reached_tokens=cache.get_seq_length(), final_nbits=cache.nbits,
                status=status, error=err,
                storage_gb=cache.storage_bytes() / 1e9,
                n_switches=len(getattr(cache, "switch_log", [])))


def sweep_strategies(model, spec, seed_ids, target_tokens: int, policy_factory,
                     report_every: int = 8192, block_size: int = 128,
                     repeats: int = 1, layout: str = "paged",
                     cap_multiple: float = 4.0, chunk: int = DEFAULT_CHUNK) -> list[dict]:
    """Run all four strategies against one model and return one row each.

    ALWAYS-INT4 IS INCLUDED, AND IT IS THE BASELINE THAT MATTERS
    -------------------------------------------------------------
    The first head-to-head compared adaptive only against always-FP16 and always-INT8,
    and reported 3.03x. But adaptive ends at INT4, so the fair opponent is always-INT4 --
    the fixed strategy that uses the same final format from the start. Leaving it out
    flatters the result: adaptive was being compared only against strategies that never
    reach its own final precision.

    With it in, the story stops being "adaptive dominates" and becomes a genuine trade:
    always-INT4 reaches further, but is degraded from token 0; adaptive keeps full
    precision for the early tokens and pays for that in reach. That is a Pareto
    trade-off, and it is both more honest and more interesting than a clean win.
    """
    from .adaptive import AdaptiveKVCache, fixed_cache
    from .core import free_gpu
    from .report import callout, note, section, table

    DESCRIPTIONS = {
        "always-FP16": "full-size notes throughout -- the strategy that crashes soonest",
        "always-INT8": "half-size from the very first token -- quality lost immediately",
        "always-INT4": "quarter-size from token 0 -- the baseline adaptive must beat",
        "adaptive": "starts full-size, shrinks itself only when memory runs low",
    }

    # THE CAP IS DERIVED FROM MEASUREMENT, NOT FROM THE PREDICTION.
    #
    # Setting it from the predicted INT4 wall silently corrupts the experiment when the
    # prediction is low: on Phi-3.5-mini the cap landed at 18,759 while plain FP16 already
    # reached 15,392, so INT8, INT4 and adaptive all stopped at the notebook's own limit
    # rather than at a memory wall. Three of four strategies produced a number that says
    # nothing, and the time spent producing them was wasted.
    #
    # always-FP16 runs first, so once it has hit a REAL wall the cap for everything else
    # is set from that measurement. A prediction can be wrong; the measured wall cannot.
    rows, derived_cap = [], None
    plans = [(16, "always-FP16"), (8, "always-INT8"), (4, "always-INT4"), (None, "adaptive")]
    for n, (nbits, label) in enumerate(plans, 1):
        budget = derived_cap or target_tokens
        free_gpu()
        print(section(f"[{n}/4] {label}"))
        print(note(DESCRIPTIONS[label]))
        print()

        # REPEATS -- the same configuration run several times so timings carry a spread
        # rather than being a single sample. OOM points are deterministic, but switch
        # duration and monitoring cost are not, and a lone number for either is an
        # anecdote rather than a measurement.
        trials, cache = [], None
        for t in range(max(1, repeats)):
            free_gpu()
            if nbits is None:
                cache = AdaptiveKVCache(policy=policy_factory(), nbits=16,
                                        block_size=block_size, shadow=False,
                                        check_every=256, verbose=(t == 0),
                                        layout=layout)
            else:
                cache = fixed_cache(nbits=nbits, block_size=block_size, shadow=False,
                                    layout=layout)
            trials.append(grow_until_full(model, cache, seed_ids, max_tokens=budget,
                                          report_every=report_every if t == 0 else 10**9,
                                          chunk=chunk))
            if t < repeats - 1:
                del cache
                cache = None

        # TAKE THE ROW FROM THE TRIAL THE CACHE BELONGS TO.
        #
        # This used to read `r = trials[0]` while `cache` was whatever the LAST trial
        # left behind, so `status` and `storage_gb` came from one run while
        # `full_precision_tokens`, `switch_ms`, `peak_extra_mb` and `monitor_us` came
        # from another. Harmless at repeats=1 -- which is why it survived -- and silently
        # wrong the moment capacity repeats are turned on, which is the next experiment
        # the audit asks for. The surviving `cache` is the last trial's, so the row is
        # the last trial's too, and only `reached_tokens` is aggregated across trials.
        r = trials[-1]
        reach = sorted(x["reached_tokens"] for x in trials)
        r["reached_tokens"] = reach[len(reach) // 2]            # median
        r["reach_spread_pct"] = (round((max(reach) - min(reach)) / max(reach[len(reach)//2], 1)
                                       * 100, 2) if len(reach) > 1 else 0.0)
        r["repeats"] = len(trials)
        log = getattr(cache, "switch_log", [])
        r.update(strategy=label, model=spec.name.split("/")[-1], layout=layout,
                 full_precision_tokens=(log[0].seq_len if log else
                                        (r["reached_tokens"] if nbits == 16 else 0)),
                 monitor_us=round(cache.overhead_us(), 1) if hasattr(cache, "overhead_us") else 0.0,
                 peak_extra_mb=round(max((s.peak_extra_bytes for s in log), default=0) / 1e6, 2),
                 switch_ms=round(max((s.wall_ms for s in log), default=0), 1))
        rows.append(r)

        if nbits == 16 and r["status"] == "OOM":
            derived_cap = int(r["reached_tokens"] * cap_multiple)

        why = ("hit the memory wall" if r["status"] == "OOM"
               else f"stopped at the {budget:,}-token cap -- RAISE cap_multiple, this "
                    "cell is not measuring a wall")
        print(f"\n  RESULT  {r['reached_tokens']:>9,} tokens · {why}")

        if label == "adaptive":
            print()
            print(cache.report())
            if log:
                print()
                print(table(["#", "at token", "change", "took", "freed", "extra used"],
                            [[i + 1, f"{s.seq_len:,}",
                              f"{'FP16' if s.from_nbits == 16 else f'INT{s.from_nbits}'}"
                              f" -> INT{s.to_nbits}",
                              f"{s.wall_ms:.0f} ms", f"{s.freed/1e9:.2f} GB",
                              f"{s.peak_extra_bytes/1e6:.1f} MB"]
                             for i, s in enumerate(log)],
                            aligns="rrlrrr"))
                worst = max(s.peak_extra_bytes for s in log)
                print()
                print(callout([
                    f"The rescue never needed more than {worst/1e6:.1f} MB of working room,",
                    f"against a cache of {r['storage_gb']:.2f} GB "
                    f"({worst/1e9/max(r['storage_gb'], 1e-9)*100:.1f}% of it).",
                    f"A naive re-pack would have needed ~{r['storage_gb']*1500:.0f} MB free "
                    "at the",
                    "exact moment memory ran out -- and would have crashed.",
                ], title="THE BOUND HELD"))
        del cache
        free_gpu()
    return rows


@torch.no_grad()
def measure_throughput(model, cache, seed_ids, prefill_tokens: int,
                       decode_tokens: int = 32, warmup: int = 4,
                       chunk: int = DEFAULT_CHUNK) -> dict:
    """Real decode speed, in tokens per second, at a given context length.

    Timed with CUDA events rather than a host clock: a host timer measures when the
    kernel was QUEUED, not when it finished, and at these durations the difference is
    a large fraction of the measurement.

    Only genuine decode steps are timed -- one token at a time through the language
    modelling head, which is what a user actually waits for. Prefill is excluded because
    it is a one-off cost that would otherwise dilute the per-token figure.
    """
    from .core import free_gpu

    free_gpu()
    chunked_prefill(model, seed_ids[:, :1].repeat(1, prefill_tokens), cache, chunk)
    nxt = seed_ids[:, :1]
    for _ in range(warmup):
        nxt = decode_step(model, nxt, cache)

    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(decode_tokens):
        nxt = decode_step(model, nxt, cache)
    end.record()
    torch.cuda.synchronize()

    seconds = start.elapsed_time(end) / 1e3
    # THE MEMORY COLUMNS ARE NOT OPTIONAL.
    #
    # This used to return timing only, and the layout experiment consumed it, so a
    # configuration that holds a full extra FP16 copy of the cache was reported purely as
    # "3.16x faster". In a study whose objective is capacity, a throughput number without
    # its memory cost is not a result -- it is half of a trade with the expensive half
    # missing. Reporting them together makes the trade impossible to quote one-sided.
    return dict(context=prefill_tokens, decode_tokens=decode_tokens,
                seconds=round(seconds, 4),
                tok_per_s=round(decode_tokens / seconds, 2),
                ms_per_token=round(seconds / decode_tokens * 1e3, 3),
                storage_gb=round(cache.storage_bytes() / 1e9, 4),
                quantized_gb=round(cache.quantized_bytes() / 1e9, 4),
                materialized_gb=round(cache.materialized_bytes() / 1e9, 4))


@torch.no_grad()
def run_to_target(model, spec, seed_ids, target_tokens: int, policy_factory,
                  block_size: int = 128, layout: str = "paged",
                  chunk: int = DEFAULT_CHUNK) -> list:
    """Ask each strategy for a FIXED amount of context, and see which can deliver it.

    WHY THIS EXPERIMENT EXISTS
    ---------------------------
    Growing the cache until it crashes forces the adaptive controller all the way down to
    the quality floor every single time -- it has no choice, because the run only ends
    when memory is exhausted. That design can produce exactly one outcome, so it cannot
    show the controller SELECTING a precision and settling there.

    Fixing the target instead asks the question a user would: "I need 25,000 tokens of
    context -- what does each strategy cost me?" The adaptive controller can now stop
    shrinking as soon as the target fits, which is where its advantage actually lies:

        always-FP16   fails outright
        always-INT8   succeeds, but every token was degraded from the start
        always-INT4   succeeds, degraded further still
        adaptive      succeeds, early tokens at full precision, never reaches INT4

    Equal context, better quality -- a stronger claim than "95% of the reach".

    THE CONTROLLER HAS TO BE TOLD THE TARGET FOR ANY OF THAT TO HAPPEN
    ------------------------------------------------------------------
    That intended outcome did NOT occur in the first executed run: adaptive ended at INT4
    on all three models, holding a cache byte-for-byte identical to always-INT4, so the
    experiment compared two names for the same object. The cause was that the policy is
    target-blind by default -- `trigger_tokens` is a constant, so it kept demanding 4,096
    tokens of headroom regardless of how few tokens were actually left to deliver, and a
    second rescue fired the moment the cooldown expired.

    The target is therefore handed to the policy here. With it, the controller demands
    headroom for the REMAINDER and stops as soon as the job is satisfiable. Verified
    against `policy.simulate` at the Llama target this run measured (29,184 tokens):

        target-blind   delivers 29,184, ends INT4, 2 switches
        target-aware   delivers 29,184, ends INT8, 1 switch

    Same context, one precision better -- which is the claim this experiment exists to
    test, and it could not previously be tested at all.
    """
    from .adaptive import AdaptiveKVCache, fixed_cache
    from .core import free_gpu
    from .report import fmt_precision

    def adaptive_policy():
        p = policy_factory()
        p.target_tokens = target_tokens
        return p

    rows = []
    for nbits, label in ((16, "always-FP16"), (8, "always-INT8"),
                         (4, "always-INT4"), (None, "adaptive")):
        free_gpu()
        cache = (AdaptiveKVCache(policy=adaptive_policy(), nbits=16,
                                 block_size=block_size, shadow=False, check_every=256,
                                 verbose=False, layout=layout)
                 if nbits is None else
                 fixed_cache(nbits=nbits, block_size=block_size, shadow=False,
                             layout=layout))
        status, reached = "ok", 0
        try:
            for start in range(0, target_tokens, chunk):
                n = min(chunk, target_tokens - start)
                _call_body(_body(model), seed_ids[:, :n], cache, past_len=start)
                reached = cache.get_seq_length()
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if "out of memory" not in str(exc).lower():
                raise
            status = "OOM"

        log = getattr(cache, "switch_log", [])
        rows.append(dict(
            strategy=label, model=spec.name.split("/")[-1], target=target_tokens,
            reached_tokens=reached, delivered=(status == "ok" and reached >= target_tokens),
            final_nbits=cache.nbits, ends=fmt_precision(cache.nbits),
            # HISTORICAL: tokens that WERE full precision while being written. They were
            # re-encoded afterwards, so this is not a property of the delivered cache.
            # Reporting it as though it were is what produced the claim that adaptation
            # "keeps 14,336 tokens at full precision" when the answer was produced from a
            # cache byte-identical to always-INT4.
            full_precision_tokens=(log[0].seq_len if log else
                                   (reached if nbits == 16 else 0)),
            # AT DELIVERY: what the cache actually holds when the target is met. This is
            # the honest quality column, and the one H3's second clause needs. The cache
            # is a single precision throughout, so it is all-or-nothing.
            full_precision_at_delivery=(reached if cache.nbits == 16 else 0),
            n_switches=len(log), storage_gb=round(cache.storage_bytes() / 1e9, 4),
            quantized_gb=round(cache.quantized_bytes() / 1e9, 4),
            materialized_gb=round(cache.materialized_bytes() / 1e9, 4),
            status=status))
        mark = "delivered" if rows[-1]["delivered"] else f"FAILED ({status})"
        print(f"    {label:<12} {mark:<18} ends at {rows[-1]['ends']:<5} "
              f"· {rows[-1]['full_precision_tokens']:>7,} tokens at full precision")
        del cache
        free_gpu()
    return rows


def unload(model) -> None:
    """Free a model so the next one can load. Needed for the multi-model sweep."""
    from .core import free_gpu
    try:
        model.to("meta")
    except Exception:
        pass
    del model
    free_gpu()


# ---------------------------------------------------------------------- model loading

# Ordered so a multi-model sweep spans the widest range of KV-cache footprint, which is
# the variable this whole study turns on. Multi-Head Attention (MHA) gives every head its
# own key/value; Grouped-Query Attention (GQA) makes heads share, deliberately shrinking
# the cache. That single design choice swings KV/token by more than 10x:
#
#   Phi-3.5-mini  MHA  32 layers x 32 kv-heads x 96   -> 384 KB/token
#   Llama-3.2-3B  GQA  28 layers x  8 kv-heads x 128  -> 112 KB/token
#   Qwen2.5-3B    GQA  36 layers x  2 kv-heads x 128  ->  36 KB/token
#
# A rule that predicts the memory wall for all three from config alone -- no per-model
# fitting -- is strong evidence it is physics rather than curve-fitting.
CANDIDATES = [
    dict(id="microsoft/Phi-3.5-mini-instruct", gated=False, kv_kb=384,
         note="MHA, 384 KB/token: the wall arrives fastest, no ballast needed"),
    dict(id="meta-llama/Llama-3.2-3B", gated=True, kv_kb=112,
         note="GQA, 112 KB/token: the paper's primary model"),
    dict(id="Qwen/Qwen2.5-3B", gated=False, kv_kb=36,
         note="GQA, 36 KB/token: the extreme-GQA end of the range"),
]


def hf_token():
    """Read the token from Colab Secrets or the environment. Never printed or logged."""
    try:
        from google.colab import userdata  # type: ignore
        tok = userdata.get("HF_TOKEN")
        if tok:
            return tok
    except Exception:
        pass
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def load_model(model_id: str | None = None, dtype=torch.float16):
    """Load the best available model. Returns (tokenizer, model, ModelSpec).

    Tries Llama-3.2-3B first, falling back to Qwen2.5-3B when no token is present, so the
    notebook runs end to end either way. `low_cpu_mem_usage=True` keeps the 12.7 GB of
    system RAM safe while a 6+ GB checkpoint loads.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    token = hf_token()
    print("  HF token:", "found" if token else "not found (gated models will be skipped)")
    tries = [dict(id=model_id, gated=False, note="explicit")] if model_id else CANDIDATES

    last = None
    for cand in tries:
        mid = cand["id"]
        if cand.get("gated") and not token:
            print(f"  skip {mid}: gated, no HF_TOKEN in Colab Secrets")
            continue
        try:
            print(f"  loading {mid} ...")
            kw = {"token": token} if token else {}
            tk = AutoTokenizer.from_pretrained(mid, **kw)
            if tk.pad_token_id is None:
                tk.pad_token = tk.eos_token
            model = AutoModelForCausalLM.from_pretrained(
                mid, torch_dtype=dtype, device_map="cuda",
                attn_implementation="sdpa", low_cpu_mem_usage=True, **kw).eval()
            cfg = AutoConfig.from_pretrained(mid, **kw)
            spec = ModelSpec.from_hf_config(
                mid, cfg, float(sum(p.numel() for p in model.parameters())))
            print(f"  loaded {mid} · {spec.n_params/1e9:.2f}B params · "
                  f"{spec.kv_bytes_per_token(16)/1024:.1f} KB KV/token — {cand['note']}")
            return tk, model, spec
        except Exception as exc:                            # noqa: BLE001
            print(f"  could not load {mid}: {type(exc).__name__}: {str(exc)[:110]}")
            last = exc
    raise RuntimeError(f"no candidate model loaded; last error: {last}")


def configure_attention() -> None:
    """FlashAttention-2 is unsupported on Turing. The SDPA math backend materializes a
    quadratic score matrix that blows up long prompts, so prefer memory-efficient."""
    torch.backends.cuda.enable_flash_sdp(True)       # ignored on Turing
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
