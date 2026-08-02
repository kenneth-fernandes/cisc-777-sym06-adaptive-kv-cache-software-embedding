"""AdaptiveKVCache -- THE SYSTEM. The finished component you actually use.

    from kvlab import AdaptiveKVCache, MemoryPolicy

    cache = AdaptiveKVCache(policy=MemoryPolicy(trigger_tokens=4096))
    out = model.generate(input_ids, past_key_values=cache, max_new_tokens=4000)
    print(cache.report())

That is the whole API. It is a drop-in replacement for the cache object Transformers
already uses, so any existing script becomes adaptive by changing one argument.

WHAT IT DOES WHILE THE MODEL WRITES
------------------------------------
    Storage        the SwitchableKVCache it inherits from
    Monitor        checks free GPU memory as generation proceeds
    Decider        MemoryPolicy -- predicts when the card will fill
    Switcher       the in-place, block-by-block rescue
    Quality Guard  policy.quality_floor -- how far down it may ever go

A generation that would crash instead keeps going:

    without: FP16 fills a 15 GB T4 near 57,000 tokens and raises OOM
    with:    it shrinks to INT8 shortly before that and continues past 200,000

Crucially it keeps every token. The alternative today is truncating the prompt or
evicting tokens (H2O, StreamingLLM), both of which discard information outright. This
keeps the information and stores it more compactly -- a strictly better trade whenever
quantization error costs less than deletion.

WHERE THE MONITORING COST GOES
-------------------------------
`update()` runs once per layer per forward pass -- 28 times a step on Llama-3.2-3B.
Polling the driver that often would itself be measurable, so the check runs on layer 0
only and only every `check_every` tokens. `overhead_us()` reports what that costs, so the
number goes in the paper instead of being assumed negligible.
"""
from __future__ import annotations

import time

from .cache import SwitchableKVCache
from .core import CHANNEL, TOKEN, free_bytes
from .policy import MemoryPolicy


class AdaptiveKVCache(SwitchableKVCache):
    """A KV cache that rescues itself from running out of memory.

    policy      : MemoryPolicy deciding when and how far to shrink.
    check_every : tokens between memory checks. 64 costs well under 1% of a decode step
                  while still leaving thousands of tokens of warning.
    verbose     : print each rescue as it happens.
    on_switch   : optional callback(SwitchStats) for logging or plots.
    """

    def __init__(self, policy: MemoryPolicy | None = None, nbits: int = 16,
                 block_size: int = 128, k_axis: str = CHANNEL, v_axis: str = TOKEN,
                 shadow: bool = False, check_every: int = 64, verbose: bool = True,
                 on_switch=None, layout: str = "paged"):
        super().__init__(nbits=nbits, block_size=block_size, k_axis=k_axis,
                         v_axis=v_axis, shadow=shadow, layout=layout)
        self.policy = policy or MemoryPolicy()
        self.check_every = check_every
        self.verbose = verbose
        self.on_switch = on_switch
        self._last_check_at = 0
        self._checks = 0
        self._check_time_s = 0.0
        self.blocked: list[dict] = []     # rescues wanted but refused as unsafe
        self.trace: list[dict] = []       # headroom over time, for the demo plot

    # ---------------------------------------------------------------------- the hook

    def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None):
        out = super().update(key_states, value_states, layer_idx, cache_kwargs)
        if layer_idx == 0:
            self._maybe_rescue()
        return out

    def _maybe_rescue(self) -> None:
        seq = self.get_seq_length()
        if seq - self._last_check_at < self.check_every:
            return
        self._last_check_at = seq

        # EVERYTHING A CHECK COSTS BELONGS INSIDE THIS WINDOW.
        #
        # The timer used to close before the trace append, which itself called
        # `storage_bytes()` a SECOND time -- so the figure reported as "the steady-state
        # cost of being adaptive" excluded real per-check work. The paper quotes it
        # (173-205 us), so it has to measure the whole check. The duplicate call is gone
        # too: `store` is computed once and reused.
        t0 = time.perf_counter()
        self._checks += 1
        free = free_bytes()
        store = self.storage_bytes()
        bpt = store / seq if seq else 0.0
        target, reason = self.policy.decide(
            current_nbits=self.nbits, seq_len=seq, free_bytes=free, bytes_per_token=bpt,
            # Lets the policy pick the rung that actually restores the requirement
            # instead of stepping down one at a time and waiting out a cooldown between
            # each. Costs one cheap arithmetic projection per candidate rung.
            bytes_per_token_at=self.projected_bytes_per_token)
        self.trace.append(dict(seq_len=seq, nbits=self.nbits, free_gb=free / 1e9,
                               store_gb=store / 1e9,
                               headroom_tokens=self.policy.headroom_tokens(free, bpt)))
        self._check_time_s += time.perf_counter() - t0
        if target is None:
            return

        # The rescue needs room too. If even the in-place switch will not fit, record it
        # and stand down -- a failed rescue is worse than none, because it crashes at
        # exactly the moment the caller was relying on it.
        ok, needed, have = self.can_switch()
        if not ok:
            self.blocked.append(dict(seq_len=seq, wanted=target,
                                     needed_mb=needed / 1e6, free_mb=have / 1e6))
            if self.verbose:
                print(f"  [blocked] seq {seq:,}: wanted INT{target}, switch needs "
                      f"{needed/1e6:.0f} MB, only {have/1e6:.0f} MB free")
            return

        st = self.switch_to(target, trigger="memory")
        self.policy.note_switch(seq)
        if self.verbose:
            print(f"  [rescue] {st}")
            print(f"           {reason}")
        if self.on_switch:
            self.on_switch(st)

    # ----------------------------------------------------------------------- reporting

    def overhead_us(self) -> float:
        """Mean microseconds per memory check -- measured so it can be reported."""
        return (self._check_time_s / self._checks * 1e6) if self._checks else 0.0

    def report(self) -> str:
        nm = lambda b: "FP16" if b == 16 else f"INT{b}"
        out = [f"AdaptiveKVCache · {self.get_seq_length():,} tokens · now {nm(self.nbits)}"]
        out += [f"  {s}" for s in self.switch_log] or ["  no rescues -- never neared the ceiling"]
        for b in self.blocked:
            out.append(f"  BLOCKED at {b['seq_len']:,}: wanted INT{b['wanted']}, "
                       f"needed {b['needed_mb']:.0f} MB, had {b['free_mb']:.0f} MB")
        if self.trace:
            t = self.trace[-1]
            out.append(f"  headroom now: {t['headroom_tokens']:,.0f} tokens "
                       f"({t['free_gb']:.2f} GB free)")
        out.append(f"  cache: {self.storage_bytes()/1e9:.3f} GB · "
                   f"{self.bytes_per_token()/1024:.1f} KB/token")
        # Only appears when something dequantized is being held between passes, which is
        # the shadow buffer or the contiguous layout. Printed because that cost used to
        # be invisible and made a 3x memory increase read as a free speed-up.
        mat = self.materialized_bytes()
        if mat:
            out.append(f"    of which {mat/1e9:.3f} GB is a materialized FP16 copy "
                       f"({self.quantized_bytes()/1e9:.3f} GB compressed)")
        out.append(f"  monitoring: {self._checks} checks · {self.overhead_us():.1f} us each "
                   f"· {self._check_time_s*1e3:.1f} ms total")
        return "\n".join(out)

    def trace_frame(self):
        import pandas as pd
        return pd.DataFrame(self.trace)

    def switch_frame(self):
        import pandas as pd
        return pd.DataFrame([s.as_row() for s in self.switch_log])

    def __repr__(self) -> str:
        nm = "FP16" if self.nbits == 16 else f"INT{self.nbits}"
        return (f"AdaptiveKVCache({nm}, seq={self.get_seq_length():,}, "
                f"{self.storage_bytes()/1e9:.3f} GB, {len(self.switch_log)} rescues)")


def fixed_cache(nbits: int = 16, **kw) -> SwitchableKVCache:
    """A non-adaptive cache at one fixed precision -- the baseline to beat.

    Without always-FP16 and always-INT8 baselines, "adaptive works" is unfalsifiable.
    The honest question is whether adapting beats simply picking INT8 and leaving it.
    """
    kw.pop("policy", None)
    return SwitchableKVCache(nbits=nbits, **kw)
