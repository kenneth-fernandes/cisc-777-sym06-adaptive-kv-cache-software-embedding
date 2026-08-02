"""Self-test for kvlab. Runs on CPU or GPU, downloads nothing, takes under a minute.

The most important check is `test_switch_memory_bound`. A memory-triggered rescue that
allocates a second copy of the cache would OOM at exactly the moment it is needed, so
that test verifies the in-place switch stays within a few blocks. That property is what
makes the whole approach viable.
"""
from __future__ import annotations

import sys

import torch

from kvlab.adaptive import AdaptiveKVCache, fixed_cache
from kvlab.cache import SwitchableKVCache
from kvlab.core import (CHANNEL, TOKEN, dequantize, kv_bytes_per_token, pack_int4,
                        quant_error, quantize, unpack_int4)
from kvlab.policy import MemoryPolicy, simulate
from kvlab.runtime import LLAMA_3_2_3B, QWEN_2_5_3B, capacity_table

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float16 if DEV == "cuda" else torch.float32
OK, NO = "\033[92mPASS\033[0m", "\033[91mFAIL\033[0m"
_r: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    _r.append((name, bool(ok)))
    print(f"  [{OK if ok else NO}] {name}" + (f"  ({detail})" if detail else ""))


def _feed(cache, layers=1, steps=8, chunk=16, b=1, h=2, d=64):
    ks, vs = [], []
    for _ in range(steps):
        for li in range(layers):
            k = torch.randn(b, h, chunk, d, dtype=DT, device=DEV)
            v = torch.randn(b, h, chunk, d, dtype=DT, device=DEV)
            if li == 0:
                ks.append(k); vs.append(v)
            cache.update(k, v, li)
    return torch.cat(ks, -2), torch.cat(vs, -2)


def test_packing():
    print("\nINT4 packing")
    q = torch.randint(0, 16, (2, 3, 8, 128), dtype=torch.uint8, device=DEV)
    p = pack_int4(q)
    check("halves the last dim", p.shape[-1] == 64, f"128 -> {p.shape[-1]}")
    check("unpack is exact", torch.equal(q, unpack_int4(p, 128)))
    try:
        pack_int4(torch.zeros(1, 1, 1, 7, dtype=torch.uint8, device=DEV))
        check("odd head dim rejected", False, "should have raised")
    except ValueError:
        check("odd head dim rejected", True)


def test_roundtrip():
    print("\nQuantization round-trip")
    x = torch.randn(2, 4, 256, 128, dtype=DT, device=DEV)
    e = {nb: quant_error(x, nb, TOKEN)["rel_l2"] for nb in (16, 8, 4)}
    check("FP16 lossless", e[16] < 1e-12, f"{e[16]:.2e}")
    check("INT8 beats INT4", e[8] < e[4], f"{e[8]:.5f} < {e[4]:.5f}")
    check("INT8 error small", e[8] < 0.02, f"{e[8]:.5f}")
    check("INT4 error bounded", e[4] < 0.20, f"{e[4]:.5f}")
    for nb in (16, 8, 4):
        xd = dequantize(quantize(x, nb, TOKEN))
        check(f"nbits={nb:>2} preserves shape and dtype",
              xd.shape == x.shape and xd.dtype == x.dtype)


def test_degenerate():
    """The fp16 clamp-underflow bug: a constant block used to produce NaN."""
    print("\nDegenerate blocks (the fp16 clamp-underflow bug)")
    for f in (0.0, 1.0, -3.5):
        x = torch.full((1, 1, 128, 128), f, dtype=DT, device=DEV)
        for nb in (8, 4):
            xd = dequantize(quantize(x, nb, TOKEN))
            check(f"constant {f:>5} nbits={nb}",
                  torch.isfinite(xd).all().item()
                  and torch.allclose(xd.float(), x.float(), atol=1e-2))


def test_channel_axis():
    print("\nPer-channel vs per-token on outlier-bearing keys (KIVI's finding)")
    x = torch.randn(1, 2, 256, 128, dtype=DT, device=DEV)
    x[..., 7] *= 60.0
    et = quant_error(x, 4, TOKEN)["rel_l2"]
    ec = quant_error(x, 4, CHANNEL)["rel_l2"]
    check("per-channel wins on outliers", ec < et, f"channel {ec:.4f} < token {et:.4f}")


def test_fp16_exact():
    print("\nCache at FP16 must be bit-exact")
    for shadow in (False, True):
        c = SwitchableKVCache(nbits=16, block_size=32, shadow=shadow)
        ak, av = _feed(c, layers=2, steps=5)
        gk, gv = c[0]
        check(f"shadow={shadow} keys exact", torch.equal(gk, ak))
        check(f"shadow={shadow} values exact", torch.equal(gv, av))
        check(f"shadow={shadow} seq_length", c.get_seq_length() == ak.shape[-2])


def test_quantized_cache():
    print("\nCache at INT8 / INT4")
    for nb in (8, 4):
        c = SwitchableKVCache(nbits=nb, block_size=32, shadow=True)
        ak, _ = _feed(c, steps=7)
        gk, _ = c[0]
        check(f"nbits={nb} shape preserved", gk.shape == ak.shape)
        rel = ((gk.float() - ak.float()).norm() / ak.float().norm()).item()
        check(f"nbits={nb} error bounded", rel < (0.05 if nb == 8 else 0.35), f"{rel:.4f}")
        tail = c._kr[0].shape[-2] if c._kr[0] is not None else 0
        if tail:
            check(f"nbits={nb} residual tail ({tail} tok) lossless",
                  torch.equal(gk[..., -tail:, :], ak[..., -tail:, :]))
        else:
            check(f"nbits={nb} residual empty at a block multiple", True)


def test_shadow_agrees():
    print("\nshadow=True and shadow=False must agree exactly")
    outs = []
    for shadow in (True, False):
        torch.manual_seed(7)
        c = SwitchableKVCache(nbits=8, block_size=32, shadow=shadow)
        _feed(c, steps=6)
        outs.append(c[0])
    check("keys identical", torch.equal(outs[0][0], outs[1][0]))
    check("values identical", torch.equal(outs[0][1], outs[1][1]))


def test_storage_shrinks():
    print("\nStorage must shrink with precision")
    s = {}
    for nb in (16, 8, 4):
        c = SwitchableKVCache(nbits=nb, block_size=128, shadow=False)
        _feed(c, steps=8, chunk=128, h=4, d=128)
        s[nb] = c.storage_bytes()
    check("INT8 < FP16", s[8] < s[16], f"{s[16]/1e6:.2f} -> {s[8]/1e6:.2f} MB")
    check("INT4 < INT8", s[4] < s[8], f"{s[8]/1e6:.2f} -> {s[4]/1e6:.2f} MB")
    ideal = DT.itemsize / 1.0
    check("saves as much as the dtype allows", 0.85 * ideal < s[16] / s[8] <= ideal,
          f"{s[16]/s[8]:.2f}x of an ideal {ideal:.0f}x ({DT})")


def test_switch_basic():
    print("\nThe rescue -- re-encoding a live cache")
    c = SwitchableKVCache(nbits=16, block_size=32, shadow=True)
    _feed(c, layers=2, steps=8)
    before, n = c[0][0], c.get_seq_length()
    st = c.switch_to(8)
    after = c[0][0]
    check("sequence length unchanged", c.get_seq_length() == n)
    check("shape unchanged", after.shape == before.shape)
    check("values finite", torch.isfinite(after).all().item())
    check("storage shrank", st.bytes_after < st.bytes_before,
          f"{st.bytes_before/1e6:.2f} -> {st.bytes_after/1e6:.2f} MB")
    check("nbits updated", c.nbits == 8)
    check("logged", len(c.switch_log) == 1)
    check("second rescue shrinks further", c.switch_to(4).bytes_after < st.bytes_after)


def test_storage_bytes_is_incremental():
    """The O(1) accounting must never drift from a brute-force recount.

    `storage_bytes` used to sum over every block on every call. The memory-triggered
    controller calls it on every check, so at 60K tokens on a 36-layer model that was
    ~34,000 objects and cost 23.8 ms per check on a T4 -- about a whole decode step spent
    asking how big the cache is. It is now tracked incrementally, so this test exists to
    prove the counter stays exact.
    """
    print("\nIncremental storage accounting must equal a brute-force recount")
    c = SwitchableKVCache(nbits=16, block_size=32, shadow=False)
    for step in range(1, 13):
        _feed(c, layers=2, steps=1, chunk=16)
        if step % 4 == 0:
            exact = c._recount_committed()
            check(f"after {step} feeds: counter is exact", c._committed_bytes == exact,
                  f"{c._committed_bytes} vs {exact}")
    c.switch_to(8)
    check("counter is exact after a switch", c._committed_bytes == c._recount_committed(),
          f"{c._committed_bytes} vs {c._recount_committed()}")
    c.switch_to(4)
    check("counter is exact after a second switch",
          c._committed_bytes == c._recount_committed())


def test_switch_group_equivalence():
    """Batched re-encoding must produce byte-identical results to one-block-at-a-time.

    `group` only changes how many blocks are stacked per CUDA launch. Because `quantize`
    reduces over the head dim or the sequence dim and stacking adds a dim in front of
    both, every block still gets exactly its own scale -- so the output must not depend
    on the group size at all.
    """
    print("\nSwitch group size must not change the result")
    outs = {}
    for g in (1, 4, 32):
        torch.manual_seed(11)
        c = SwitchableKVCache(nbits=16, block_size=32, shadow=True)
        _feed(c, layers=2, steps=12)
        c.switch_to(8, group=g)
        outs[g] = c[0][0].clone()
        check(f"group={g:>2} storage matches recount",
              c._committed_bytes == c._recount_committed())
    check("group=4 identical to group=1", torch.equal(outs[1], outs[4]))
    check("group=32 identical to group=1", torch.equal(outs[1], outs[32]))

    for g in (1, 4, 32):
        torch.manual_seed(11)
        c = SwitchableKVCache(nbits=16, block_size=32, shadow=True)
        _feed(c, layers=2, steps=12)
        c.switch_to(4, group=g)
        outs[g] = c[0][0].clone()
    check("INT4 group=32 identical to group=1", torch.equal(outs[1], outs[32]))


def test_switch_memory_bound():
    """THE critical property: a rescue must not need a second copy of the cache.

    A fixed `group` is NOT a bound. Peak transient memory scales with block size and
    model, so a setting that is harmless on one cache can eat most of another -- with
    group=32 on a 25 MB cache the rescue peaked at 22 MB, 88% of what it was re-encoding.
    The bound that actually holds is a BUDGET, and `plan_group` lowers the batch size
    until the budget is met. This test asserts the budget, not the group.
    """
    print("\nMemory bound on the rescue (the property the design rests on)")
    c = SwitchableKVCache(nbits=16, block_size=128, shadow=False)
    _feed(c, layers=4, steps=24, chunk=128, h=4, d=128)
    cache_bytes = c.storage_bytes()
    check("cache is big enough for the test to mean something", cache_bytes > 20e6,
          f"{cache_bytes/1e6:.1f} MB across {len(c._kb)} layers")

    budget = int(cache_bytes * 0.10)          # rescue may use at most 10% of the cache
    st = c.switch_to(8, budget_bytes=budget)
    if DEV == "cuda":
        check("peak extra stays inside the budget",
              st.peak_extra_bytes <= budget * 1.5,
              f"peak {st.peak_extra_bytes/1e6:.2f} MB vs budget {budget/1e6:.2f} MB "
              f"(cache {cache_bytes/1e6:.1f} MB)")
        check("peak extra is a small fraction of the cache",
              st.peak_extra_bytes < cache_bytes * 0.25,
              f"{st.peak_extra_bytes/cache_bytes*100:.1f}% of the cache")
    else:
        check("peak-extra tracking is GPU-only (skipped on CPU)", True)

    _, needed, _ = c.can_switch()
    check("can_switch only needs room for ONE block", needed < cache_bytes * 0.1,
          f"needs {needed/1e6:.1f} MB to make progress, cache is {cache_bytes/1e6:.1f} MB")


def test_plan_group_respects_budget():
    """A tight budget must force smaller batches rather than overshoot."""
    print("\nThe rescue must shrink its batch size when memory is tight")
    c = SwitchableKVCache(nbits=16, block_size=128, shadow=False)
    _feed(c, layers=2, steps=16, chunk=128, h=4, d=128)
    blk = c.max_block_bytes()

    # The cache holds fewer blocks per layer than the requested group, and plan_group
    # caps at what is actually held -- batching more blocks than exist buys nothing and
    # would only inflate the memory estimate.
    held = max(len(bl) for i in range(len(c._kb)) for bl in (c._kb[i], c._vb[i]))
    generous = c.plan_group(32, budget_bytes=10 ** 12)
    check("a huge budget allows as large a group as there are blocks",
          generous == min(32, held), f"{generous} (cache holds {held} blocks per layer)")

    tight = c.plan_group(32, budget_bytes=int(blk * 12))
    check("a tight budget shrinks the group", tight < 32, f"{tight} instead of 32")
    check("but never below 1", tight >= 1, f"{tight}")

    starved = c.plan_group(32, budget_bytes=1)
    check("an impossible budget still yields a usable group of 1", starved == 1)

    # Correctness must not depend on how the budget happened to shrink the batch.
    outs = []
    for b in (10 ** 12, int(blk * 12), 1):
        torch.manual_seed(3)
        cc = SwitchableKVCache(nbits=16, block_size=32, shadow=True)
        _feed(cc, layers=2, steps=10)
        cc.switch_to(8, budget_bytes=b)
        outs.append(cc[0][0])
    check("result identical whatever the budget forced", torch.equal(outs[0], outs[2]))
    check("and identical for the middle budget too", torch.equal(outs[0], outs[1]))


def test_policy_logic():
    print("\nMemoryPolicy decisions")
    p = MemoryPolicy(trigger_tokens=4096, reserve_bytes=0, quality_floor=4, cooldown_tokens=0)
    bpt = 112 * 1024
    t, w = p.decide(current_nbits=16, seq_len=1000, free_bytes=int(50e9), bytes_per_token=bpt)
    check("plenty of room -> no action", t is None, w)
    t, w = p.decide(current_nbits=16, seq_len=50_000, free_bytes=int(0.1e9), bytes_per_token=bpt)
    check("low headroom -> shrink to INT8", t == 8, w)
    t, w = p.decide(current_nbits=8, seq_len=90_000, free_bytes=int(0.1e9), bytes_per_token=bpt/2)
    check("still low -> shrink to INT4", t == 4, w)
    t, w = p.decide(current_nbits=4, seq_len=200_000, free_bytes=int(1e7), bytes_per_token=bpt/4)
    check("at the floor -> stop", t is None, w)
    pf = MemoryPolicy(trigger_tokens=4096, reserve_bytes=0, quality_floor=8, cooldown_tokens=0)
    t, w = pf.decide(current_nbits=8, seq_len=90_000, free_bytes=int(1e7), bytes_per_token=bpt/2)
    check("Quality Guard blocks INT4 when the floor is INT8", t is None, w)
    pc = MemoryPolicy(trigger_tokens=4096, reserve_bytes=0, cooldown_tokens=5000)
    pc.note_switch(10_000)
    t, w = pc.decide(current_nbits=16, seq_len=11_000, free_bytes=int(1e7), bytes_per_token=bpt)
    check("cooldown prevents thrashing", t is None, w)


def test_policy_simulation():
    print("\nPolicy simulation -- how far does each strategy get on a 15 GB T4?")
    spec = LLAMA_3_2_3B
    total, other = int(15.0e9 * 0.92), int(spec.weight_bytes + 0.8e9)
    bpt = spec.bytes_per_token_map()
    fixed = {}
    for nb in (16, 8, 4):
        r = simulate(MemoryPolicy(trigger_tokens=0, reserve_bytes=0, quality_floor=nb),
                     total_bytes=total, bytes_per_token=bpt, start_nbits=nb,
                     other_bytes=other)
        fixed[nb] = r["reached_tokens"]
        print(f"    always-{'FP16' if nb==16 else f'INT{nb}':<5}: {r['reached_tokens']:>8,} tokens")
    ad = simulate(MemoryPolicy(trigger_tokens=4096, reserve_bytes=0, quality_floor=4,
                               cooldown_tokens=2048),
                  total_bytes=total, bytes_per_token=bpt, start_nbits=16, other_bytes=other)
    print(f"    adaptive   : {ad['reached_tokens']:>8,} tokens "
          f"({ad['n_switches']} rescues, ends at INT{ad['final_nbits']})")
    check("adaptive beats always-FP16 by a lot", ad["reached_tokens"] > 3 * fixed[16],
          f"{ad['reached_tokens']:,} vs {fixed[16]:,}")
    check("adaptive starts at full precision", ad["switches"][0]["frm"] == 16)
    check("adaptive rescues more than once", ad["n_switches"] >= 2, f"{ad['n_switches']}")
    check("adaptive reaches always-INT4's ceiling", ad["reached_tokens"] > 0.9 * fixed[4],
          f"{ad['reached_tokens']:,} vs {fixed[4]:,}")
    check("adaptive keeps full precision as long as possible",
          ad["switches"][0]["seq_len"] > 0.8 * fixed[16],
          f"first rescue at {ad['switches'][0]['seq_len']:,}, FP16 wall {fixed[16]:,}")


def test_adaptive_cache():
    print("\nAdaptiveKVCache -- the system end to end")
    p = MemoryPolicy(trigger_tokens=10 ** 9, reserve_bytes=0, cooldown_tokens=0)
    c = AdaptiveKVCache(policy=p, nbits=16, block_size=32, shadow=True,
                        check_every=16, verbose=False)
    _feed(c, layers=2, steps=10)
    check("impossible trigger forces a rescue", len(c.switch_log) >= 1,
          f"{len(c.switch_log)} rescues")
    check("rescue tagged memory-triggered", all(s.trigger == "memory" for s in c.switch_log))
    check("monitoring overhead recorded", c.overhead_us() >= 0,
          f"{c.overhead_us():.1f} us over {c._checks} checks")
    check("trace captured for plotting", len(c.trace) > 0, f"{len(c.trace)} points")
    check("report renders", "AdaptiveKVCache" in c.report())
    calm = AdaptiveKVCache(policy=MemoryPolicy(trigger_tokens=0), nbits=16, block_size=32,
                           shadow=True, check_every=16, verbose=False)
    _feed(calm, layers=2, steps=10)
    check("no rescue when there is room", len(calm.switch_log) == 0)
    check("baseline fixed_cache has no policy", not hasattr(fixed_cache(8), "policy"))


def test_capacity():
    """Effective capacity gain is SMALLER than the raw storage ratio -- and that gap is
    itself the finding.

    Storage shrinks 1.88x going FP16 -> INT8. Capacity does not, because the stock
    attention path rebuilds each layer in FP16 on every forward pass and that transient
    does not shrink with the stored precision. Part of the saving is handed straight back.

    Assuming capacity scales with the storage ratio overpredicted the real OOM points by
    15.3% on average across three models; the two-term model gets it to 6.5%.
    """
    print("\nCapacity -- the headline memory result")
    rows = capacity_table(LLAMA_3_2_3B, free_gb=13.8)
    for r in rows:
        print(f"    {r['precision']:<5} {r['kv_kb_per_token']:>6.1f} KB/tok "
              f"{r['max_context']:>9,} tokens  ({r['vs_fp16']}x)")

    storage_ratio = (LLAMA_3_2_3B.kv_bytes_per_token(16)
                     / LLAMA_3_2_3B.kv_bytes_per_token(8))
    check("INT8 increases capacity", rows[1]["vs_fp16"] > 1.5, f"{rows[1]['vs_fp16']}x")
    check("INT4 increases it further", rows[2]["vs_fp16"] > rows[1]["vs_fp16"],
          f"{rows[2]['vs_fp16']}x > {rows[1]['vs_fp16']}x")
    check("capacity gain is BELOW the raw storage ratio",
          rows[1]["vs_fp16"] < storage_ratio,
          f"capacity {rows[1]['vs_fp16']}x vs storage {storage_ratio:.2f}x -- "
          "the FP16 rebuild transient does not shrink")
    check("FP16 wall is in a realistic range", 50_000 < rows[0]["max_context"] < 150_000,
          f"{rows[0]['max_context']:,} tokens")


def test_capacity_two_term_beats_flat_fraction():
    """The two-term model must reproduce the nine measured OOM points better than a flat
    usable fraction. These are real numbers from a T4 run across three models."""
    print("\nCapacity model checked against measured OOM points (T4, 3 models)")
    from kvlab.runtime import ModelSpec, max_context_for
    measured = [
        # spec,                                        free GB, {nbits: measured tokens}
        (ModelSpec("phi", 32, 32, 96, 3.82e9), 6.50, {16: 12987, 8: 25974, 4: 42328}),
        (ModelSpec("llama", 28, 8, 128, 3.21e9), 2.32, {16: 13496, 8: 26992, 4: 40006}),
        (ModelSpec("qwen", 36, 2, 128, 3.09e9), 1.15, {16: 21164, 8: 32708, 4: 48581}),
    ]
    two_term, flat = [], []
    for spec, free, meas in measured:
        kv16 = spec.kv_bytes_per_token(16)
        for nb, actual in meas.items():
            p2 = max_context_for(free, spec.kv_bytes_per_token(nb), kv16, spec.n_layers)
            p1 = int(free * 1e9 * 0.65 / spec.kv_bytes_per_token(nb))
            two_term.append(abs(p2 - actual) / actual * 100)
            flat.append(abs(p1 - actual) / actual * 100)
    m2, m1 = sum(two_term) / len(two_term), sum(flat) / len(flat)
    print(f"    flat 0.65 fraction : {m1:5.1f}% mean absolute error")
    print(f"    two-term model     : {m2:5.1f}% mean absolute error")
    check("two-term model beats the flat fraction", m2 < m1, f"{m2:.1f}% vs {m1:.1f}%")
    check("two-term error is acceptable", m2 < 10.0, f"{m2:.1f}%")
    check("worst single point is bounded", max(two_term) < 20.0,
          f"{max(two_term):.1f}%")


def test_bytes_per_token():
    print("\nKV bytes per token, from real configs")
    l16 = kv_bytes_per_token(16, 28, 8, 128)
    q16 = kv_bytes_per_token(16, 36, 2, 128)
    check("Llama-3.2-3B is 112 KB/token", abs(l16 / 1024 - 112) < 0.1, f"{l16/1024:.1f} KB")
    check("Qwen2.5-3B is 36 KB/token", abs(q16 / 1024 - 36) < 0.1, f"{q16/1024:.1f} KB")
    l8 = kv_bytes_per_token(8, 28, 8, 128)
    check("INT8 reduction accounts for scale overhead", 1.85 < l16 / l8 < 1.92,
          f"{l16/l8:.3f}x not 2.000x -- scales cost {(l8-l16/2)/l8*100:.1f}%")
    check("Qwen's wall is much further out than Llama's",
          QWEN_2_5_3B.kv_bytes_per_token(16) < LLAMA_3_2_3B.kv_bytes_per_token(16) / 2.5,
          "the reason predictions must come from the loaded model's own config")


def test_layouts_agree():
    """paged and contiguous must return IDENTICAL VALUES.

    They differ in how much they keep resident -- see `test_contiguous_costs_memory` --
    but the numbers handed to attention must be the same, or a layout comparison is
    comparing two different computations.

    This test used to run at nbits=16 ONLY, where `dequantize` is a passthrough so the
    contiguous path allocates nothing extra. Its "storage cost identical" assertion could
    therefore never fail, and a 3x memory regression passed it every time. It now sweeps
    the quantized precisions too, and the storage claim it makes is the one that is
    actually true: the COMPRESSED footprint matches.
    """
    print("\nLayout: paged and contiguous must be numerically identical")
    for nb in (16, 8, 4):
        outs, sizes = {}, {}
        for layout in ("paged", "contiguous"):
            torch.manual_seed(5)
            c = SwitchableKVCache(nbits=nb, block_size=32, shadow=False, layout=layout)
            _feed(c, layers=2, steps=10)
            outs[layout] = c[0]
            sizes[layout] = c.quantized_bytes()
            check(f"INT{nb:<2} {layout:<10} assembles the right length",
                  c.get_seq_length() == outs[layout][0].shape[-2])
        check(f"INT{nb:<2} keys identical across layouts",
              torch.equal(outs["paged"][0], outs["contiguous"][0]))
        check(f"INT{nb:<2} values identical across layouts",
              torch.equal(outs["paged"][1], outs["contiguous"][1]))
        check(f"INT{nb:<2} compressed footprint identical across layouts",
              sizes["paged"] == sizes["contiguous"],
              f"{sizes['paged']} vs {sizes['contiguous']}")
    outs = {}

    for layout in ("paged", "contiguous"):
        torch.manual_seed(5)
        c = SwitchableKVCache(nbits=16, block_size=32, shadow=False, layout=layout)
        _feed(c, layers=2, steps=10)
        c.switch_to(8)
        outs[layout] = c[0][0]
    check("still identical after a rescue", torch.equal(outs["paged"], outs["contiguous"]))
    try:
        SwitchableKVCache(layout="block-sparse")
        check("block-sparse rejected as a layout", False, "should have raised")
    except ValueError:
        check("block-sparse rejected as a layout", True,
              "it reads fewer blocks, so it is sparsity, not layout")


def test_quality_floor_is_derived():
    """The safety rule must come from measurement, not be hard-coded to the bottom rung.

    Every earlier run set quality_floor=4 -- the lowest precision available -- so the
    guard could never refuse anything. It was a component that existed but was inert.
    """
    print("\nQuality floor must be derived from measured perplexity")
    from kvlab.quality import derive_quality_floor

    floor, rows = derive_quality_floor({16: 10.0, 8: 10.1, 4: 10.15}, tolerance=0.02)
    check("all precisions admissible when quality holds", floor == 4, f"floor INT{floor}")

    floor, rows = derive_quality_floor({16: 10.0, 8: 10.1, 4: 13.0}, tolerance=0.02)
    check("INT4 excluded when it degrades quality", floor == 8,
          f"floor INT{floor} (INT4 was +30%)")
    check("the excluded row is marked inadmissible",
          not [r for r in rows if r["nbits"] == 4][0]["admissible"])

    floor, _ = derive_quality_floor({16: 10.0, 8: 14.0, 4: 20.0}, tolerance=0.02)
    check("only FP16 admissible when both degrade", floor == 16, f"floor FP{floor}")

    p = MemoryPolicy(trigger_tokens=4096, reserve_bytes=0, quality_floor=8,
                     cooldown_tokens=0)
    t, why = p.decide(current_nbits=8, seq_len=99_000, free_bytes=1,
                      bytes_per_token=112 * 1024)
    check("a derived floor actually blocks the controller", t is None, why)


def test_corpus_is_fit_for_purpose():
    """The accuracy corpus must not repeat inside the window it will be scored on.

    The first accuracy run reported perplexity 1.02-1.05 for every precision and
    concluded INT4 was free. The cause was a 523-character passage tiled to length: over
    an 8,000-character window it appeared ~15 times, so the model recited it. Quantization
    error cannot appear in text a model has memorised, and the failure was silent.
    """
    print("\nAccuracy corpus must not repeat inside the scored window")
    from kvlab import corpus

    old = corpus.assess_corpus("x" * 523, 8000)
    check("the OLD tiled fallback is detected as inadequate", not old["adequate"],
          f"ratio {old['repetition_ratio']}, repeats {old['repeats_in_window']}x")

    gen = corpus.generated_text(16000, seed=0)
    for window in (8000, 16000):
        a = corpus.assess_corpus(gen, window)
        check(f"generated corpus is adequate for a {window}-char window", a["adequate"],
              f"ratio {a['repetition_ratio']}")

    sentences = [s for s in gen.split(". ") if s]
    unique = len(set(sentences))
    check("generated sentences do not repeat", unique == len(sentences),
          f"{unique}/{len(sentences)} distinct")

    determ = corpus.generated_text(4000, seed=0) == corpus.generated_text(4000, seed=0)
    check("generation is deterministic for a fixed seed", determ)

    for ppl, expect in ((1.0409, False), (1.03, False), (6.8, True), (12.4, True),
                        (2500.0, False)):
        ok, _ = corpus.perplexity_is_plausible(ppl)
        check(f"perplexity {ppl:>8.4f} judged {'plausible' if expect else 'implausible'}",
              ok == expect)


def test_quality_guard_refuses():
    """The Quality Guard must be able to say NO -- and must flag untrustworthy input.

    In every run so far the floor was INT4, the lowest rung, so the guard could never
    refuse anything. A guard that cannot fail is not a guard, so this drives it with
    perplexity values that force each possible verdict.
    """
    print("\nQuality Guard must be able to refuse a precision")
    from kvlab import corpus
    from kvlab.quality import guard_verdict

    good = corpus.generated_text(16000, seed=1)

    v = guard_verdict({16: 8.00, 8: 8.05, 4: 8.10}, good, 8000, tolerance=0.02)
    check("all precisions allowed when quality holds", v["floor"] == 4,
          f"floor INT{v['floor']}")
    check("verdict marked trustworthy on adequate text", v["trustworthy"])

    v = guard_verdict({16: 8.00, 8: 8.05, 4: 11.00}, good, 8000, tolerance=0.02)
    check("INT4 REFUSED when it costs 37% perplexity", v["floor"] == 8,
          f"floor INT{v['floor']}")
    check("the refused row is marked inadmissible",
          not [r for r in v["rows"] if r["nbits"] == 4][0]["admissible"])

    v = guard_verdict({16: 8.00, 8: 12.0, 4: 20.0}, good, 8000, tolerance=0.02)
    check("only FP16 allowed when both low-bit formats degrade", v["floor"] == 16,
          f"floor FP{v['floor']}")

    v = guard_verdict({16: 8.00, 8: 8.05, 4: 8.10}, good, 8000, tolerance=0.001)
    check("a stricter tolerance refuses more", v["floor"] > 4,
          f"floor INT{v['floor']} at 0.1% tolerance")

    # The failure mode that produced the meaningless first run must now be caught.
    bad = "x" * 523
    v = guard_verdict({16: 1.0409, 8: 1.0410, 4: 1.0458}, bad, 8000, tolerance=0.02)
    check("a repetitive corpus is marked NOT trustworthy", not v["trustworthy"])
    check("an implausible FP16 perplexity is rejected", not v["plausible"],
          f"{len(v['reasons'])} reason(s) recorded")
    check("the reasons name the actual defect",
          any("repeat" in r or "repetitive" in r for r in v["reasons"]))

    v = guard_verdict({16: 8.0, 8: 8.05, 4: 8.1}, good, 8000, is_real_prose=False)
    check("synthetic text is flagged as indicative only", not v["trustworthy"],
          "|".join(v["reasons"])[:60])


def test_reader_matches_reference():
    """The Reader must compute EXACTLY the same attention as the full-rebuild path.

    It walks the cache a group of blocks at a time and folds each into a running softmax,
    so the whole cache is never expanded to full precision. That is only worth anything if
    the answer is identical -- a cheaper path computing a different result is not a
    cheaper path.
    """
    print("\nReader must match the full-rebuild attention exactly")
    from kvlab.reader import fused_attention, reference_attention

    for nbits in (16, 8, 4):
        torch.manual_seed(3)
        c = SwitchableKVCache(nbits=nbits, block_size=32, shadow=False)
        for _ in range(12):
            c.update(torch.randn(1, 2, 16, 64, dtype=DT, device=DEV),
                     torch.randn(1, 2, 16, 64, dtype=DT, device=DEV), 0)
        keys, values = c[0]
        q = torch.randn(1, 2, 1, 64, dtype=DT, device=DEV)
        ref = reference_attention(q, keys, values)
        for g in (1, 4, 32):
            out = fused_attention(q, c._kb[0], c._vb[0], c._kr[0], c._vr[0], group=g)
            rel = ((out.float() - ref.float()).norm()
                   / ref.float().norm().clamp(min=1e-30)).item()
            check(f"nbits={nbits:>2} group={g:>2} matches the reference", rel < 1e-4,
                  f"rel_err {rel:.2e}")

    # Multi-query, so the online-softmax rescaling is exercised per query row.
    torch.manual_seed(9)
    c = SwitchableKVCache(nbits=8, block_size=32, shadow=False)
    for _ in range(10):
        c.update(torch.randn(1, 2, 16, 64, dtype=DT, device=DEV),
                 torch.randn(1, 2, 16, 64, dtype=DT, device=DEV), 0)
    keys, values = c[0]
    q = torch.randn(1, 2, 5, 64, dtype=DT, device=DEV)
    ref = reference_attention(q, keys, values)
    out = fused_attention(q, c._kb[0], c._vb[0], c._kr[0], c._vr[0], group=3)
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    check("5 queries at once still match", rel < 1e-4, f"rel_err {rel:.2e}")

    # An empty residual buffer must not break the accumulation.
    torch.manual_seed(11)
    c = SwitchableKVCache(nbits=4, block_size=32, shadow=False)
    for _ in range(8):
        c.update(torch.randn(1, 2, 32, 64, dtype=DT, device=DEV),
                 torch.randn(1, 2, 32, 64, dtype=DT, device=DEV), 0)
    tail = c._kr[0].shape[-2] if c._kr[0] is not None else 0
    keys, values = c[0]
    q = torch.randn(1, 2, 1, 64, dtype=DT, device=DEV)
    out = fused_attention(q, c._kb[0], c._vb[0], c._kr[0], c._vr[0], group=4)
    rel = ((out.float() - reference_attention(q, keys, values).float()).norm()
           / reference_attention(q, keys, values).float().norm()).item()
    check(f"empty residual ({tail} tail tokens) handled", rel < 1e-4, f"rel_err {rel:.2e}")


def test_reader_avoids_the_full_rebuild():
    """The Reader's working memory must scale with the GROUP, not with the cache."""
    print("\nReader must not expand the whole cache")
    from kvlab.reader import compare_paths

    c = SwitchableKVCache(nbits=4, block_size=128, shadow=False)
    for _ in range(24):
        c.update(torch.randn(1, 4, 128, 128, dtype=DT, device=DEV),
                 torch.randn(1, 4, 128, 128, dtype=DT, device=DEV), 0)

    r = compare_paths(c, layer_idx=0, group=4, repeats=3)
    check("both paths agree numerically", r["agrees"],
          f"rel_err {r['rel_error']:.2e}, cosine {r['cosine']:.6f}")
    check("cache is large enough for the comparison to mean something",
          r["blocks"] >= 20, f"{r['blocks']} blocks, {r['seq_len']:,} tokens")
    if DEV == "cuda":
        check("Reader uses less working memory than the rebuild",
              r["reader_peak_mb"] < r["rebuild_peak_mb"],
              f"reader {r['reader_peak_mb']:.1f} MB vs rebuild "
              f"{r['rebuild_peak_mb']:.1f} MB")
    else:
        check("peak-memory tracking is GPU-only (skipped on CPU)", True)

    small = compare_paths(c, layer_idx=0, group=1, repeats=2)
    big = compare_paths(c, layer_idx=0, group=16, repeats=2)
    check("both group sizes still agree with the reference",
          small["agrees"] and big["agrees"])
    if DEV == "cuda":
        check("a smaller group uses no more memory than a larger one",
              small["reader_peak_mb"] <= big["reader_peak_mb"] * 1.5,
              f"group=1 {small['reader_peak_mb']:.1f} MB vs "
              f"group=16 {big['reader_peak_mb']:.1f} MB")


def test_calibrated_capacity_beats_the_formula():
    """Predicting from a MEASURED wall must beat predicting from reported free memory.

    Nine real out-of-memory points, three models. The formula that starts from
    `free_bytes()` minus a fitted overhead was off by 83% on average, with every error
    positive -- the signature of a systematically under-reported budget rather than
    noise. `free_bytes()` cannot see PyTorch's reserved-but-unallocated pool, so the
    prediction began from less memory than was really available.

    Calibrating from the FP16 wall the run actually hit cancels that error, because the
    budget becomes whatever the measurement implies it was.
    """
    print("\nCapacity: calibrating from a measured wall vs predicting from free memory")
    from kvlab.runtime import (BASE_OVERHEAD_GB, DEQUANT_ALPHA, ModelSpec,
                               calibrate_from_wall, max_context_for,
                               predict_from_calibration)

    # (spec, free_gb the formula was given, measured walls) -- from the 2026-07-27 run.
    obs = [
        (ModelSpec("phi", 32, 32, 96, 3.82e9), 4.15, {16: 11544, 8: 23088, 4: 38480}),
        (ModelSpec("llama", 28, 8, 128, 3.21e9), 1.89, {16: 16870, 8: 35186, 4: 50610}),
        (ModelSpec("qwen", 36, 2, 128, 3.09e9), 0.89, {16: 33189, 8: 51948, 4: 78403}),
    ]

    formula, calibrated, signs = [], [], []
    for spec, free_gb, meas in obs:
        kv16 = spec.kv_bytes_per_token(16)
        for nb, actual in meas.items():
            p = max_context_for(free_gb, spec.kv_bytes_per_token(nb), kv16,
                                spec.n_layers, BASE_OVERHEAD_GB, DEQUANT_ALPHA)
            formula.append(abs(p - actual) / actual * 100)
            signs.append(p < actual)
        budget = calibrate_from_wall(spec, meas[16])
        for nb in (8, 4):
            p = predict_from_calibration(spec, budget, nb)
            calibrated.append(abs(p - meas[nb]) / meas[nb] * 100)

    f_mae = sum(formula) / len(formula)
    c_mae = sum(calibrated) / len(calibrated)
    print(f"    formula from free_bytes()      : {f_mae:5.1f}% mean absolute error")
    print(f"    calibrated from the FP16 wall  : {c_mae:5.1f}% mean absolute error")

    check("every formula error under-predicts", all(signs),
          "one-directional error means a wrong input, not noise")
    check("calibration beats the formula", c_mae < f_mae, f"{c_mae:.1f}% vs {f_mae:.1f}%")
    check("calibration is a large improvement", c_mae < f_mae / 3,
          f"{f_mae/c_mae:.1f}x better")
    check("calibrated error is usable", c_mae < 20.0, f"{c_mae:.1f}%")

    # The calibration point must reproduce itself exactly, or the arithmetic is wrong.
    spec, _, meas = obs[1]
    budget = calibrate_from_wall(spec, meas[16])
    back = predict_from_calibration(spec, budget, 16)
    check("the FP16 wall reproduces itself exactly", abs(back - meas[16]) <= 1,
          f"{back:,} vs {meas[16]:,}")


def test_allocatable_exceeds_driver_free():
    """`allocatable_bytes()` must never report less than the driver's free figure.

    It adds PyTorch's reserved-but-unallocated pool, which a new tensor can occupy even
    though the driver counts it as used. That gap is what made every capacity prediction
    under-shoot.
    """
    print("\nAllocatable memory must include PyTorch's reclaimable pool")
    from kvlab.core import allocatable_bytes, free_bytes

    drv, alloc = free_bytes(), allocatable_bytes()
    check("allocatable >= driver-reported free", alloc >= drv,
          f"{alloc/1e9:.3f} GB vs {drv/1e9:.3f} GB")
    if DEV == "cuda":
        hold = torch.empty(int(2e8), dtype=torch.float16, device=DEV)
        del hold                                  # freed by PyTorch, still reserved
        gap = allocatable_bytes() - free_bytes()
        check("the reclaimable pool is detected after a free", gap > 0,
              f"{gap/1e6:.0f} MB reserved but not allocated")
    else:
        check("reclaimable-pool detection is GPU-only (skipped on CPU)", True)


def test_evaluation_section_renders():
    """The paper-section generator must run against a REAL Env and a realistic frame.

    This test exists because the generator crashed in Colab after a twenty-minute sweep
    with `AttributeError: 'Env' object has no attribute 'seed'`. Nothing exercised
    evaluation.py, so a field it read but Env did not define went unnoticed until the
    most expensive possible moment. Building the Env with core.detect() rather than a
    stub is the point: a hand-written stub would have had whatever fields the generator
    happened to want, and would have passed while the real object failed.
    """
    print("\nPaper-section generator (runs against a real Env)")
    import pandas as pd
    from kvlab import core, evaluation
    from kvlab.runtime import ModelSpec, leave_one_out

    env = core.detect(seed=0)          # the real object, not a stand-in
    specs = {"a/Phi": ModelSpec("a/Phi", 32, 32, 96, 3.8e9),
             "b/Llama": ModelSpec("b/Llama", 28, 8, 128, 3.2e9)}
    rows = []
    for model, base in (("Phi", 12987), ("Llama", 13496)):
        for strat, mult, nb, fp in (("always-FP16", 1.0, 16, base),
                                    ("always-INT8", 1.96, 8, 0),
                                    ("always-INT4", 3.1, 4, 0),
                                    ("adaptive", 3.0, 4, base // 2)):
            rows.append(dict(model=model, strategy=strat,
                             reached_tokens=int(base * mult), full_precision_tokens=fp,
                             final_nbits=nb, storage_gb=1.5, n_switches=2 if fp and nb == 4 else 0,
                             peak_extra_mb=34.1, switch_ms=185.0, monitor_us=178.0,
                             status="OOM"))
    df = pd.DataFrame(rows)
    obs = [(specs["a/Phi"], 6.5, {16: 12987, 8: 25493, 4: 42328}),
           (specs["b/Llama"], 2.32, {16: 13496, 8: 26510, 4: 40006})]

    section = evaluation.full_section(df, env, specs, {"block_size": "128"},
                                      loo=leave_one_out(obs))
    for n, needle in ((1, "EVALUATION OBJECTIVE"), (2, "EXPERIMENTAL SETUP"),
                      (3, "EVALUATION METRICS"), (4, "BASELINES"), (5, "RESULTS"),
                      (6, "ANALYSIS OF RESULTS"), (7, "ERROR AND FAILURE"),
                      (8, "COMPARISON WITH ALTERNATIVES"), (9, "LIMITATIONS")):
        check(f"subsection {n} present ({needle.lower()})", needle in section)

    check("a verdict was computed", any(v in section for v in ("SUPPORTED", "REJECTED")))
    check("no unformatted placeholders leaked", "{" not in section and "}" not in section)
    widest = max(len(ln) for ln in section.split("\n"))
    check("nothing overflows the page", widest <= 80, f"widest line {widest} chars")

    # A generator that only ever prints SUPPORTED proves nothing. Feed it data where
    # adaptive is clearly worse and confirm the verdict actually flips.
    bad = df.copy()
    bad.loc[bad.strategy == "adaptive", "reached_tokens"] = 100
    flipped = evaluation.analysis(bad, loo=None)
    check("a hypothesis the data contradicts is REJECTED", "REJECTED" in flipped,
          "verdicts are computed, not asserted")


def _resident_bytes(cache) -> int:
    """Every distinct storage the cache actually keeps alive, counted once.

    Deliberately walks `untyped_storage().data_ptr()` rather than summing `numel()`:
    a zero-length view reports numel 0 while pinning its parent, and that is precisely
    the bug this exists to catch. Two views of one allocation are counted once.
    """
    seen, total = set(), 0

    def add(t):
        nonlocal total
        if t is None:
            return
        s = t.untyped_storage()
        if s.data_ptr() in seen:
            return
        seen.add(s.data_ptr())
        total += s.nbytes()

    for i in range(len(cache._kb)):
        for blocks in (cache._kb[i], cache._vb[i]):
            for b in blocks:
                add(b.data); add(b.scale); add(b.zero)
        for buf in (cache._kr[i], cache._vr[i], cache._ks[i], cache._vs[i],
                    cache._kc[i], cache._vc[i]):
            add(buf)
    return total


def test_storage_bytes_matches_reality():
    """storage_bytes() must equal what the cache ACTUALLY holds, at every precision.

    Two real defects hid behind the old accounting, and both were invisible to every
    other test because each only showed up in a configuration nothing exercised:

      * the `contiguous` layout retained a full dequantized FP16 copy that was never
        counted, so INT8 reported 17.8 MB against 53.5 MB resident;
      * an exhausted residual left a ZERO-LENGTH VIEW pinning the whole FP16 feed
        tensor, worth ~400 MB per layer-set on Phi-3.5-mini at chunk 1024.

    Comparing the reported figure against a real storage walk catches both at once, and
    would have caught either one alone.
    """
    print("\nstorage_bytes() must equal what is actually resident")
    for layout in ("paged", "contiguous"):
        for nb in (16, 8, 4):
            c = SwitchableKVCache(nbits=nb, block_size=32, layout=layout)
            _feed(c, layers=2, steps=8, chunk=32)
            reported, actual = c.storage_bytes(), _resident_bytes(c)
            check(f"{layout:<10} INT{nb:<2} reported == resident",
                  reported == actual,
                  f"{reported:,} vs {actual:,}"
                  + ("" if reported == actual else f"  ({actual/max(reported,1):.2f}x)"))

    # The residual must actually be released, not merely uncounted.
    c = SwitchableKVCache(nbits=8, block_size=32)
    _feed(c, layers=2, steps=4, chunk=32)
    check("exhausted residual is released, not left as a 0-length view",
          all(c._kr[i] is None or c._kr[i].shape[-2] > 0 for i in range(len(c._kb))))

    # At FP16 the blocks ARE views of the residual's parent, so it must be kept.
    f = SwitchableKVCache(nbits=16, block_size=32)
    _feed(f, layers=1, steps=4, chunk=32)
    check("FP16 keeps its residual (blocks alias that parent)",
          f.storage_bytes() == _resident_bytes(f))


def test_contiguous_costs_memory():
    """The layout axis is a space-for-time trade and must be reported as one.

    `contiguous` caches the dequantized cache between passes; `paged` rebuilds it each
    time. They do NOT hold the same bytes, and the comment that said they did is what
    let a 3x memory increase be published as a free 3.16x speed-up.
    """
    print("\nLayout is a space-for-time trade, not a free win")
    sizes = {}
    for layout in ("paged", "contiguous"):
        c = SwitchableKVCache(nbits=8, block_size=32, layout=layout)
        _feed(c, layers=2, steps=8, chunk=32)
        sizes[layout] = (c.storage_bytes(), c.materialized_bytes(), c.quantized_bytes())
    check("paged materializes nothing between passes", sizes["paged"][1] == 0,
          f"{sizes['paged'][1]:,} bytes")
    check("contiguous DOES materialize an FP16 copy", sizes["contiguous"][1] > 0,
          f"{sizes['contiguous'][1]:,} bytes")
    check("contiguous therefore costs strictly more than paged",
          sizes["contiguous"][0] > sizes["paged"][0],
          f"{sizes['contiguous'][0]:,} vs {sizes['paged'][0]:,} "
          f"({sizes['contiguous'][0]/max(sizes['paged'][0],1):.2f}x)")
    check("the compressed footprint is identical either way",
          sizes["paged"][2] == sizes["contiguous"][2],
          "so the difference is entirely the materialized copy")


def test_bytes_per_token_matches_the_cache():
    """The analytic formula must equal what a real cache measures, for ANY head_dim.

    `test_bytes_per_token` only ever checked Llama and Qwen, which both have
    head_dim == block_size == 128 -- the one case where counting value scales as though
    they were per-channel happens to give the right answer. Phi-3.5-mini has head_dim 96
    and was under-counted by 1-2%, in the direction that overstates headroom.
    """
    print("\nkv_bytes_per_token must match a real cache at any head_dim")
    for name, n_kv, head_dim in (("Phi-3.5-mini", 32, 96), ("Llama-3.2-3B", 8, 128),
                                 ("Qwen2.5-3B", 2, 128), ("odd head_dim", 4, 80)):
        for nb in (8, 4):
            c = SwitchableKVCache(nbits=nb, block_size=128)
            k = torch.randn(1, n_kv, 128, head_dim, dtype=DT, device=DEV)
            c.update(k, k.clone(), 0)
            measured = c.storage_bytes() / 128
            formula = kv_bytes_per_token(nb, 1, n_kv, head_dim, 128)
            check(f"{name:<13} INT{nb} formula == measured",
                  abs(formula - measured) < 1,
                  f"{formula:,.0f} vs {measured:,.0f} B/token")


def test_policy_emergency_and_sizing():
    """Cooldown must not outrank an emergency, and one rung must not be assumed enough.

    In the executed run every second rescue fired exactly `cooldown_tokens` after the
    first, on all three models, having spent 2,048 tokens at ZERO headroom -- the
    cooldown was checked first and unconditionally.
    """
    print("\nPolicy: emergencies outrank the cooldown, and steps are sized")
    bpt = {16: 114688.0, 8: 60928.0, 4: 32256.0}
    p = MemoryPolicy(trigger_tokens=4096, reserve_bytes=0, quality_floor=4,
                     cooldown_tokens=2048)
    p.note_switch(10_000)

    t, why = p.decide(current_nbits=8, seq_len=10_100, free_bytes=0,
                      bytes_per_token=bpt[8], bytes_per_token_at=bpt.get)
    check("zero headroom overrides the cooldown", t is not None, why)

    t, _ = p.decide(current_nbits=8, seq_len=10_100,
                    free_bytes=int(3000 * bpt[8]), bytes_per_token=bpt[8],
                    bytes_per_token_at=bpt.get)
    check("cooldown still holds while headroom remains", t is None,
          "3,000 tokens left, inside the cooldown")

    # One rung short: INT8 would still leave under the trigger, so it must take INT4.
    q = MemoryPolicy(trigger_tokens=4096, reserve_bytes=0, quality_floor=4)
    tight = int(4096 * bpt[8] * 0.9)
    sized, _ = q.decide(current_nbits=16, seq_len=20_000, free_bytes=tight,
                        bytes_per_token=bpt[16], bytes_per_token_at=bpt.get)
    unsized, _ = q.decide(current_nbits=16, seq_len=20_000, free_bytes=tight,
                          bytes_per_token=bpt[16])
    check("a sized step skips a rung that would not suffice", sized == 4, f"INT{sized}")
    check("without a projection it still takes one rung", unsized == 8, f"INT{unsized}")

    # Least aggressive sufficient rung. The window matters: free memory must leave FP16
    # BELOW the trigger (or nothing fires at all) while leaving INT8 above it (or INT8 is
    # not actually sufficient and INT4 is the right answer).
    roomy = int(4096 * bpt[8] * 1.2)
    r = MemoryPolicy(trigger_tokens=4096, reserve_bytes=0, quality_floor=4)
    check("test window is valid: FP16 short, INT8 sufficient",
          roomy / bpt[16] < 4096 <= roomy / bpt[8],
          f"FP16 {roomy/bpt[16]:,.0f} tokens, INT8 {roomy/bpt[8]:,.0f}")
    pick, _ = r.decide(current_nbits=16, seq_len=20_000, free_bytes=roomy,
                       bytes_per_token=bpt[16], bytes_per_token_at=bpt.get)
    check("picks the LEAST aggressive rung that suffices", pick == 8, f"INT{pick}")


def test_policy_is_target_aware():
    """A target-aware controller must stop shrinking once the job is deliverable.

    This is the study's primary reported failure: the fixed-target run drove to INT4 on
    3/3 models and delivered a cache byte-identical to always-INT4, so the experiment
    compared two names for the same object.
    """
    print("\nPolicy: target awareness stops the dive to the floor")
    bpt = {16: 114688.0, 8: 60928.0, 4: 32256.0}
    free = int(3000 * bpt[8])

    aware = MemoryPolicy(trigger_tokens=4096, reserve_bytes=0, quality_floor=4,
                         target_tokens=27_000)
    blind = MemoryPolicy(trigger_tokens=4096, reserve_bytes=0, quality_floor=4)
    ta, _ = aware.decide(current_nbits=8, seq_len=25_000, free_bytes=free,
                         bytes_per_token=bpt[8], bytes_per_token_at=bpt.get)
    tb, _ = blind.decide(current_nbits=8, seq_len=25_000, free_bytes=free,
                         bytes_per_token=bpt[8], bytes_per_token_at=bpt.get)
    check("target-aware holds when the remainder fits", ta is None,
          "2,000 tokens still needed, headroom for 3,000")
    check("target-blind shrinks anyway", tb is not None, f"-> INT{tb}")

    # End to end, at the Llama fixed-target value the run actually measured.
    total = int(2.7e9)
    a = simulate(MemoryPolicy(trigger_tokens=4096, reserve_bytes=int(0.8e9),
                              quality_floor=4, cooldown_tokens=2048,
                              target_tokens=29_184),
                 total_bytes=total, bytes_per_token=bpt, max_tokens=29_184)
    b = simulate(MemoryPolicy(trigger_tokens=4096, reserve_bytes=int(0.8e9),
                              quality_floor=4, cooldown_tokens=2048),
                 total_bytes=total, bytes_per_token=bpt, max_tokens=29_184)
    check("both deliver the target", a["reached_tokens"] == b["reached_tokens"] == 29_184,
          f"{a['reached_tokens']:,} tokens")
    check("target-aware ends at a HIGHER precision",
          a["final_nbits"] > b["final_nbits"],
          f"INT{a['final_nbits']} vs INT{b['final_nbits']} -- equal context, "
          "better quality")


def test_removed_policy_field_is_tolerated():
    """A policy file written before `allow_upgrade` was removed must still load."""
    print("\nPolicy files from earlier runs must still load")
    import json
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump({"trigger_tokens": 512, "reserve_bytes": 0, "quality_floor": 8,
                   "cooldown_tokens": 64, "allow_upgrade": True, "ladder": [16, 8, 4]},
                  fh)
        path = fh.name
    p = MemoryPolicy.load(path)
    check("unknown field ignored rather than raising", p.trigger_tokens == 512,
          "allow_upgrade was removed; loading must not crash")
    check("allow_upgrade really is gone", not hasattr(p, "allow_upgrade"),
          "a documented option that did nothing is worse than no option")


def main() -> int:
    print(f"kvlab self-test  |  device={DEV}  dtype={DT}")
    print("=" * 72)
    for fn in (test_packing, test_roundtrip, test_degenerate, test_channel_axis,
               test_fp16_exact, test_quantized_cache, test_shadow_agrees,
               test_storage_shrinks, test_storage_bytes_is_incremental,
               test_switch_basic, test_switch_group_equivalence,
               test_switch_memory_bound, test_plan_group_respects_budget,
               test_policy_logic, test_policy_simulation, test_adaptive_cache,
               test_capacity, test_capacity_two_term_beats_flat_fraction,
               test_bytes_per_token, test_bytes_per_token_matches_the_cache,
               test_layouts_agree, test_storage_bytes_matches_reality,
               test_contiguous_costs_memory, test_policy_emergency_and_sizing,
               test_policy_is_target_aware, test_removed_policy_field_is_tolerated,
               test_quality_floor_is_derived, test_corpus_is_fit_for_purpose,
               test_quality_guard_refuses, test_reader_matches_reference,
               test_reader_avoids_the_full_rebuild,
               test_calibrated_capacity_beats_the_formula,
               test_allocatable_exceeds_driver_free,
               test_evaluation_section_renders):
        try:
            fn()
        except Exception as exc:                            # noqa: BLE001
            import traceback
            check(f"{fn.__name__} raised", False, f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
    print("=" * 72)
    bad = [n for n, ok in _r if not ok]
    print(f"{len(_r) - len(bad)}/{len(_r)} checks passed")
    if bad:
        print("\nFAILED:")
        for n in bad:
            print(f"  - {n}")
        return 1
    print("\nAll green.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
