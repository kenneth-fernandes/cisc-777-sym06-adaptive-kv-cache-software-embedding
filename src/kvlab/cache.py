"""SwitchableKVCache -- the Storage component, and the thing the rescue acts on.

Plugs into Hugging Face Transformers through the standard `Cache` interface, so a stock
`model.generate()` uses it with no patching at all.

THE CENTRAL PROBLEM: A RESCUE THAT NEEDS MEMORY CANNOT ALLOCATE MEMORY
----------------------------------------------------------------------
A memory-triggered controller fires when the card is nearly full. But re-encoding the
cache is itself an allocation. The obvious implementation --

    new_blocks = [quantize(dequantize(b), nbits) for b in blocks]     # WRONG

-- builds an entire second copy before releasing the first, so it needs roughly 1.5x the
cache size *free* at precisely the moment almost nothing is free. The rescue crashes on
the thing it was called to prevent.

`switch_to` therefore works BLOCK BY BLOCK, IN PLACE. Each block is dequantized,
requantized, and written back over its own slot before the next is touched, so peak extra
memory is one block -- not a second cache:

    cache 3.7 GB, block 4 MB:
        naive     needs ~5.5 GB free  ->  OOM during the rescue
        in-place  needs ~12 MB free   ->  succeeds

That bound is what makes memory-triggered adaptation possible at all, and it is the piece
prior work does not have. KVQuant, KIVI and QServe fix precision before generation
starts; MiKV and ZipCache assign it offline by token importance. None re-encodes a cache
already in flight, so none of them ever needed this property.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .core import (CHANNEL, REQUANT_OVERHEAD, TOKEN, QTensor, dequantize, free_bytes,
                   kv_bytes_per_token, quantize, reset_peak, used_bytes)

try:
    from transformers.cache_utils import Cache as _HFCache
except Exception:  # pragma: no cover -- allows testing without transformers installed
    _HFCache = object


@dataclass
class SwitchStats:
    """One recorded rescue. The raw material for the study's headline result."""
    from_nbits: int
    to_nbits: int
    seq_len: int
    wall_ms: float
    bytes_before: int
    bytes_after: int
    peak_extra_bytes: int          # proves the in-place bound actually held
    free_before: int
    free_after: int
    trigger: str = "manual"

    @property
    def freed(self) -> int:
        return self.bytes_before - self.bytes_after

    def as_row(self) -> dict:
        return dict(trigger=self.trigger, from_nbits=self.from_nbits,
                    to_nbits=self.to_nbits, seq_len=self.seq_len,
                    switch_ms=round(self.wall_ms, 2),
                    gb_before=round(self.bytes_before / 1e9, 4),
                    gb_after=round(self.bytes_after / 1e9, 4),
                    gb_freed=round(self.freed / 1e9, 4),
                    peak_extra_mb=round(self.peak_extra_bytes / 1e6, 2),
                    free_before_gb=round(self.free_before / 1e9, 3),
                    free_after_gb=round(self.free_after / 1e9, 3))

    def __str__(self) -> str:
        nm = lambda b: "FP16" if b == 16 else f"INT{b}"
        return (f"seq {self.seq_len:>7,} · {nm(self.from_nbits)} → {nm(self.to_nbits)}"
                f" · {self.wall_ms:7.1f} ms · {self.bytes_before/1e9:.2f} → "
                f"{self.bytes_after/1e9:.2f} GB (freed {self.freed/1e9:.2f})"
                f" · peak extra {self.peak_extra_bytes/1e6:6.1f} MB · [{self.trigger}]")


class SwitchableKVCache(_HFCache):
    """A KV cache whose precision can change while the model is mid-generation.

    Tokens accumulate in a small full-precision residual buffer and are committed as a
    quantized block once `block_size` of them exist -- mirroring KIVI, and producing the
    per-block scales a fused kernel would consume.

    Parameters
    ----------
    nbits      : 16, 8 or 4 -- starting precision.
    block_size : tokens per quantized block; also bounds a switch's extra memory.
    k_axis     : quantization axis for keys.   Default CHANNEL.
    v_axis     : quantization axis for values. Default TOKEN.
                 KIVI's finding is that key outliers are channel-aligned, so a per-token
                 scale is destroyed by a single extreme channel. Values do not have this.
    shadow     : keep a dequantized copy of committed blocks, rebuilt only on commit.
                 Much faster, but it defeats the memory saving -- so it is for quality
                 runs only, and any memory measurement must use shadow=False.
    """

    LAYOUTS = ("paged", "contiguous")

    def __init__(self, nbits: int = 16, block_size: int = 128,
                 k_axis: str = CHANNEL, v_axis: str = TOKEN, shadow: bool = False,
                 layout: str = "paged"):
        try:
            super().__init__()
        except Exception:
            pass
        if nbits not in (16, 8, 4):
            raise ValueError(f"nbits must be 16, 8 or 4; got {nbits}")
        if layout not in self.LAYOUTS:
            raise ValueError(f"layout must be one of {self.LAYOUTS}; got {layout!r}")
        self.nbits = nbits
        self.block_size = block_size
        self.k_axis, self.v_axis = k_axis, v_axis
        self.shadow = shadow
        # LAYOUT -- a SPACE-FOR-TIME trade, not two arrangements of the same bytes.
        #
        #   "paged"      every block is its own allocation, gathered AND dequantized by
        #                concatenation on each forward pass. This is how vLLM-style paged
        #                caches behave. Nothing dequantized survives the pass.
        #   "contiguous" the dequantized cache is materialized into ONE FP16 tensor per
        #                layer at commit time and REUSED across passes, so the per-step
        #                gather and dequantization leave the hot path entirely.
        #
        # READ THIS BEFORE QUOTING THE LAYOUT RESULT
        # -------------------------------------------
        # These two do NOT hold the same bytes, and this comment used to say they did.
        # "contiguous" retains the quantized blocks AND a full-precision copy of the whole
        # cache, so at INT8 it costs roughly 3x what "paged" costs -- more than plain
        # always-FP16 -- while `storage_bytes()` reported them as identical because it
        # counted only the quantized blocks. Measured at INT8, 4 layers, 2,048 tokens:
        #
        #     paged        17.8 MB reported   17.8 MB resident
        #     contiguous   17.8 MB reported   53.5 MB resident      <- 3.0x
        #     always-FP16                     32.0 MB resident
        #
        # So the axis is not "same bytes, different order". It is: cache the FP16
        # reconstruction, or rebuild it every pass. That is still a real and useful
        # result -- it isolates the reconstruction as the dominant decode cost, which is
        # exactly the transient reader.py removes -- but it must be reported with its
        # memory cost attached. `storage_bytes()` below now counts it so the trade cannot
        # hide again, and `materialized_bytes()` reports it separately.
        #
        # A genuinely byte-identical contiguous layout (one MERGED QUANTIZED tensor per
        # layer) is deliberately NOT implemented. Every block would then live inside one
        # allocation, so `switch_to` could not release memory group by group, and the
        # bounded rescue -- the study's one supported hypothesis -- would not hold. That
        # incompatibility is itself the reason every capacity measurement uses "paged".
        #
        # Block-sparse is deliberately NOT a layout here. It reads only some blocks, so it
        # computes a DIFFERENT answer -- that is a sparsity/eviction technique (H2O,
        # StreamingLLM), and the previous study's own related-work section calls it
        # "orthogonal to how surviving tokens are stored". Mixing it into a layout
        # comparison is what produced a 2-5x "speed-up" that was really just doing a
        # quarter of the work. It is measured separately, always with its accuracy cost.
        self.layout = layout
        self._kb: list[list[QTensor]] = []
        self._vb: list[list[QTensor]] = []
        self._kr: list = []
        self._vr: list = []
        self._ks: list = []
        self._vs: list = []
        self._kc: list = []      # contiguous layout: one merged tensor per layer
        self._vc: list = []
        self._seen_tokens = 0
        self._committed_bytes = 0        # kept incrementally; see storage_bytes()
        self.switch_log: list[SwitchStats] = []

    # ------------------------------------------------------- Transformers interface

    def _ensure(self, i: int) -> None:
        while len(self._kb) <= i:
            self._kb.append([]); self._vb.append([])
            for lst in (self._kr, self._vr, self._ks, self._vs, self._kc, self._vc):
                lst.append(None)

    def update(self, key_states, value_states, layer_idx: int, cache_kwargs=None):
        self._ensure(layer_idx)
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]
        self._kr[layer_idx] = (key_states if self._kr[layer_idx] is None else
                               torch.cat([self._kr[layer_idx], key_states], dim=-2))
        self._vr[layer_idx] = (value_states if self._vr[layer_idx] is None else
                               torch.cat([self._vr[layer_idx], value_states], dim=-2))
        self._commit(layer_idx)
        return self._assemble(layer_idx)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self._kb):
            return 0
        committed = sum(b.shape[-2] for b in self._kb[layer_idx])
        residual = 0 if self._kr[layer_idx] is None else self._kr[layer_idx].shape[-2]
        return committed + residual

    def get_max_length(self):
        return None

    def get_max_cache_shape(self):
        return None

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def __len__(self) -> int:
        return len(self._kb)

    def __getitem__(self, layer_idx: int):
        return self._assemble(layer_idx)

    def reorder_cache(self, beam_idx) -> None:
        raise NotImplementedError("beam search is out of scope; use greedy decoding")

    # -------------------------------------------------------------------- internals

    def _commit(self, i: int) -> None:
        changed = False
        while self._kr[i] is not None and self._kr[i].shape[-2] >= self.block_size:
            n = self.block_size
            kb, self._kr[i] = self._kr[i][..., :n, :], self._kr[i][..., n:, :]
            vb, self._vr[i] = self._vr[i][..., :n, :], self._vr[i][..., n:, :]
            kq = quantize(kb, self.nbits, self.k_axis)
            vq = quantize(vb, self.nbits, self.v_axis)
            self._kb[i].append(kq)
            self._vb[i].append(vq)
            self._committed_bytes += kq.nbytes() + vq.nbytes()
            changed = True
        if changed:
            # AN EXHAUSTED RESIDUAL IS A ZERO-LENGTH VIEW, AND A VIEW PINS ITS PARENT.
            #
            # Once the loop above drains the residual, `self._kr[i]` is a slice of shape
            # [B, H, 0, D] cut from the FP16 tensor that was just fed in. numel() is 0, so
            # `storage_bytes()` charged nothing for it -- but PyTorch keeps the entire
            # parent allocation alive while any view references it. Every layer therefore
            # pinned one full chunk of FP16 input, invisibly:
            #
            #     chunk=1024   Phi-3.5-mini  403 MB   (9.7% of its free-for-KV budget)
            #                  Llama-3.2-3B  117 MB   (6.2%)
            #                  Qwen2.5-3B     38 MB   (4.2%)
            #
            # Dropping the reference releases it; output is bit-identical, and `update()`,
            # `get_seq_length()` and `_assemble()` all already handle a None residual.
            #
            # Quantized storage only. At FP16 the committed blocks are themselves views of
            # that same parent, so it is genuinely still in use and this would free
            # nothing while making the bookkeeping wrong.
            if self.nbits != 16:
                for lst in (self._kr, self._vr):
                    if lst[i] is not None and lst[i].shape[-2] == 0:
                        lst[i] = None
            self._rebuild_views(i)

    def _rebuild_views(self, i: int) -> None:
        """Refresh whatever the chosen layout keeps materialized.

        Only called when a block commits -- once every `block_size` tokens -- not on every
        forward pass. That is the whole point of the contiguous layout: it pays a merge
        cost rarely in exchange for removing a gather from the hot path.
        """
        if self.shadow:
            self._ks[i] = self._cat(self._kb[i])
            self._vs[i] = self._cat(self._vb[i])
        if self.layout == "contiguous" and not self.shadow:
            self._kc[i] = self._cat(self._kb[i])
            self._vc[i] = self._cat(self._vb[i])

    @staticmethod
    def _cat(blocks):
        return torch.cat([dequantize(b) for b in blocks], dim=-2) if blocks else None

    def _assemble(self, i: int):
        if self.shadow:
            kc, vc = self._ks[i], self._vs[i]
        elif self.layout == "contiguous":
            kc, vc = self._kc[i], self._vc[i]          # already merged at commit time
        else:
            kc, vc = self._cat(self._kb[i]), self._cat(self._vb[i])   # paged: gather now
        kr, vr = self._kr[i], self._vr[i]
        if kc is None:
            return kr, vr
        if kr is None or kr.shape[-2] == 0:
            return kc, vc
        return torch.cat([kc, kr], dim=-2), torch.cat([vc, vr], dim=-2)

    # ------------------------------------------------------------------ measurement

    def storage_bytes(self) -> int:
        """Resident cost of the cache -- EVERYTHING it keeps alive between forward passes.

        This -- not `max_memory_allocated()` -- is the memory metric to report. Peak
        allocation also contains the transient dequantized tensor that exists only
        because stock attention needs full precision. A fused kernel removes that;
        the storage cost is what genuinely sets deployable context.

        `resident` is the operative word, and it is what this used to get wrong. The
        earlier version summed the quantized blocks and the residual only, so a
        materialized full-precision copy -- which `shadow=True` and the `contiguous`
        layout both hold ACROSS forward passes rather than within one -- was reported as
        free. Contiguous INT8 then measured 17.8 MB against 53.5 MB actually resident,
        and the layout comparison read as "identical bytes, 3x the speed" when it was
        really "3x the bytes, 3x the speed".

        The distinction that matters: a transient is something a fused kernel could
        remove, and is rightly excluded. A tensor that survives to the next token is
        storage, and is counted here.
        """
        return self._committed_bytes + self.residual_bytes() + self.materialized_bytes()

    def residual_bytes(self) -> int:
        """The full-precision tail not yet committed to a block.

        Committed bytes are tracked incrementally rather than recomputed. The obvious
        implementation sums over every block of every layer, which is O(blocks): at 60K
        tokens on a 36-layer model that is ~34,000 objects, and the memory-triggered
        controller calls this on EVERY check. Measured on a T4 it cost 23.8 ms per check
        -- roughly a whole decode step spent asking how big the cache is. The loops here
        and in `materialized_bytes` are over layers only, so the cost stays O(layers) and
        constant in context length.
        """
        total = 0
        for i in range(len(self._kb)):
            for buf in (self._kr[i], self._vr[i]):
                if buf is not None:
                    total += buf.numel() * buf.element_size()
        return total

    def materialized_bytes(self) -> int:
        """Dequantized copies retained BETWEEN forward passes. Zero for `paged` storage.

        Non-zero only under `shadow=True` (quality runs) and the `contiguous` layout,
        both of which buy speed by not rebuilding the FP16 view each pass. Reported
        separately so that trade appears in the results as a number rather than as an
        assumption -- any layout or shadow comparison must quote it alongside tok/s.
        """
        total = 0
        for i in range(len(self._kb)):
            for buf in (self._ks[i], self._vs[i], self._kc[i], self._vc[i]):
                if buf is not None:
                    total += buf.numel() * buf.element_size()
        return total

    def quantized_bytes(self) -> int:
        """The compressed footprint alone -- what the precision ladder actually shrinks."""
        return self._committed_bytes

    def _recount_committed(self) -> int:
        """Brute-force recount. Only used after a switch, and by the self-test to prove
        the incremental counter has not drifted."""
        return sum(b.nbytes() for i in range(len(self._kb))
                   for blocks in (self._kb[i], self._vb[i]) for b in blocks)

    def bytes_per_token(self) -> float:
        """Measured, not derived -- the controller divides free memory by this."""
        n = self.get_seq_length()
        return self.storage_bytes() / n if n else 0.0

    def projected_bytes_per_token(self, nbits: int) -> float:
        """What a token WOULD cost at `nbits`, from the measured cost at the current one.

        The policy needs this to size a rescue to the actual shortfall instead of always
        taking exactly one rung down the ladder. It is the MEASURED figure scaled by the
        analytic ratio, not a fresh derivation, so it keeps everything the measurement
        already knows about this particular cache -- residual tail, layout, materialized
        views, real scale overhead -- and changes only what the precision change would
        change. The layer count cancels in the ratio, so only per-block geometry is
        needed, and that is read off a real block rather than assumed.
        """
        current = self.bytes_per_token()
        if current <= 0 or nbits == self.nbits:
            return current
        probe = next((b for i in range(len(self._kb)) for b in self._kb[i]), None)
        if probe is None:                  # nothing committed yet: no geometry to read
            return current
        args = (int(probe.shape[1]), int(probe.shape[-1]), self.block_size,
                self.k_axis, self.v_axis)
        now = kv_bytes_per_token(self.nbits, 1, *args)
        target = kv_bytes_per_token(nbits, 1, *args)
        return current * target / now if now > 0 else current

    def max_block_bytes(self) -> int:
        """Largest single block, dequantized -- the bound on a switch's extra memory."""
        biggest = 0
        for i in range(len(self._kb)):
            for blocks in (self._kb[i], self._vb[i]):
                for b in blocks:
                    n = 1
                    for d in b.shape:
                        n *= d
                    biggest = max(biggest, n * 2)     # fp16 working copy
        return biggest

    def can_switch(self, safety: float = 1.5) -> tuple[bool, int, int]:
        """Is a switch feasible at all? Returns (ok, needed, free).

        The question is deliberately about ONE block, not about the batch. `plan_group`
        already shrinks the batch to fit whatever budget is available, all the way down to
        a single block -- so the rescue is possible whenever one block can be re-encoded,
        and only the speed varies.

        Sizing this off the requested group instead was wrong and too conservative: it
        asked for 50 MB against a 50 MB cache and would have refused a rescue that was
        comfortably affordable.
        """
        needed = int(self.max_block_bytes() * REQUANT_OVERHEAD * safety) or (4 << 20)
        free = free_bytes()
        return (free > needed), needed, free

    # ------------------------------------------------------------------ the Switcher

    @staticmethod
    def _requantize_group(blocks: list, start: int, count: int, new_nbits: int,
                          axis: str) -> None:
        """Re-encode `count` consecutive blocks as one batched operation, in place.

        Blocks in a group all have identical shape, so they can be stacked along a new
        leading dim, dequantized and requantized with ONE set of CUDA launches instead of
        one set per block. Quantization semantics are unchanged: `quantize` reduces over
        the head dim (TOKEN) or the sequence dim (CHANNEL), and stacking adds a dim in
        front of both, so each block still gets exactly its own scale and zero-point.

        This is what fixes the measured 1.4-3.2 s switch. Re-encoding was never bandwidth
        bound -- a Qwen block is only 64 KB -- it was launch bound: ~8 kernel launches per
        block times ~34,000 blocks is ~270,000 launches at a few microseconds each.
        """
        chunk = blocks[start:start + count]
        if not chunk:
            return
        shapes = [b.shape for b in chunk]
        dtype = chunk[0].dtype

        stacked = QTensor(
            data=torch.stack([b.data for b in chunk]),
            scale=torch.stack([b.scale for b in chunk]),
            zero=torch.stack([b.zero for b in chunk]),
            nbits=chunk[0].nbits, axis=axis,
            shape=torch.Size((len(chunk), *shapes[0])), dtype=dtype)

        requantized = quantize(dequantize(stacked), new_nbits, axis)
        for j in range(len(chunk)):
            blocks[start + j] = QTensor(
                data=requantized.data[j], scale=requantized.scale[j],
                zero=requantized.zero[j], nbits=new_nbits, axis=axis,
                shape=shapes[j], dtype=dtype)

    def plan_group(self, group: int = 32, budget_bytes: int | None = None) -> int:
        """How many blocks may be re-encoded at once without breaking the memory budget.

        `group` alone is NOT a safe bound. A fixed count means peak transient memory
        scales with the block size and the model, so the same setting that is harmless on
        one cache can consume most of another. That is a real failure this caught: with
        group=32 on a 25 MB cache, the rescue peaked at 22 MB -- 88% of the thing it was
        re-encoding.

        The bound that actually holds is a BUDGET. By default the rescue will not use more
        than half the memory that is currently free, so a switch fired under pressure
        automatically falls back to smaller groups -- slower, but it completes. Speed is
        negotiable; running out of memory during the rescue is not.
        """
        blk = self.max_block_bytes()
        if blk <= 0:
            return max(1, group)
        if budget_bytes is None:
            budget_bytes = int(free_bytes() * 0.5)
        affordable = int(budget_bytes / (blk * REQUANT_OVERHEAD))
        # Never batch more blocks than any single layer actually holds -- a larger group
        # buys nothing and only inflates the memory estimate.
        held = max((len(bl) for i in range(len(self._kb))
                    for bl in (self._kb[i], self._vb[i])), default=1)
        return max(1, min(group, affordable, max(held, 1)))

    @torch.no_grad()
    def switch_to(self, new_nbits: int, trigger: str = "manual", group: int = 32,
                  budget_bytes: int | None = None) -> SwitchStats:
        """Re-encode the live cache in place, a bounded group of blocks at a time.

        Peak extra memory is bounded by `budget_bytes` (default: half of what is currently
        free), so this can run when the card is nearly full -- exactly when a
        memory-triggered controller needs it. `peak_extra_bytes` in the returned stats
        reports what it actually cost, so the bound is verified rather than assumed.

        `group` is the UPPER limit on batch size, not the batch size itself:
        `plan_group` lowers it whenever the budget requires. group=1 is the strictest and
        slowest; larger groups amortize kernel-launch overhead. The trade-off between
        switch latency and peak memory is itself a reportable result.
        """
        if new_nbits not in (16, 8, 4):
            raise ValueError(f"nbits must be 16, 8 or 4; got {new_nbits}")
        if group < 1:
            raise ValueError(f"group must be >= 1; got {group}")
        group = self.plan_group(group, budget_bytes)
        before_bits = self.nbits
        before_bytes = self.storage_bytes()
        seq = self.get_seq_length()
        free_before = free_bytes()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            reset_peak()
        baseline, _ = used_bytes()
        t0 = time.perf_counter()

        for i in range(len(self._kb)):
            for blocks, axis in ((self._kb[i], self.k_axis), (self._vb[i], self.v_axis)):
                for start in range(0, len(blocks), group):
                    # Each group is replaced before the next is touched, which is what
                    # keeps peak extra memory at O(group x block) rather than O(cache).
                    self._requantize_group(blocks, start, group, new_nbits, axis)
            self._rebuild_views(i)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1e3
        _, peak = used_bytes()

        self.nbits = new_nbits
        self._committed_bytes = self._recount_committed()
        st = SwitchStats(before_bits, new_nbits, seq, wall_ms, before_bytes,
                         self.storage_bytes(), max(0, peak - baseline),
                         free_before, free_bytes(), trigger)
        self.switch_log.append(st)
        return st

    def __repr__(self) -> str:
        nm = "FP16" if self.nbits == 16 else f"INT{self.nbits}"
        return (f"SwitchableKVCache({nm}/{self.layout}, layers={len(self._kb)}, "
                f"seq={self.get_seq_length():,}, {self.storage_bytes()/1e9:.3f} GB)")
