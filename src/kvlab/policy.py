"""MemoryPolicy -- the Decider. Watches free memory and calls the rescue.

REACTING IS ALWAYS TOO LATE
----------------------------
A policy that waits for an out-of-memory error has already lost: the allocation that
fails is the one that would have crashed. So the policy is PREDICTIVE. Each check it
computes how many more tokens fit at the current precision --

    headroom = (free_bytes - reserve) / bytes_per_token

-- and shrinks the cache once that falls below `trigger_tokens`. The reserve exists
because the KV cache is not the only thing still growing: activations, the attention
workspace and allocator fragmentation all need room and none appear in `storage_bytes()`.

THE THRESHOLD IS A TOKEN COUNT, NOT A BYTE COUNT
--------------------------------------------------
"Switch under 1 GB free" is wrong, because 1 GB is 9,000 tokens of warning on
Llama-3.2-3B but 28,000 on Qwen2.5-3B. Expressing it in tokens makes one policy behave
identically across models and GPUs.

THE LADDER IS ONE-WAY
----------------------
FP16 -> INT8 discards detail permanently. Switching back up restores the format but not
the precision, and re-encoding twice compounds rounding error. So the policy steps DOWN
only, and `quality_floor` sets how far down it may go.

(An `allow_upgrade` field used to be declared here and documented as making that
configurable. `decide()` never read it. A documented option that does nothing is worse
than no option at all, so it is gone: the one-way property is now a fact about the code
rather than a default a reader might think they can flip.)

TWO DEFECTS THIS FILE USED TO HAVE, BOTH VISIBLE IN THE EXECUTED RUN
---------------------------------------------------------------------
1. COOLDOWN OUTRANKED AN EMERGENCY. The cooldown exists to stop the ladder thrashing,
   but it was checked first and unconditionally, so a cache at ZERO headroom sat there
   until it expired. That is exactly what the run shows: every second rescue fired
   precisely `cooldown_tokens` after the first, on all three models, having spent 2,048
   tokens with no room left. `decide()` now overrides the cooldown once headroom hits
   zero -- at that point there is nothing left to protect by waiting.

2. THE STEP WAS ALWAYS ONE RUNG. If one rung was not enough, the controller shrank,
   found headroom still at zero, and had to wait out the cooldown again. `decide()` now
   picks the LEAST aggressive rung that actually restores the trigger, when the caller
   supplies `bytes_per_token_at`.

TARGET AWARENESS
-----------------
`trigger_tokens` alone is target-BLIND: it asks "would another T tokens fit?" without
reference to how many tokens the workload still needs, so it drives to the quality floor
whatever the demand. Set `target_tokens` and the policy instead asks whether the
REMAINING context fits, which lets it stop shrinking as soon as the workload is
satisfiable. That is the difference between "reaches INT4 every time" and "settles at
the highest precision that delivers the job".
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields

LADDER = (16, 8, 4)      # most precise -> least


@dataclass
class MemoryPolicy:
    """Decides when to shrink the cache, and by how much.

    trigger_tokens  : shrink once fewer than this many tokens still fit.
    reserve_bytes   : memory held back for activations and fragmentation.
    quality_floor   : least precise format the Quality Guard permits.
    cooldown_tokens : minimum tokens between switches, preventing thrash.
    target_tokens   : total context the workload actually needs, if known. When set, the
                      policy demands headroom for the REMAINDER rather than a fixed
                      constant, so it stops shrinking once the job is satisfiable.
                      None restores the target-blind behaviour.
    """
    trigger_tokens: int = 4096
    reserve_bytes: int = 1_000_000_000
    quality_floor: int = 4
    cooldown_tokens: int = 2048
    target_tokens: int | None = None
    ladder: tuple = LADDER
    _last_switch_at: int = field(default=-10 ** 9, repr=False)

    def next_rung(self, current: int):
        """The next less-precise format the Quality Guard still allows."""
        order = [b for b in self.ladder if b >= self.quality_floor]
        if current not in order:
            return None
        i = order.index(current)
        return order[i + 1] if i + 1 < len(order) else None

    def required_headroom(self, seq_len: int) -> float:
        """Tokens of headroom the policy insists on at `seq_len`.

        Without a target this is the constant `trigger_tokens` -- ask for T tokens of
        warning and shrink when you no longer have it. With one it is however many
        tokens are actually left to produce, capped at `trigger_tokens` so a run that is
        nearly finished still keeps a safety margin rather than coasting to zero.

        The capped form is what stops the controller descending to the quality floor by
        reflex. In the fixed-target run the demand after the first rescue was far below
        4,096 tokens, yet the constant kept reporting a shortfall, so a second rescue
        fired the moment the cooldown expired and every model ended at INT4.
        """
        if self.target_tokens is None:
            return float(self.trigger_tokens)
        return float(min(self.trigger_tokens, max(0, self.target_tokens - seq_len)))

    def sufficient_rung(self, current: int, free: int, bytes_per_token_at, need: float):
        """The LEAST aggressive rung that restores `need` tokens of headroom.

        Stepping one rung per check is the wrong granularity when one rung is not enough:
        the controller shrinks, finds headroom still at zero, then has to wait out the
        cooldown before it may move again. Choosing the rung that solves the problem
        removes that window; choosing the least aggressive one that does keeps as much
        precision as the situation allows, instead of diving to the floor because the
        floor is certainly far enough.

        `bytes_per_token_at(nbits)` gives the per-token cost at a candidate width.
        Returns None when nothing on the ladder suffices, in which case the caller falls
        back to `next_rung` -- going as far down as the floor permits still buys time.
        """
        for rung in [b for b in self.ladder if self.quality_floor <= b < current]:
            if self.headroom_tokens(free, bytes_per_token_at(rung)) >= need:
                return rung
        return None

    def headroom_tokens(self, free: int, bytes_per_token: float) -> float:
        if bytes_per_token <= 0:
            return float("inf")
        return max(0.0, (free - self.reserve_bytes) / bytes_per_token)

    def decide(self, *, current_nbits: int, seq_len: int, free_bytes: int,
               bytes_per_token: float, bytes_per_token_at=None):
        """Return (target_nbits or None, human-readable reason).

        Pure and side-effect free, so it can be unit-tested against synthetic memory
        traces with no GPU -- which is how the policy is validated before it ever runs
        against a real model.

        `bytes_per_token_at(nbits)` is optional. Supplied, it lets the policy size the
        step to the shortfall instead of always taking one rung; omitted, the behaviour
        is the single-step ladder, so existing callers keep working unchanged.
        """
        head = self.headroom_tokens(free_bytes, bytes_per_token)
        need = self.required_headroom(seq_len)
        since = seq_len - self._last_switch_at

        # The cooldown is anti-thrash, not a safety interlock. At zero headroom the next
        # allocation is the one that fails and there is nothing left to protect by
        # waiting, so an emergency outranks it. Above zero the cooldown still holds.
        if since < self.cooldown_tokens and head > 0:
            return None, (f"cooldown ({since} of {self.cooldown_tokens} tokens since "
                          f"last switch, {head:,.0f} tokens of headroom left)")
        if head >= need:
            demand = ("" if self.target_tokens is None else
                      f", {max(0, self.target_tokens - seq_len):,} still needed")
            return None, f"ok ({head:,.0f} tokens of headroom{demand})"

        target = None
        if bytes_per_token_at is not None:
            target = self.sufficient_rung(current_nbits, free_bytes,
                                          bytes_per_token_at, need)
        sized = target is not None
        if target is None:
            target = self.next_rung(current_nbits)
        if target is None:
            return None, (f"headroom {head:,.0f} but already at the quality floor "
                          f"(INT{self.quality_floor}) -- cannot shrink further")

        urgency = "headroom EXHAUSTED" if head <= 0 else f"headroom {head:,.0f}"
        override = (" (overriding cooldown -- no room left)"
                    if since < self.cooldown_tokens else "")
        how = ("restores the requirement in one step" if sized
               else "one rung; may not be enough on its own")
        return target, (f"{urgency} < {need:,.0f} needed -- shrinking to "
                        f"INT{target}{override}, {how}")

    def note_switch(self, seq_len: int) -> None:
        self._last_switch_at = seq_len

    def reset(self) -> None:
        self._last_switch_at = -10 ** 9

    # ------------------------------------------------------------------ persistence

    def to_json(self) -> str:
        d = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        d["ladder"] = list(self.ladder)
        return json.dumps(d, indent=2)

    def save(self, path: str) -> str:
        with open(path, "w") as fh:
            fh.write(self.to_json())
        return path

    @classmethod
    def load(cls, path: str) -> "MemoryPolicy":
        with open(path) as fh:
            d = json.load(fh)
        d["ladder"] = tuple(d.get("ladder", LADDER))
        # Ignore fields this version no longer has (`allow_upgrade` was removed) rather
        # than raising TypeError on a policy file an earlier run wrote. A saved policy is
        # provenance; refusing to read one would cost more than skipping a dead key.
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_measurements(cls, *, switch_ms: float, tok_per_s: float,
                          quality_floor: int = 4, safety: float = 3.0, **kw):
        """Derive `trigger_tokens` from the measured switch cost instead of guessing.

        The rescue must finish before the cache grows into the wall. A switch taking
        `switch_ms` while the model emits `tok_per_s` consumes about
        `switch_ms/1000 * tok_per_s` tokens of runway; `safety` multiplies that, with a
        4096 floor so a slow step can never overrun the trigger.
        """
        during = switch_ms / 1000.0 * max(tok_per_s, 1e-6)
        return cls(trigger_tokens=max(4096, int(during * safety)),
                   quality_floor=quality_floor, **kw)


def simulate(policy: MemoryPolicy, *, total_bytes: int, bytes_per_token: dict,
             start_nbits: int = 16, max_tokens: int = 400_000,
             other_bytes: int = 0) -> dict:
    """Run the policy against a synthetic memory trace -- no GPU required.

    Validates the policy's logic and predicts how far a card will get before any hardware
    is involved. `bytes_per_token` maps nbits -> bytes, so it works for any model once
    its config is known.
    """
    p = MemoryPolicy(**{k: v for k, v in asdict(policy).items() if not k.startswith("_")})
    nbits, used, seq = start_nbits, other_bytes, 0
    switches = []
    while seq < max_tokens:
        free = total_bytes - used
        target, reason = p.decide(current_nbits=nbits, seq_len=seq, free_bytes=free,
                                  bytes_per_token=bytes_per_token[nbits],
                                  bytes_per_token_at=bytes_per_token.get)
        if target is not None:
            used += seq * (bytes_per_token[target] - bytes_per_token[nbits])
            switches.append(dict(seq_len=seq, frm=nbits, to=target, reason=reason))
            nbits = target
            p.note_switch(seq)
            continue
        if free - p.reserve_bytes < bytes_per_token[nbits]:
            break                                    # genuinely out of room
        used += bytes_per_token[nbits]
        seq += 1
    return dict(reached_tokens=seq, final_nbits=nbits, switches=switches,
                n_switches=len(switches))
