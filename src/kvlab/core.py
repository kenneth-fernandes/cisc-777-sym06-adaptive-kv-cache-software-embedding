"""Memory sensing and quantization primitives.

The memory sensor is not a utility here -- it is what the whole system runs on. The
controller is memory-triggered, so `free_bytes()` is what wakes it up and
`headroom_tokens()` is what tells it how long it has before the card fills.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass

import torch

TOKEN, CHANNEL = "token", "channel"

GPU_SPECS = {
    "T4":   dict(bw_gbs=320.0,  int4_tc=False, arch="Turing SM75"),
    "A100": dict(bw_gbs=1555.0, int4_tc=True,  arch="Ampere SM80"),
    "L4":   dict(bw_gbs=300.0,  int4_tc=True,  arch="Ada SM89"),
    "V100": dict(bw_gbs=900.0,  int4_tc=False, arch="Volta SM70"),
    "P100": dict(bw_gbs=732.0,  int4_tc=False, arch="Pascal SM60"),
}

USABLE_FRACTION = 0.92   # the rest absorbs the CUDA context and allocator fragmentation


# --------------------------------------------------------------------- environment

@dataclass
class Env:
    gpu_name: str = "cpu"
    gpu_total_gb: float = 0.0
    gpu_usable_gb: float = 0.0
    sm_count: int = 0
    arch: str = "unknown"
    bw_peak_gbs: float = 0.0
    has_int4_tensorcores: bool = False
    sys_ram_gb: float = 0.0
    torch_version: str = ""
    transformers_version: str = ""
    driver_version: str = ""
    seed: int = 0                 # provenance: the Experimental Setup section reports it

    def summary(self) -> str:
        return (f"GPU {self.gpu_name} ({self.arch}) · {self.gpu_total_gb:.1f} GB "
                f"({self.gpu_usable_gb:.1f} usable) · {self.sm_count} SMs · "
                f"INT4 tensor cores: {self.has_int4_tensorcores}")


def detect(seed: int = 0) -> Env:
    random.seed(seed)
    torch.manual_seed(seed)
    e = Env(torch_version=torch.__version__, seed=seed)
    try:
        import subprocess
        e.driver_version = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version",
             "--format=csv,noheader,nounits"], stderr=subprocess.DEVNULL,
            timeout=10).decode().strip().splitlines()[0].strip()
    except Exception:
        e.driver_version = "unknown"
    try:
        import transformers
        e.transformers_version = transformers.__version__
    except Exception:
        e.transformers_version = "absent"
    try:
        import psutil
        e.sys_ram_gb = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    if not torch.cuda.is_available():
        return e
    torch.cuda.manual_seed_all(seed)
    p = torch.cuda.get_device_properties(0)
    e.gpu_name = torch.cuda.get_device_name(0)
    e.gpu_total_gb = round(p.total_memory / 1e9, 2)
    e.gpu_usable_gb = round(e.gpu_total_gb * USABLE_FRACTION, 2)
    e.sm_count = p.multi_processor_count
    e.arch = f"SM{p.major}{p.minor}"
    for key, spec in GPU_SPECS.items():
        if key.lower() in e.gpu_name.lower():
            e.bw_peak_gbs = spec["bw_gbs"]
            e.has_int4_tensorcores = spec["int4_tc"]
            e.arch = spec["arch"]
            break
    else:
        e.has_int4_tensorcores = p.major >= 8
    return e


def configure_allocator() -> None:
    """Run before the first CUDA allocation. Matters more than usual here because the
    system deliberately operates close to the memory ceiling."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# ------------------------------------------------------------------ the memory sensor

def free_bytes() -> int:
    """Bytes still available for the cache to grow into.

    Uses the driver's free/total rather than PyTorch's allocator view, because the
    allocator cannot see the CUDA context or another process -- and being right about
    this number is the entire job of a memory-triggered controller.

    Without CUDA it falls back to available system RAM. Returning 0 there would be worse
    than wrong: every rescue would be silently refused while the system still looked
    healthy.
    """
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        return int(free)
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    # psutil absent, and no CUDA. Returning 0 straight away is the failure the paragraph
    # above warns about, and it is not hypothetical: `can_switch()` compares free memory
    # against what a re-encode needs, so 0 refuses EVERY rescue while `report()` still
    # reads healthy. It made `test_adaptive_cache` fail on a CPU-only machine.
    #
    # This branch exists only so the library stays testable without a GPU -- every real
    # experiment has CUDA, and the notebook pins psutil. SC_AVPHYS_PAGES is the accurate
    # answer but is Linux-only (macOS does not define it), so fall back to a deliberately
    # conservative half of physical RAM rather than claim the whole machine is free.
    for name, fraction in (("SC_AVPHYS_PAGES", 1.0), ("SC_PHYS_PAGES", 0.5)):
        try:
            return int(os.sysconf(name) * os.sysconf("SC_PAGE_SIZE") * fraction)
        except (ValueError, AttributeError, OSError):
            continue
    return 0


def allocatable_bytes() -> int:
    """Bytes a NEW tensor could actually occupy -- larger than `free_bytes()`.

    WHY THE TWO DIFFER, AND WHY IT BROKE THE CAPACITY PREDICTIONS
    -------------------------------------------------------------
    `torch.cuda.mem_get_info()` reports memory free at the DRIVER level. PyTorch's caching
    allocator holds blocks it has reserved from the driver but not yet handed out; the
    driver counts those as used, while a new tensor can be placed in them immediately.

    Capacity predictions fed on `free_bytes()` were therefore starting from an
    under-reported budget, and every one of the nine measured errors pointed the same way
    (+34% to +172%) rather than scattering. Backing the assumed budget out of the formula
    showed the FP16 cache alone exceeding it -- impossible unless the input was wrong.

    `free_bytes()` is deliberately left conservative and is what MemoryPolicy still reads:
    for a safety decision, under-estimating free memory fires the rescue early, which is
    the harmless direction. For PREDICTION the accurate figure is the right one.
    """
    import torch
    if not torch.cuda.is_available():
        return free_bytes()
    driver_free, _ = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    allocated = torch.cuda.memory_allocated()
    return int(driver_free) + max(0, int(reserved) - int(allocated))


def used_bytes() -> tuple[int, int]:
    if not torch.cuda.is_available():
        return 0, 0
    return torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()


def reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def free_gpu() -> None:
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------- quantization

@dataclass
class QTensor:
    """A quantized block plus everything needed to invert it."""
    data: torch.Tensor        # uint8; INT4 packed two-per-byte along the last dim
    scale: torch.Tensor       # fp32
    zero: torch.Tensor        # fp32
    nbits: int
    axis: str
    shape: torch.Size
    dtype: torch.dtype

    def nbytes(self) -> int:
        return (self.data.numel() * self.data.element_size()
                + self.scale.numel() * self.scale.element_size()
                + self.zero.numel() * self.zero.element_size())


def _dims(axis: str):
    if axis == TOKEN:
        return (-1,)
    if axis == CHANNEL:
        return (-2,)
    raise ValueError(f"axis must be {TOKEN!r} or {CHANNEL!r}, got {axis!r}")


def quantize(x: torch.Tensor, nbits: int, axis: str = TOKEN) -> QTensor:
    """Asymmetric min/max quantization of a [B, H, S, D] activation tensor.

    Asymmetric because KV activations are not zero-centred, so a symmetric scale wastes
    about half the codebook. Scales are fp32: an fp16 scale with a `clamp(min=1e-8)`
    guard silently underflows to zero (fp16's smallest normal is ~6e-5), so a degenerate
    block divides by zero and yields NaN -- which never fires on Gaussian test data but
    is live on real activations.

    nbits=16 is a passthrough sharing the same interface, so full precision travels the
    identical code path and cannot accidentally get different treatment.
    """
    if nbits == 16:
        return QTensor(x, torch.ones(1, device=x.device), torch.zeros(1, device=x.device),
                       16, axis, x.shape, x.dtype)
    if nbits not in (4, 8):
        raise ValueError(f"nbits must be 16, 8 or 4; got {nbits}")

    # Every step below is deliberately in-place. The obvious expression
    #     q = ((x.float() - lo) / scale).round_().clamp_(0, levels).to(torch.uint8)
    # allocates a fresh fp32 tensor for `.float()`, another for the subtraction and
    # another for the division -- about 17 transient bytes per element against 2 bytes
    # stored. That is invisible on one small block, but the rescue re-encodes a GROUP of
    # blocks at once, and it broke the memory bound the whole design rests on: a 25 MB
    # cache peaked at 22 MB of transient allocation. Chaining in-place keeps one fp32
    # working buffer instead of three.
    #
    # `.to(torch.float32, copy=True)` rather than `.float()`: the latter returns `x`
    # itself when x is already fp32, and the in-place ops below would then corrupt the
    # caller's tensor.
    xf = x.to(torch.float32, copy=True)
    dims = _dims(axis)
    lo = xf.amin(dim=dims, keepdim=True)
    hi = xf.amax(dim=dims, keepdim=True)
    levels = (1 << nbits) - 1
    scale = ((hi - lo) / levels).clamp(min=1e-12)
    scale = torch.where(hi > lo, scale, torch.ones_like(scale))
    del hi

    xf.sub_(lo).div_(scale).round_().clamp_(0, levels)
    q = xf.to(torch.uint8)
    del xf
    if nbits == 4:
        q = pack_int4(q)
    return QTensor(q, scale, lo, nbits, axis, x.shape, x.dtype)


def dequantize(qt: QTensor) -> torch.Tensor:
    """Invert `quantize`. In-place after the initial upcast, for the same reason."""
    if qt.nbits == 16:
        return qt.data
    q = unpack_int4(qt.data, qt.shape[-1]) if qt.nbits == 4 else qt.data
    out = q.to(torch.float32)
    out.mul_(qt.scale).add_(qt.zero)
    return out.to(qt.dtype)


# Transient bytes per stored byte while re-encoding a group of blocks: the stacked copy,
# the dequantized fp16 view, the fp32 working buffer and the packed result. Measured, and
# used to size the switch group so the rescue's memory use stays inside its budget.
REQUANT_OVERHEAD = 6.0


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """[..., D] -> [..., D/2]. Even index low nibble, odd index high nibble."""
    if q.shape[-1] % 2:
        raise ValueError(f"head dim must be even to pack INT4, got {q.shape[-1]}")
    return (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous()


def unpack_int4(packed: torch.Tensor, d: int) -> torch.Tensor:
    out = torch.empty(*packed.shape[:-1], d, dtype=torch.uint8, device=packed.device)
    out[..., 0::2] = packed & 0x0F
    out[..., 1::2] = (packed >> 4) & 0x0F
    return out


def kv_bytes_per_token(nbits: int, n_layers: int, n_kv_heads: int, head_dim: int,
                       block: int = 128, k_axis: str = CHANNEL,
                       v_axis: str = TOKEN) -> float:
    """KV storage per token across the whole model, scale overhead included.

    The overhead must be here. The controller divides free memory by this number to know
    how many tokens remain, so omitting the ~6% scale cost would overestimate headroom
    and make every rescue fire late. It is also why INT8 gives 1.88x, not a clean 2.0x.

    THE SCALE COUNT DEPENDS ON THE AXIS, AND THAT IS EASY TO GET WRONG
    ------------------------------------------------------------------
    Keys and values are not quantized on the same axis, so they do not carry the same
    number of scales. Per layer, for one block of `block` tokens:

        CHANNEL axis (keys)    scale is [B, H, 1, D]  ->  n_kv*head_dim/block per token
        TOKEN   axis (values)  scale is [B, H, S, 1]  ->  n_kv               per token

    The earlier form counted BOTH as per-channel,

        groups = 2 * n_layers * n_kv_heads * head_dim / block

    which is right only when head_dim == block. Both GQA models here have head_dim 128
    and block 128, so it was correct for them and the error stayed invisible. Phi-3.5-mini
    has head_dim 96, and there it under-counted:

        INT8   formula 204 KB/token   measured 206 KB
        INT4   formula 108 KB/token   measured 110 KB

    confirmed against the run's own progress lines (Phi INT8 at 17,408 tokens held
    3.67 GB = 210,823 B/token; INT4 at 34,816 tokens held 3.92 GB = 112,592 B/token).

    The error was in the direction that OVERSTATES headroom, which is the direction that
    makes a memory-triggered rescue fire late -- the one outcome the policy exists to
    avoid. It also feeds every capacity prediction, so it propagates into the H4 result.
    """
    elems = 2 * n_layers * n_kv_heads * head_dim        # 2 = key and value
    payload = elems * (nbits / 8)
    if nbits == 16:
        return payload                                  # passthrough: no scales at all

    def groups_per_token(axis: str) -> float:
        if axis == CHANNEL:
            return n_kv_heads * head_dim / block
        if axis == TOKEN:
            return float(n_kv_heads)
        raise ValueError(f"axis must be {TOKEN!r} or {CHANNEL!r}, got {axis!r}")

    groups = n_layers * (groups_per_token(k_axis) + groups_per_token(v_axis))
    return payload + groups * 8                          # fp32 scale + fp32 zero


def quant_error(x: torch.Tensor, nbits: int, axis: str = TOKEN) -> dict:
    if nbits == 16:
        return dict(rel_l2=0.0, max_abs=0.0, cosine=1.0)
    xd = dequantize(quantize(x, nbits, axis))
    diff = xd.float() - x.float()
    return dict(rel_l2=(diff.norm() / x.float().norm().clamp(min=1e-12)).item(),
                max_abs=diff.abs().max().item(),
                cosine=torch.nn.functional.cosine_similarity(
                    xd.float().flatten(), x.float().flatten(), dim=0).item())
