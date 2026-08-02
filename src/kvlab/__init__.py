"""kvlab -- Adaptive KV-Cache: memory-triggered precision selection.

    from kvlab import AdaptiveKVCache, MemoryPolicy

    cache = AdaptiveKVCache(policy=MemoryPolicy(trigger_tokens=4096))
    out = model.generate(input_ids, past_key_values=cache, max_new_tokens=4000)
    print(cache.report())

A generation that would run out of memory instead shrinks its own cache and keeps going,
retaining every token rather than truncating or evicting.

    Storage        cache.SwitchableKVCache      how the notes are stored
    Monitor        adaptive.AdaptiveKVCache     watches free memory
    Decider        policy.MemoryPolicy          predicts when the card fills
    Switcher       cache.switch_to              in-place, block-by-block rescue
    Quality Guard  policy.quality_floor         how far down it may go
"""

# NOTE: deliberately no `from . import adaptive, cache, ...` here.
# If one submodule file is missing, that form makes Python report
#   "cannot import name 'adaptive' from partially initialized module 'kvlab'
#    (most likely due to a circular import)"
# which is actively misleading -- there is no circular import, the file simply is not
# there. The explicit `from .x import Y` lines below raise a plain
# `ModuleNotFoundError: No module named 'kvlab.adaptive'` instead, which says what is
# actually wrong. Submodules still become attributes (`kvlab.core` etc.) as a side
# effect of these imports, so `from kvlab import core` keeps working.
from .adaptive import AdaptiveKVCache, fixed_cache
from .cache import SwitchableKVCache, SwitchStats
from .core import Env, detect, free_bytes, quantize, dequantize, kv_bytes_per_token
from .policy import MemoryPolicy, simulate
from .runtime import (LLAMA_3_2_3B, QWEN_2_5_3B, ModelSpec, capacity_table,
                      chunked_prefill, grow_until_full, load_model, max_context_for)

__version__ = "1.0.1"
__all__ = ["AdaptiveKVCache", "SwitchableKVCache", "SwitchStats", "MemoryPolicy",
           "ModelSpec", "Env", "capacity_table", "chunked_prefill", "detect",
           "dequantize", "fixed_cache", "free_bytes", "grow_until_full",
           "kv_bytes_per_token", "load_model", "max_context_for", "quantize",
           "simulate", "LLAMA_3_2_3B", "QWEN_2_5_3B",
           "adaptive", "cache", "core", "corpus", "evaluation", "policy", "quality",
           "reader", "report", "runtime"]

MODULE_FILES = ("core.py", "cache.py", "policy.py", "adaptive.py", "report.py",
                "corpus.py", "quality.py", "reader.py", "evaluation.py",
                "runtime.py", "__init__.py")

