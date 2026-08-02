# Design and Evaluation

Bounded In-Place Precision Adaptation of a Live Key/Value Cache Under Memory Pressure

Kenneth Peter Fernandes  
Harrisburg University of Science and Technology  
CISC 777 - Research Symposium Paper  
SYM06 Software Embedding  

This is the full explanation behind the code in this repository. The
[README](../README.md) carries the summary and the quick start; everything below is the
design, the setup, the measurements, and the scope. Every number here is read from a CSV
artifact under `results/`, written by the run that produced it.

## Contents

- [System design](#system-design)
- [Experimental setup](#experimental-setup)
- [Results](#results)
- [Why the policy does not yet earn its place](#why-the-policy-does-not-yet-earn-its-place)
- [Limitations](#limitations)
- [Verification](#verification)
- [Scope against the SYM06 objectives](#scope-against-the-sym06-objectives)

## System design

The model is fixed, already trained, and served with standard autoregressive decoding on a
single GPU. Nothing in this repository trains anything. The task is stated as a constrained
capacity problem:

- **Inputs**: a model configuration (n_layers, n_kv_heads, head_dim), a device with a fixed
  memory budget, and a context that grows to a length not known in advance.
- **Decision variable**: the storage precision p in {FP16, INT8, INT4} of the resident
  cache, revisable at any point during generation.
- **Output**: the largest context the device can hold, together with the precision history
  that produced it.
- **Objective**: maximize deployable context, subject to a measured accuracy floor, and
  subject to the transient memory cost of any precision change staying small enough to be
  paid when memory is already scarce.

### Components

Six components carry the argument, and each is separately testable.

| Component | Where | What it does |
|---|---|---|
| Storage | `cache.SwitchableKVCache` | fixed-size blocks of 128 tokens per layer, each independently quantized, plus a full-precision residual for tokens that do not yet fill a block |
| Re-encoder | `cache.switch_to` | converts a bounded group of blocks in place (Algorithm 1) |
| Policy | `policy.MemoryPolicy` | decides when to act, from free device memory and nothing else (Algorithm 2) |
| Monitor | `adaptive.AdaptiveKVCache` | joins the two to the Transformers cache interface |
| Quality guard | `quality.derive_quality_floor` | measures the accuracy cost of each candidate precision and derives the floor below which the policy may not descend |
| Reader | `reader.fused_attention` | computes attention directly over quantized blocks (Algorithm 3) |

A custom device kernel is deliberately absent. An earlier design specified quantization
aware attention kernels in Triton; that component was not built, and the reader is a
host-level loop over block groups. Every throughput figure here therefore measures the
stock PyTorch attention path, in which quantized blocks are reconstructed to FP16 on each
forward pass.

Only two of the six are on the decode path. The policy and the memory sensor run once per
256 tokens, the re-encoder runs only when the policy fires, and the quality guard runs once
before the sweep. Storage and attention run on every forward pass.

### Data flow

Solid arrows carry tensor data, dashed arrows carry control signals.

```mermaid
flowchart TB
    cfg["model config<br>n_layers, n_kv, d"] --> beta["beta of b, Eq. 1<br>bytes per token"]
    corpus["PG-19 corpus"] --> guard["quality guard<br>perplexity at 16 / 8 / 4"]
    prompt["seed prompt<br>4,096 tokens"] --> prefill
    weights["load model<br>FP16 weights, SDPA"] --> prefill

    subgraph loop["adaptive decode loop"]
        direction TB
        prefill["chunked prefill<br>1,024 tokens per pass"] --> storage["storage<br>FP16 residual to 128-token blocks"]
        storage --> attn["attention<br>FP16 rebuild, or reader Alg 3"]
        attn --> prefill
        reenc["re-encoder<br>bounded group in place, Alg 1"] --> storage
    end

    sensor["memory sensor<br>free / allocatable"] -.->|"F"| policy["policy<br>h = max of 0, F - R, over beta<br>Alg 2"]
    beta -.-> policy
    guard -.->|"floor"| policy
    policy -.->|"target b prime"| reenc

    storage --> metrics["metrics<br>reach, transient, tok/s, perplexity"]
    metrics --> csv["16 CSV artifacts"]
    metrics --> verdicts["verdicts<br>H1 to H4, H0"]
```

The prompt is admitted in 1,024-token chunks so that peak activation memory follows the
chunk size rather than the prompt length. Tokens accumulate in a full-precision residual
and are committed as independently quantized 128-token blocks. Once per 256 tokens the
policy converts the memory sensor's reading into a headroom estimate in tokens, and if
headroom has fallen below the trigger it names a target width bounded below by the quality
guard's floor. The re-encoder then rewrites the block list in place. Attention either
reconstructs the layer in FP16, which is the stock path, or reads block groups directly.
The loop repeats until the device runs out of memory or the target context is delivered, at
which point measured values are written as CSV artifacts and scored against the
pre-registered hypotheses.

### How the modules depend on each other

Edges are real `import` statements inside `src/kvlab`. `core` is the only module every
other one leans on, and `corpus`, `evaluation`, `policy`, and `report` have no
intra-package dependencies at all, which is what lets the policy be simulated and the
report be rendered without a GPU present.

```mermaid
flowchart TD
    runtime["runtime<br>model specs, capacity, prefill"] --> adaptive
    runtime --> core
    runtime --> report["report<br>no deps"]
    quality["quality<br>perplexity, drift, floor"] --> runtime
    quality --> core
    adaptive["adaptive<br>AdaptiveKVCache"] --> cache
    adaptive --> policy["policy<br>no deps"]
    adaptive --> core
    cache["cache<br>SwitchableKVCache"] --> core["core<br>sensor, quantize, pack"]
    reader["reader<br>Alg 3"] --> core
    corpus["corpus<br>no deps"]
    evaluation["evaluation<br>no deps"]
```

### How one layer is stored

A layer is a list of independently quantized blocks plus one full-precision residual. New
tokens land in the residual; once it reaches the block size it is quantized, appended, and
emptied. Because each block carries its own scale and zero point, a block can be rewritten
to a different width without touching any other block, and that is what makes Algorithm 1
possible.

```mermaid
flowchart TB
    new["new tokens<br>from this forward pass"] --> res["residual<br>fewer than 128 tokens<br>FP16, lossless"]
    res -->|"fills to 128: quantize, append, empty"| blocks
    subgraph blocks["committed blocks, layer i"]
        direction LR
        b0["block 0<br>128 tok<br>b bits + scale, zero"]
        b1["block 1<br>128 tok"]
        bdots["..."]
        bn["block n<br>128 tok"]
    end
    blocks --> out["assembled keys and values<br>for the attention step"]
    res --> out
```

The residual is why `test_fp16_exact` can assert bit-exactness and why the most recent
tokens are never quantized while they are still accumulating.

### The derived quantity

Everything downstream depends on one number. For a b-bit format, the storage a single token
consumes across the whole model is

```
beta(b) = 2 * n_layers * n_kv * d * (b/8)  +  8 * n_layers * (n_kv * d / G + n_kv)
```

where the leading factor of two counts keys and values, G is the quantization group size in
tokens, and the constant 8 is the cost in bytes of one 32-bit scale together with one
32-bit zero point. The second term is often omitted and should not be: it is why 8-bit
storage yields a 1.88x reduction rather than a clean 2x.

The two summands inside the parentheses are not interchangeable. Keys are scaled per
channel, values per token. These coincide only when d equals G. Both grouped-query models
tested have d = G = 128, so the error was invisible on them; the multi-head model has
d = 96, where treating value scales as per-channel under-counted storage by 1 to 2%, in the
direction that overstates headroom and therefore delays a rescue.

### The three algorithms

**Algorithm 1, bounded in-place precision change.** The naive procedure allocates the
destination cache, fills it from the source, then frees the source, so at peak occupancy
both exist. Algorithm 1 avoids that peak by never holding more than a bounded group of
blocks in flight.

```mermaid
flowchart TD
    A["switch_to b prime"] --> B["plan_group<br>g = min of g_max, budget over block bytes, blocks held<br>never below 1"]
    B --> C{"blocks left<br>in this layer?"}
    C -->|"no"| G{"more layers?"}
    G -->|"yes"| C
    G -->|"no"| H["record SwitchStats<br>seq, b to b prime, elapsed, peak transient"]
    C -->|"yes"| D["dequantize a slice of g blocks<br>stacked on a new leading axis"]
    D --> E["quantize to b prime<br>in-place 32-bit chain"]
    E --> F["write over the source slice<br>release the g source blocks<br>update the running storage total"]
    F --> C
```

The peak is the difference that matters:

| | Peak extra memory during a rescue |
|---|---|
| naive copy-based | roughly 150% of the cache, both copies live at once |
| Algorithm 1 | one group of blocks in flight, measured at 1.0 to 2.6% of the cache |

Two details decide whether the bound survives contact with reality, and both were found by
measurement rather than inspection. The first is group size: converting one block at a time
is safe but issues on the order of 10^5 small device launches for a multi-gigabyte cache
and spent 1.4 to 3.2 seconds per rescue. Batching fixes the latency and breaks the bound,
so the group is shrunk until the batch fits a budget taken as half of currently free
memory. The second is the quantizer itself: written naturally it allocates three transient
tensors per element, roughly 17 bytes against 2 bytes stored, so the arithmetic is chained
in place.

**Algorithm 2, the decision at one check.** The rule is predictive rather than reactive,
because a policy that waits for an allocation failure has already lost. It converts free
memory into a headroom estimate in tokens, `h = max(0, F - R) / beta(b_cur)`, where R is a
reserve held back for activations, the attention workspace, and fragmentation.

```mermaid
flowchart TD
    A["check fires<br>every 256 tokens"] --> B["h = max of 0, F - R<br>divided by beta of b_cur"]
    B --> C{"delivery target set?"}
    C -->|"no"| D["requirement = trigger T"]
    C -->|"yes"| E["requirement = min of T,<br>tokens still owed"]
    D --> F
    E --> F{"inside cooldown<br>AND h greater than 0?"}
    F -->|"yes"| N["no action<br>anti-thrash, not a safety interlock"]
    F -->|"no"| G{"h at least<br>the requirement?"}
    G -->|"yes"| N
    G -->|"no"| H["pick the least aggressive rung<br>at or above the quality floor whose<br>projected headroom meets the requirement"]
    H --> I{"such a rung<br>exists?"}
    I -->|"yes"| K["switch, record S_last"]
    I -->|"no"| J{"next rung below b_cur<br>still at or above the floor?"}
    J -->|"yes"| K
    J -->|"no"| N
```

Three properties matter for reading the results. It is conservative, since the driver
under-reports free memory. The cooldown is anti-thrash and not a safety interlock, so line
F suspends it once headroom reaches zero. And the step is sized at line H: descending one
rung at a time is the wrong granularity when one rung is insufficient, so the policy picks
the least aggressive rung that restores the requirement.

**Algorithm 3, fused read over quantized blocks.** The online-softmax formulation of
FlashAttention, which lets a softmax be computed in pieces without holding all scores. The
running state is rescaled before each new contribution, which makes the result identical to
a single full-length softmax. That identity is asserted numerically rather than assumed.

### The run as a pipeline

Each notebook is a linear DAG with one hard gate. The verify step exists because a skipped
`%%writefile` cell produced a misleading circular-import error rather than a missing-file
error, so it checks that all twelve files exist and parse before anything imports them. The
test step raises `SystemExit` on failure, so no sweep can run against a library that does
not pass its own suite.

```mermaid
flowchart TD
    S1["1 · setup<br>pin versions, mount Drive for the weight cache"] --> S2["2 · write 11 kvlab modules + selftest.py"]
    S2 --> S3["3a · verify every file exists and parses"]
    S3 --> S4["3b · run selftest.py<br>201 checks"]
    S4 -->|"any failure"| STOP["SystemExit<br>the run stops here"]
    S4 -->|"all pass"| S5["4 · detect environment<br>GPU, RAM, INT4 tensor cores, seed"]
    S5 --> S6["5 · select the three models"]
    S6 --> S7["6 · sweep<br>4 strategies x 3 models, grow until OOM"]
    S7 --> S8["7 · capacity results"]
    S7 --> S9["7b · fixed target, quality, throughput, layout"]
    S7 --> S10["7c · reader"]
    S8 --> S11["8 · generalization<br>predicted vs measured"]
    S9 --> S11
    S10 --> S11
    S11 --> S12["9 · figure<br>reach_by_model.png"]
    S12 --> S13["10 · evaluation section<br>results_and_evaluation.txt"]
    S13 --> OUT["8 CSV artifacts per device"]
```

### Answer quality as an enforced constraint

The floor below which the policy may not descend is derived from measurement, not
hard-coded. Teacher-forced perplexity is scored on PG-19 with the text held in each
candidate format, and a precision is admissible if it raises perplexity by no more than a
stated budget, here 2%.

Two checks run before any verdict is trusted, because an earlier run produced a clean
looking result from text the models had memorized. The scored window must have a distinct
character ratio of at least 0.95, and the full-precision perplexity must fall in a range
where quantization error could plausibly appear. A perplexity near 1 indicates recitation,
on which quantization error cannot surface, so such a result is marked invalid rather than
passing.

## Experimental setup

Both runs used identical code. The random seed is 0, applied to Python, PyTorch, and CUDA.

| | Run A | Run B |
|---|---|---|
| GPU | Tesla T4 | A100-SXM4-40GB |
| Architecture | Turing SM75 | Ampere SM80 |
| Memory | 15.6 GB | 42.4 GB |
| Multiprocessors | 40 | 108 |
| INT4 tensor cores | absent | present |
| System RAM | 13.6 GB | 89.6 GB |
| PyTorch / Transformers | 2.11.0+cu128 / 4.46.3 (pinned) | same |

| Model | Attention | n_layers | n_kv | d | KV per token |
|---|---|---|---|---|---|
| Phi-3.5-mini-instruct | MHA | 32 | 32 | 96 | 384 KB |
| Llama-3.2-3B | GQA | 28 | 8 | 128 | 112 KB |
| Qwen2.5-3B | GQA | 36 | 2 | 128 | 36 KB |

The three models span 10.7x in per-token cache cost at comparable parameter counts, which
is what the generalization claim rests on.

Parameters, fixed before the sweep: blocks hold 128 tokens; the trigger is 4,096 tokens of
headroom; the reserve is 0.8 GB; checks occur every 256 tokens; the cooldown is 2,048
tokens; the switch group is capped at 32 blocks and reduced to fit a budget of half the
currently free memory; the quality budget is 2% perplexity. Decoding is greedy at batch
size one. Cache growth uses a 4,096-token seed fed in 1,024-token chunks.

Both committed runs used the notebook's `fast` preset, which is what sets the 1,024-token
chunk, the 2,048-token perplexity window, one repeat per capacity point, and three per
throughput point. The `full` preset moves those to 512, 4,096, and a larger ballast target.
Capacity points are deterministic, so repeating them costs wall-clock and returns identical
numbers; the repeats are spent on throughput, where the variance actually is.

Each run reserves ballast so that the memory left for the cache is a function of the model
rather than the device. The consequence must be stated plainly: it normalizes the two GPUs
to approximately the same effective card, so the capacity results are a replication under
matched memory rather than a cross-device test. Throughput, layout, and reader results are
unaffected and are genuine cross-device measurements.

## Results

Out-of-memory points are deterministic and were run once per configuration. Throughput is
the median of three timed repeats with the spread reported. The layout comparison is a
single run per cell and is the thinnest result here.

### Verdicts against the pass conditions fixed before measurement

Identical on both devices.

| | Verdict | Evidence |
|---|---|---|
| H1 mechanism | **Supported** | worst transient 2.6% of cache, range 1.0 to 2.6%, across 10.7x in footprint and two devices |
| H2 versus full precision | Rejected | 1.89 to 3.18x always-FP16; fails the 2x bar on Qwen2.5-3B |
| H3 versus strongest baseline | Rejected | 0.82 to 0.97x always-INT4, and zero full-precision tokens survive to delivery |
| H4 predictability | Rejected | leave-one-out 15.4% and 16.6% against a 10% bar |
| Null H0 | Not rejected | on every axis measured, some fixed configuration matched or beat adaptation |

One of four pre-registered hypotheses is supported and the null stands. That outcome is
reported rather than the trade-off the study set out to find.

### The memory bound holds

Peak transient stayed between 1.0% and 2.6% of the cache being converted, against roughly
150% for a copy-based implementation. Rescues completed in 89 to 603 ms. Steady-state
monitoring cost 153 to 184 microseconds per check on the T4 and 120 to 149 on the A100,
totalling under 15 ms across an entire run.

The transient is byte-identical across devices, which is the signature of deterministic
arithmetic and supports treating the bound as a property of the algorithm rather than of
the hardware.

Source: `results/*/headtohead.csv`, columns `peak_extra_mb`, `switch_ms`, `monitor_us`.

### Capacity: adaptation loses to fixed INT4

Context reached before out-of-memory, T4 then A100 where they differ.

| Model | always-FP16 | always-INT8 | always-INT4 | adaptive | vs FP16 | vs INT4 |
|---|---|---|---|---|---|---|
| Phi-3.5-mini | 11,264 | 22,528 | 36,864 | 35,840 | 3.18x | 0.97x |
| Llama-3.2-3B | 22,528 / 19,456 | 36,864 / 31,744 | 56,320 / 47,104 | 46,080 / 41,984 | 2.05x, 2.16x | 0.82x, 0.89x |
| Qwen2.5-3B | 37,888 | 58,368 | 75,776 / 76,800 | 71,680 | 1.89x | 0.95x, 0.93x |

Adaptation exceeds full precision on every model but falls short of fixed 4-bit storage on
every model, by 1,024 to 10,240 tokens. H2 fails narrowly and instructively on Qwen2.5-3B,
whose aggressive grouped-query attention gives it the smallest cache relative to its weights
and therefore the least to gain from compressing it. Models that need adaptation least
benefit from it least, which is coherent rather than anomalous.

![Context reached before out-of-memory, by strategy and model, Tesla T4](../results/t4/reach_by_model.png)

*Tesla T4. The A100 panel is `results/a100/reach_by_model.png`. Because ballast normalizes
free memory per model rather than per device, the two are near-replicas rather than a
cross-device comparison.*

### The fixed-target run

Because the capacity sweep ends only when memory is exhausted, it forces the controller to
the quality floor every time and can produce just one outcome. The fixed-target experiment
removes that compulsion by asking each strategy for a set amount of context placed between
the measured FP16 and INT8 walls.

Full precision failed all three targets and the other three strategies delivered. The
result that matters is the last column: adaptive and always-INT4 hold identical bytes at
delivery, to four decimal places, on all three models and both devices. Tokens were written
while the cache was still FP16, but those tokens were re-encoded before the target was
reached, so the number of full-precision tokens surviving to delivery is zero.

Source: `results/*/fixed_target.csv`.

### Answer quality

Teacher-forced perplexity on PG-19 over a 2,048-token window at stride 512. The cost shown
is the increase over full precision, which is what the 2% budget applies to.

| Model | FP16 | INT8 | INT4 | INT4 cost, T4 | INT4 cost, A100 |
|---|---|---|---|---|---|
| Phi-3.5-mini | 7.6117 | 7.6120 | 7.7041 | +1.21% | +1.46% |
| Llama-3.2-3B | 7.4060 | 7.4071 | 7.5321 | +1.70% | +1.22% |
| Qwen2.5-3B | 7.7295 | 7.7273 | 7.8369 | +1.39% | +1.83% |

Every precision cleared the budget on both devices, so the derived floor was INT4
throughout. The corpus checks passed with a distinct character ratio of 1.0 and
full-precision perplexities between 7.41 and 7.73, which is the range where quantization
error can appear. The guard is nevertheless capable of refusal: re-run with the budget
tightened to 0.1% it excluded INT4 and raised the floor to INT8 on all six model and device
pairs, which is recorded as `strict_floor` in `quality_guard.csv`.

One observation qualifies the result. The INT4 cost for Qwen2.5-3B moved from 1.39% on the
T4 to 1.83% on the A100, and for Llama-3.2-3B in the opposite direction. The derived floor
is therefore device-sensitive at the margin.

Source: `results/*/quality.csv`, `results/*/quality_guard.csv`.

### Throughput does not follow bandwidth

Decode throughput in tokens per second, paged layout, batch one, median of three.
Parenthesized values are relative to that device's own full-precision result.

| Model | Device | FP16 | INT8 | INT4 |
|---|---|---|---|---|
| Phi-3.5-mini | T4 | 8.71 | 4.04 (0.46x) | 1.77 (0.20x) |
| | A100 | 18.28 | 5.39 (0.29x) | 2.10 (0.11x) |
| Llama-3.2-3B | T4 | 9.85 | 4.29 (0.44x) | 1.58 (0.16x) |
| | A100 | 26.78 | 5.04 (0.19x) | 1.79 (0.07x) |
| Qwen2.5-3B | T4 | 11.81 | 3.70 (0.31x) | 1.30 (0.11x) |
| | A100 | 19.80 | 3.86 (0.19x) | 1.37 (0.07x) |

Read at face value, low-bit storage is 2.2 to 15.0x slower. The stock path reconstructs
every layer's cache in FP16 on each forward pass, so a quantized cache pays the
dequantization work without ever transmitting fewer bytes to the attention kernel.

The cross-device comparison sharpens this into a testable claim. If low-bit KV storage
helps because decoding is bandwidth-bound, a device with roughly five times the memory
bandwidth should widen the advantage. It does the opposite. Full precision gains 1.68 to
2.72x from the A100 while low-bit storage gains 1.04 to 1.33x, so the penalty relative to
full precision worsens from 0.31 to 0.46x on a T4 to 0.19 to 0.29x on an A100. The A100
reports INT4 tensor cores as present and it changes nothing, because no part of this
software path reaches them.

The reading is that on an unfused path the binding constraint is dequantization work rather
than data movement, and that the bandwidth argument for low-bit KV cannot be evaluated at
all without the fused kernel that the argument presupposes.

Source: `results/*/throughput.csv`.

### Layout is a space-for-time trade

Holding precision at INT8 and varying only whether the dequantized view is rebuilt each pass
or retained between passes produces the largest single effect in the study: 2.6 to 3.8x on
the T4 and 3.7 to 6.0x on the A100.

An earlier version of this work reported that figure alone, described the two arrangements
as holding identical bytes, and treated the result as a free win. That description was
wrong. The retained arrangement holds the quantized blocks and a full-precision copy of the
whole cache, so it costs 2.84 to 2.87x the paged arrangement. Compared against always-FP16
at the same context, 8-bit storage in the retained arrangement uses 1.53x the memory of full
precision on all three models and both devices, for 1.07 to 1.34x the speed. In a study
whose objective is capacity, that configuration is a regression rather than an improvement.

Source: `results/*/layout.csv`.

### Exact attention over compressed blocks

The reader and the full-rebuild path agree exactly, at a maximum relative error of 0.0 and
cosine similarity of 1.0 across all twelve measured configurations, while the reader uses
3.73 to 5.34x less working memory for the attention step. Its speed ratio is 0.71 to 1.01x
on the T4 and 0.68 to 0.86x on the A100, which is the expected result for a host-level loop
that removes a memory transient while paying launch overhead once per group.

Exact agreement is worth dwelling on because it is not automatic. It shows the numerical
error introduced by quantization lies entirely in the stored values and not in the reading
procedure, so a future fused kernel has a verified reference implementation to test against.

Source: `results/*/reader.csv`.

### Capacity prediction, and a corrected input

An earlier version of this study concluded that predicting deployable context from a
free-memory reading is unsound, and that calibrating from one measured wall was the remedy.
The evidence was a mean absolute error of 98.4% against 15.3%.

The conclusion was wrong, and the diagnostic that revealed it was already present in the
data: the errors ranked in a consistent order rather than scattering, which indicates a
mis-specified input rather than a mis-specified model. The driver reports memory free at the
driver level and does not count blocks the caching allocator has reserved but not handed
out, although a new tensor can occupy those immediately. The under-report is provable from
the run itself, because the measured full-precision cache exceeded the free memory the
formula was given on all three models, and a cache cannot exceed the memory it grew into.

| Input | Device | Formula | Self-calibrated |
|---|---|---|---|
| driver free, prior run | T4 | 98.4% | 15.3% |
| allocator-aware | T4 | **11.6%** | 16.0% |
| allocator-aware | A100 | **12.3%** | 16.3% |

Substituting an allocator-aware figure reduces the formula's error to 11.6% and 12.3%, and
the configuration formula now outperforms self-calibration on both devices. Leave-one-out
validation, refitting on two models and predicting the third, gives 15.4% and 16.6%, so H4
is rejected against its 10% threshold. The residual error is concentrated: Qwen2.5-3B at
INT4 is the single systematic outlier at roughly -34%, while every other point falls within
plus or minus 18%.

Two caveats belong with this result. The constants were fitted against the erroneous input,
so 11.6% is what stale constants achieve on corrected data and refitting should improve it.
The self-calibrated predictor uses a coefficient fitted under the same conditions and is
correspondingly disadvantaged.

Source: `results/*/generalization.csv`.

### How much freed memory becomes usable

The controller records both the headroom it projected when choosing a target and the
headroom it measured at the following check, which permits a direct comparison once the
tokens written in between are accounted for.

Between 36% and 50% of the memory a rescue releases never becomes usable headroom,
consistently across two models and two devices. This quantity is normally inferred from the
presence of a shortfall; here it is measured. It also supplies the mechanism behind the
capacity shortfall above, since a cache assembled at one precision from the start never
creates the mismatch that a converted cache leaves behind.

The finding has an immediate design consequence. Algorithm 2 assumes freed memory is fully
recoverable, so on two of three models it announced that a single rung would restore the
requirement, was wrong, and a second rescue fired once the cooldown expired. Applying a
realisation factor near 0.6 to the projection would have produced single-step behaviour on
the other two models.

## Why the policy does not yet earn its place

H3 fails on both clauses, and the second failure is the more serious. The intended finding
was equal context at better quality; what the measurements show is less context at identical
quality. The reason is architectural rather than a matter of tuning. The re-encoder converts
every block, so the cache is always at a single uniform precision, and a full-precision
prefix cannot survive a rescue no matter what the policy decides. Making the trigger aware
of the delivery target, which was implemented, does not change this, because the constraint
lies in the re-encoder rather than in the trigger.

The implication is a concrete design change. Converting only as many blocks as are needed to
free the required memory, oldest first, would leave a full-precision window intact and make
the cache genuinely mixed in precision. That is also the one behaviour no fixed
configuration can imitate, so it is where a benefit hypothesis would have a fair chance.

## Limitations

**No fused low-bit kernel.** Every throughput figure measures the stock attention path,
which reconstructs each layer in FP16 on every forward pass. The precision and layout axes
were never crossed at more than one context length, and the missing full-precision
contiguous cell is the one that would settle whether low-bit storage can beat the best
available full-precision configuration.

**Capacity is not cross-device.** Ballast matched the effective card across the two GPUs, so
the capacity section is a replication under matched memory. A device-proportional ballast,
or none, would make it a genuine transfer test.

**Quality is perplexity only, at one context length.** No retrieval or long-document
question-answering benchmark was run. RULER or LongBench would be the appropriate
instruments. Perplexity is measured over a 2,048-token window while capacity claims extend
to 76,800 tokens, an extrapolation of roughly six to thirty-seven times.

**Two baselines specified but not executed.** A copy-based re-encoder would convert H1's
contrast from arithmetic into measurement, and an oracle selector would bound how much of
adaptation's shortfall is fixable policy error.

**Fitted constants are stale.** The capacity constants were fitted against the erroneous
free-memory input and have not been refitted, so the capacity prediction result understates
what the corrected model can achieve.

**Scope.** Three models, all decoder-only transformers between 3 and 4 billion parameters,
batch size one, greedy decoding, no beam search, and two GPUs from one vendor. Capacity
points are single samples.

## Verification

`tests/selftest.py` runs 201 checks and gates the notebook: the sweep does not start if it
fails. It covers INT4 packing, quantization round-trips, cache bookkeeping, policy
transitions, storage accounting, the layout equivalence, the quality guard's ability to
refuse, the reader's exactness against a reference attention, and the memory bound of
Algorithm 1.

The suite is not decorative. Two of the defects reported in the paper, a mis-counted scale
term and an unreported resident copy, survived earlier versions of it precisely because it
exercised only the configurations in which they were invisible.

The most important single check is `test_switch_memory_bound`, which asserts a budget rather
than a group size. A fixed group is not a bound: peak transient scales with block size and
model, and with group 32 on a 25 MB cache an early implementation peaked at 22 MB, which is
88% of what it was re-encoding.

## Scope against the SYM06 objectives

This is an inference-time systems study of a single component, not a full training platform.
The mapping below states what exists in this repository for each objective and what does
not. Nothing is claimed that is not in the code.

**Proposed system design.** Six named components with separable responsibilities, a stated
data flow, three algorithms, and a derived cost model in Eq. 1. The distinction between
building the system and developing models is structural here rather than rhetorical: the
model is frozen and never trained, and every design decision concerns the serving system
around it. See System design above.

**Dataset management service.** `corpus.py` is the data surface. It fetches PG-19 through a
parquet mirror, falls back to deterministic generated text when the fetch fails, and gates
both on a fitness check before any number derived from them is trusted: distinct character
ratio at least 0.95, and a plausibility band on the resulting perplexity. The corpus actually
used is recorded per run in `quality_guard.csv`, and generation is seeded so a fixed seed
reproduces the same text. There is no dataset registry, no content-addressed versioning, and
no DVC or LakeFS integration. Reproducibility here comes from pinned versions and a fixed
seed, not from a versioning service.

**Model training service.** Not built, and deliberately so. The research question is an
inference-time one, so all three models are loaded as frozen pretrained checkpoints through
`runtime.load_model`. What exists of a training service's concerns is the reproducibility
half: `core.detect` captures the environment, versions are pinned, the seed is applied to
Python, PyTorch, and CUDA, and each run is isolated in a single self-contained notebook.

**Distributed training service.** Not built. Every measurement is single-GPU at batch size
one. There is no Kubernetes deployment, and no data, model, or pipeline parallelism. The
cross-device work here is two independent single-GPU runs, reported as a replication.

**Hyperparameter optimization service.** No search over model hyperparameters was run. The
system's own parameters, listed under Experimental setup, were fixed before the sweep and
pre-registered rather than tuned, which is what makes the hypothesis verdicts meaningful.
`policy.simulate` is the closest analogue: it sweeps policy configurations analytically
against a memory budget without needing a GPU, and `tests/selftest.py` uses it to compare
adaptive against fixed strategies. This is configuration analysis, not Hyperopt, Optuna, or
Ray Tune.

**Model serving design.** This is the centre of the project. The problem statement is a
serving problem, stated as a constrained capacity problem with an explicit decision variable
and objective. The three established responses to an oversized context, truncate, evict, and
fail, are analyzed and a fourth is proposed and measured. Inference-time monitoring is part
of the design rather than bolted on: the memory sensor drives the controller.

**Model serving implementation.** `AdaptiveKVCache` implements the Transformers `Cache`
interface, so it drops into an unmodified `model.generate()` and is exercised that way on
three architectures. Quality gates are real and enforced: the self-test blocks the run, and
the quality guard derives an accuracy floor from measurement and can refuse a precision.
Post-deployment monitoring surfaces are `cache.report()`, `cache.trace`, `cache.switch_log`,
and `cache.overhead_us()`. TorchServe is not used, and no comparison of serving libraries was
implemented in code.

**Metadata and artifact store.** Every number in the paper is traceable to one of sixteen CSV
artifacts under `results/`, written by the run that produced it. `evaluation.py` generates the
paper's Results and Evaluation section directly from those artifacts, so the prose cannot
drift from the experiment. Per-rescue lineage is recorded in `switch_log` with the sequence
position, the width before and after, the elapsed time, and the peak transient.
`results_and_evaluation.txt` is the generated section as it stood at the end of each run.
There is no MLflow or ML Metadata integration; the store is a flat, versioned set of files.

**Workflow orchestration.** The notebook is the pipeline, and it is a linear DAG with one
hard gate: setup, write the eleven modules, verify every file exists and parses, run the test
suite, detect the environment, select models, run the sweep, emit results, emit the figure,
generate the evaluation section. The verify step exists because a skipped `%%writefile` cell
produced a misleading circular-import error rather than a missing-file error. The test step
raises and stops the run on failure. Airflow, Argo, and Metaflow are not used, and no
comparison of them was implemented.

**Path to produce the software solution.** Packaging is `pyproject.toml` with pinned
dependencies over a `src` layout. The integration strategy is the drop-in interface: an
existing script becomes adaptive by changing one argument, which is what makes the component
adoptable without changes to the serving loop around it. The quality gate before any
experiment is the test suite. What has not been built is the deployment half: no A/B testing,
no canary strategy, and no production release process, because the artifact is a research
component rather than a deployed service. The concrete next step is stated above under why
the policy does not yet earn its place.

The presentation objective is delivered separately and is out of scope for this repository.

