# Bounded In-Place Precision Adaptation of a Live Key/Value Cache Under Memory Pressure

Kenneth Peter Fernandes  
Harrisburg University of Science and Technology  
CISC 777 - Research Symposium Paper 
SYM06 Software Embedding  

A KV cache that changes its own storage precision while the model is mid-generation,
driven by memory pressure rather than by a schedule. When the device is about to fill, it
re-encodes its blocks to a narrower format in place and keeps going, retaining every token
instead of truncating the prompt or evicting tokens.

The mechanism works. The policy built on it does not yet earn its place. Both outcomes are
reported.

```python
from kvlab import AdaptiveKVCache, MemoryPolicy

cache = AdaptiveKVCache(policy=MemoryPolicy(trigger_tokens=4096))
out = model.generate(input_ids, past_key_values=cache, max_new_tokens=4000)
print(cache.report())
```

`AdaptiveKVCache` implements the Hugging Face Transformers `Cache` interface, so a stock
`model.generate()` uses it with no patching.

## Documentation

**[docs/DESIGN.md](docs/DESIGN.md)** is the full write-up: problem statement, the six
components and how they connect, the three algorithms, the experimental setup, every
measured result, the limitations, and the mapping to the SYM06 objectives. A rendered
[PDF](docs/DESIGN.pdf) of the same document is included for offline reading.

This README is the summary and the starting point.

## Repository layout

```
.
├── pyproject.toml          packaging and pinned dependencies
├── docs/
│   ├── DESIGN.md           the full design and evaluation write-up
│   ├── DESIGN.pdf          the same document, rendered
│   └── build_pdf.sh        regenerates the PDF from the markdown
├── src/kvlab/              the library, eleven modules
├── tests/selftest.py       201 checks, CPU or GPU, no downloads
├── notebooks/              the two executed Colab runs
│   ├── AdaptiveKV-t4.ipynb
│   └── AdaptiveKV-a100.ipynb
└── results/                measured artifacts, one directory per device
    ├── t4/
    └── a100/
```

| Module | Role |
|---|---|
| `core.py` | memory sensor, quantization primitives, INT4 packing, environment capture |
| `cache.py` | Storage. `SwitchableKVCache` and the bounded in-place re-encoder |
| `policy.py` | Decider. `MemoryPolicy`, headroom projection, step sizing, cooldown |
| `adaptive.py` | Monitor. `AdaptiveKVCache`, the system end to end |
| `reader.py` | attention computed directly over quantized blocks |
| `quality.py` | perplexity and attention drift, and the derived precision floor |
| `corpus.py` | the accuracy corpus and the check that it is fit for purpose |
| `runtime.py` | model specs, capacity arithmetic, chunked prefill, model loading |
| `report.py` | sectioned plain-text output for long sweeps |
| `evaluation.py` | writes the paper's Results and Evaluation section from the run |
| `__init__.py` | public exports |

## Quick start

The library installs from source. `src` layout, so an install is what puts `kvlab` on the
path.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python tests/selftest.py
```

The self-test needs no GPU and downloads nothing. It runs in under a minute and exits
non-zero on any failure.

To reproduce the measurements, open either notebook in Google Colab, set
`Runtime > Change runtime type > GPU`, and run all cells. Each notebook is self-contained:
it writes the eleven `kvlab` modules and the test suite into the session with `%%writefile`
cells, runs the tests as a gate, then runs the sweep. Nothing needs to be uploaded or
cloned. A gated Hugging Face token is required for the Llama checkpoint.

## Results at a glance

Three models spanning 10.7x in per-token cache cost, on a Tesla T4 and an A100-40GB. Four
hypotheses with pass conditions fixed before any measurement was taken. Verdicts identical
on both devices.

| | Verdict | Evidence |
|---|---|---|
| H1 mechanism | **Supported** | peak transient 1.0 to 2.6% of the cache, against roughly 150% for a copy-based rewrite |
| H2 versus full precision | Rejected | 1.89 to 3.18x always-FP16, short of the 2x bar on Qwen2.5-3B |
| H3 versus strongest baseline | Rejected | 0.82 to 0.97x always-INT4, and zero full-precision tokens survive to delivery |
| H4 predictability | Rejected | leave-one-out 15.4% and 16.6% against a 10% bar |
| Null H0 | Not rejected | on every axis measured, some fixed configuration matched or beat adaptation |

Context reached before out-of-memory, T4:

![Context reached before out-of-memory, by strategy and model, Tesla T4](results/t4/reach_by_model.png)

Adaptation exceeds full precision on every model and falls short of fixed 4-bit storage on
every model. Three further results are independent of whether the policy is made to work:
capacity prediction from a free-memory reading is sound once the reading accounts for the
allocator, which cuts mean absolute error from 98.4% to 11.6%; between 36% and 50% of the
memory a rescue releases never becomes usable headroom; and on an unfused attention path
low-bit KV storage does not benefit from a faster device.

Full tables, the measurement conditions, and the caveats are in
[docs/DESIGN.md](docs/DESIGN.md#results).

## Scope

This is an inference-time study of one component, not a training platform. Nothing here is
trained; all three models load as frozen pretrained checkpoints.

Present in code: the system design and its six components, a model serving design and a
working serving implementation against the Transformers cache interface, a dataset surface
with a fitness gate in `corpus.py`, a flat artifact store of sixteen CSVs with per-rescue
lineage, a gated pipeline in the notebook, and packaging with pinned dependencies.

Not built, and named as such: model training and distributed training services, Kubernetes,
hyperparameter search, TorchServe, MLflow or ML Metadata, and Airflow, Argo, or Metaflow.
The presentation objective is delivered separately and is out of scope for this repository.

The full objective-by-objective mapping, with the specific files behind each claim, is in
[docs/DESIGN.md](docs/DESIGN.md#scope-against-the-sym06-objectives).

## Notes for anyone editing this

The `%%writefile` cells inside each notebook carry a full copy of every file in `src/kvlab/`
and of `tests/selftest.py`. That duplication is what makes the notebooks self-contained on
Colab. The copies currently match. An edit under `src/` has to be mirrored into both
notebooks, or the two will drift silently.

The two notebooks have byte-identical cell sources. They differ only in the
`metadata.colab.gpuType` field and in their saved outputs.

`docs/DESIGN.pdf` is generated from `docs/DESIGN.md`. After editing the markdown, run
`docs/build_pdf.sh` rather than editing the PDF.

## AI usage

Claude (Anthropic), accessed through the Claude Code command line interface, between 25 July
and 1 August 2026. The tool was used for implementation, debugging, analysis, and drafting.
It was not used to generate, estimate, or adjust any experimental result. Every number in
this repository originates from an execution of the notebook on Google Colab and is traceable
to a CSV artifact.

The author selected the research problem, chose memory-triggered adaptation over the
alternatives considered, selected the models and target hardware, ran every experiment, and
directed the analysis. The author takes full responsibility for the content, including the
experimental design, the execution, the interpretation, and any error that remains.
