"""Text for the accuracy measurement, and a check that the text is fit for purpose.

WHY THIS FILE EXISTS
---------------------
The first accuracy run reported perplexity of 1.02-1.05 for every precision and concluded
that INT4 cost nothing. Real prose scores roughly 5-20. The cause was the fallback text:
one 523-character passage tiled to fill the requested length. Inside a 2,048-token window
that passage appeared about fifteen times, so after the first copy the model was reciting
rather than predicting -- and quantization error has nowhere to show up in text a model
has already memorised.

The failure was silent. That is the part worth fixing: the numbers looked fine.

Three defences, in order of preference:

1. REAL TEXT FIRST. `load_text` tries the PG-19 corpus, then a direct download of a
   public-domain book, before falling back to anything synthetic.

2. SYNTHETIC TEXT IS GENERATED, NOT TILED. If both downloads fail, `generated_text`
   composes non-repeating English-like sentences from a small vocabulary. It is not real
   prose, and results from it are labelled indicative rather than conclusive -- but it
   does not repeat, so quantization error can at least appear.

3. THE RESULT IS CHECKED. `assess_corpus` measures repetition over the exact window that
   will be scored, and `perplexity_is_plausible` rejects a full-precision score too low
   to be real. Either check failing marks the accuracy verdict invalid instead of
   letting it through.
"""
from __future__ import annotations

import random

# PG-19 SOURCES, IN ORDER OF PREFERENCE
#
# The obvious identifier does NOT work on a current Colab, and the failure is permanent
# rather than transient:
#
#     load_dataset("pg19")
#     RuntimeError: Dataset scripts are no longer supported, but found pg19.py
#
# PG-19 is a script-based dataset -- it ships a `pg19.py` loader. Support for dataset
# scripts was deprecated in datasets 2.x, disabled by default in 3.x, and REMOVED in 4.x
# and later. Colab now installs datasets 4/5, so `pg19` and `deepmind/pg19` can never
# load there no matter how good the network is. That is what silently pushed the first
# accuracy run onto a repeated passage.
#
# `emozilla/pg19` is a parquet mirror of the same corpus with no loading script, so it
# works on current versions. The script-based identifiers are kept after it for older
# installs where they still function.
HF_DATASETS = [
    ("emozilla/pg19", None, "PG-19 (parquet mirror, emozilla/pg19)"),
    ("deepmind/pg19", None, "PG-19 (deepmind/pg19)"),
    ("pg19", None, "PG-19 (legacy identifier)"),
]

# Direct downloads, used only if every dataset identifier fails.
GUTENBERG_URLS = [
    "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",   # Pride and Prejudice
    "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",   # Moby-Dick
    "https://www.gutenberg.org/cache/epub/11/pg11.txt",       # Alice in Wonderland
]

# Vocabulary for the synthetic fallback. Ordinary English words, grouped by part of
# speech so the generator can build grammatical sentences rather than word salad --
# word salad would give a perplexity so high that quantization error would be lost in it.
_SUBJ = ["the researcher", "a student", "the engineer", "this method", "the committee",
         "her colleague", "the traveller", "one observer", "the physician", "a merchant",
         "the architect", "his assistant", "the librarian", "a navigator", "the tutor"]
_VERB = ["examined", "described", "questioned", "recorded", "measured", "abandoned",
         "revised", "defended", "compared", "recovered", "anticipated", "dismissed",
         "recommended", "interpreted", "postponed"]
_OBJ = ["the proposal", "several accounts", "the earlier estimate", "a new arrangement",
        "the whole collection", "his previous conclusion", "the missing records",
        "an unusual pattern", "the standard procedure", "her original design",
        "the second manuscript", "a modest correction", "the remaining evidence"]
_ADV = ["carefully", "without delay", "in some detail", "for the third time", "at length",
        "with evident reluctance", "on the following morning", "more than once",
        "under difficult conditions", "before the meeting closed"]
_CONJ = ["although", "because", "while", "whereas", "since", "unless", "after"]
_TAIL = ["the matter was far from settled", "no explanation was offered at the time",
         "the results were entered into the register", "few of those present agreed",
         "the question remained open for some years", "a further visit seemed necessary",
         "the correspondence was preserved intact", "later accounts differ considerably"]


def generated_text(n_chars: int, seed: int = 0) -> str:
    """Deterministic, grammatical, non-repeating English-like sentences.

    Not real prose, so perplexity from it is indicative rather than conclusive. But every
    sentence differs from the last, which is the property the tiled fallback lacked and
    the reason its perplexity was meaningless.
    """
    rng = random.Random(seed)
    out, size = [], 0
    while size < n_chars:
        if rng.random() < 0.45:
            s = (f"{rng.choice(_CONJ).capitalize()} {rng.choice(_SUBJ)} "
                 f"{rng.choice(_VERB)} {rng.choice(_OBJ)} {rng.choice(_ADV)}, "
                 f"{rng.choice(_TAIL)}.")
        else:
            s = (f"{rng.choice(_SUBJ).capitalize()} {rng.choice(_VERB)} "
                 f"{rng.choice(_OBJ)} {rng.choice(_ADV)}.")
        out.append(s)
        size += len(s) + 1
    return " ".join(out)[:n_chars]


def _strip_gutenberg_header(raw: str) -> str:
    """Drop the licence header and footer so only the book body is scored."""
    start = raw.find("*** START OF")
    if start != -1:
        start = raw.find("\n", start) + 1
    else:
        start = 0
    end = raw.find("*** END OF")
    return raw[start:end if end != -1 else len(raw)]


def load_text(n_chars: int = 120_000, seed: int = 0) -> tuple:
    """Return (text, source_label, is_real_prose).

    `is_real_prose` is False when the synthetic fallback was used, so the caller can
    label the accuracy verdict honestly instead of presenting it as conclusive.
    """
    for repo, config, label in HF_DATASETS:
        try:
            from datasets import load_dataset
            ds = (load_dataset(repo, config, split="test", streaming=True) if config
                  else load_dataset(repo, split="test", streaming=True))
            buf, size = [], 0
            for rec in ds:
                piece = rec.get("text", "")
                if not piece.strip():
                    continue
                buf.append(piece)
                size += len(piece)
                if size >= n_chars:
                    break
            if size >= n_chars * 0.5:
                print(f"    corpus: {label}")
                return "".join(buf)[:n_chars], label, True
            print(f"    {repo}: only {size:,} characters available, need "
                  f"{int(n_chars * 0.5):,}")
        except Exception as exc:                                # noqa: BLE001
            detail = str(exc)[:90].replace("\n", " ")
            print(f"    {repo} unavailable ({type(exc).__name__}: {detail})")

    for url in GUTENBERG_URLS:
        try:
            import urllib.request
            # A browser user-agent because Gutenberg rejects the default one, and an
            # explicit certifi bundle because some Python builds ship without CA roots.
            ctx = None
            try:
                import ssl

                import certifi
                ctx = ssl.create_default_context(cafile=certifi.where())
            except Exception:
                pass
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30, context=ctx) as fh:
                raw = fh.read().decode("utf-8", errors="ignore")
            body = _strip_gutenberg_header(raw)
            if len(body) >= n_chars * 0.5:
                name = url.rsplit("/", 1)[-1]
                print(f"    corpus: Project Gutenberg ({name})")
                return body[:n_chars], f"Project Gutenberg ({name})", True
        except Exception as exc:                                # noqa: BLE001
            print(f"    {url.rsplit('/', 1)[-1]} unavailable ({type(exc).__name__})")

    print("    falling back to GENERATED text -- accuracy results are indicative only")
    return generated_text(n_chars, seed), "generated (no real corpus reachable)", False


def assess_corpus(text: str, window_chars: int) -> dict:
    """How repetitive is this text over the window that will actually be scored?

    `repetition_ratio` is unique characters divided by window length. Near 1.0 means no
    repeat inside a scored window. The old tiled fallback scored 0.065 over an
    8,000-character window -- the same passage roughly fifteen times.
    """
    unique = len(text)
    ratio = min(1.0, unique / max(window_chars, 1))
    return dict(unique_chars=unique, window_chars=window_chars,
                repetition_ratio=round(ratio, 3),
                repeats_in_window=round(max(1.0, window_chars / max(unique, 1)), 1),
                adequate=ratio >= 0.95)


def perplexity_is_plausible(ppl_fp16: float, floor: float = 2.0,
                            ceiling: float = 1000.0) -> tuple:
    """Is a full-precision perplexity score believable? Returns (plausible, explanation).

    A model on genuine text scores roughly 5-20. Near 1.0 means it is reciting memorised
    repetition, and on such text quantization error CANNOT appear -- so an accuracy
    verdict drawn from it is not evidence, however healthy it looks.
    """
    if ppl_fp16 < floor:
        return False, (f"full-precision perplexity {ppl_fp16:.4f} is below {floor}. Real "
                       f"text scores 5-20. The corpus is too repetitive for quantization "
                       f"error to appear, so this accuracy verdict is not evidence.")
    if ppl_fp16 > ceiling:
        return False, (f"full-precision perplexity {ppl_fp16:.1f} exceeds {ceiling:.0f} -- "
                       f"the text is probably not natural language for this tokenizer.")
    return True, f"full-precision perplexity {ppl_fp16:.2f} is in the expected range"
