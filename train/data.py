"""Training data: every tagged corpus that downloads without registration, split per dataset.

    python -m train.data [--sources bosque gsd ...] [--exclude macmorpho ...] [--balance sqrt]

Each dataset gives a train, a dev and a test part:

- A UD treebank uses its official files. A treebank with train and no dev gives every
  10th train sentence (offset 5) to dev. A treebank with only a test file gives no
  training data.
- A corpus that `benchmarks/run.py` scores on every n-th sentence uses the same rule for
  test (sentence index % n == 0), index % n == n // 2 for dev, and the rest for train.
- A corpus that the benchmark scores whole (split "all") is test only.
- The three bifonia sets group their rows by (word, sense). `bifonia-synth` has a train and a test
  file: dev is every 10th row of each group of the train file. `bifonia-wild` and `bifonia-gold`
  have one file: each group, ordered by `sentence_hash`, gives about 20 % to test, 10 % to dev and
  the rest to train, and at least one row to test (see `bifonia_split`).
- A corpus behind a registration or a click-through licence (`access`) is test only.

The leak guard drops from train and dev every sentence whose `sentence_key` is in the test
part of any dataset, and an assertion checks that none is left. Train also drops each
sentence that is in the train part of an earlier source or in any dev part.
"""
import argparse
import hashlib
import random
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Set, Tuple

from benchmarks.datasets import DATASETS, UD_RELEASE, Dataset, bifonia_rows, load

SEED = 13
# The official CoNLL-U files of each UD treebank at UD_RELEASE.
UD_PARTS = {
    "bosque": ("train", "dev", "test"), "gsd": ("train", "dev", "test"), "pud": ("test",),
    "cintil": ("train", "dev", "test"), "petrogold": ("train", "dev", "test"),
    "porttinari": ("train", "dev", "test"), "dantestocks": ("train", "dev", "test"),
    "portjur": ("train", "dev", "test"), "pprincipe": ("test",), "alienista": ("train", "test"),
}
DEV_EVERY = 10
# Benchmark sets that hold a whole training treebank, train split included. They give no
# training data, their score is in-domain, and the leak guard skips them while that treebank trains.
SAME_CORPUS = {"floresta-bosque": "bosque"}
BALANCE = ("none", "sqrt", "equal")
# The clean variant leaves out the CC BY-NC-ND corpora: they stay test-only, out-of-domain benchmarks.
VARIANTS = {"full": (), "clean": ("cordial-sin", "cintil")}

# (words, UPOS tags) for one sentence. A tag is None when the token has no single UPOS:
# the word stays in the feature window of its neighbours, and the token is not a training row.
Example = Tuple[List[str], List[Optional[str]]]


_ARTICLES = ("o", "a", "os", "as")
_DEMONSTRATIVES = ("ele", "ela", "eles", "elas", "este", "esta", "estes", "estas", "isto", "esse", "essa",
                   "esses", "essas", "isso", "aquele", "aquela", "aqueles", "aquelas", "aquilo", "outro",
                   "outra", "outros", "outras", "um", "uma", "uns", "umas")
# Syntactic word pairs of UD -> the surface contraction, so "de os" and "dos" give one key.
CONTRACTIONS = {
    **{("de", w): "d" + w for w in _ARTICLES + _DEMONSTRATIVES + ("aqui", "ali", "aí", "onde")},
    **{("em", w): "n" + w for w in _ARTICLES + _DEMONSTRATIVES},
    **{("por", w): "pel" + w for w in _ARTICLES},
    ("a", "o"): "ao", ("a", "os"): "aos", ("a", "a"): "à", ("a", "as"): "às",
    **{("a", w): "à" + w[1:] for w in ("aquele", "aquela", "aqueles", "aquelas", "aquilo")},
}


def sentence_key(words: List[str]) -> str:
    """Lower case, contractions joined, only letters and digits: tokenization does not change the key."""
    words = [w.lower().rstrip("_") for w in words]
    joined, i = [], 0
    while i < len(words):
        pair = CONTRACTIONS.get(tuple(words[i:i + 2]))
        joined.append(pair or words[i])
        i += 2 if pair else 1
    return "".join(ch for ch in "".join(joined) if ch.isalnum())


def sentence_hash(words: List[str]) -> str:
    return hashlib.sha1(sentence_key(words).encode("utf-8")).hexdigest()


BIFONIA = ("bifonia-synth", "bifonia-wild", "bifonia-gold")


def bifonia_split(name: str, sentences: list) -> Dict[str, list]:
    """Split the rows of a bifonia set by (word, sense) group. Equal input gives equal output.

    synth: the rows of `test-*` ids are test, the 10th, 20th, ... row of each group of the rest is dev.
    wild and gold: a group of n rows, ordered by sentence hash, gives the first (2n+5)//10 rows to test,
    the next (n+5)//10 to dev and the rest to train. A group of one row is test, a group of two is test and train.
    """
    groups: Dict[Tuple[str, str], list] = {}
    for s in sentences:
        groups.setdefault(s.group, []).append(s)
    out = {"train": [], "dev": [], "test": []}
    for rows in groups.values():
        if name == "bifonia-synth":
            train = [s for s in rows if not s.sent_id.startswith("test-")]
            out["test"] += [s for s in rows if s.sent_id.startswith("test-")]
            out["dev"] += train[9::DEV_EVERY]
            out["train"] += [s for i, s in enumerate(train) if i % DEV_EVERY != 9]
            continue
        n = len(rows)
        tests = 1 if n == 1 else (2 * n + 5) // 10 or (1 if n == 2 else 0)
        devs = 0 if n < 3 else (n + 5) // 10
        rows = sorted(rows, key=lambda s: sentence_hash([t[0] for t in s.tokens]))
        out["test"] += rows[:tests]
        out["dev"] += rows[tests:tests + devs]
        out["train"] += rows[tests + devs:]
    return out


def bifonia_sentences(ds: Dataset) -> Dict[str, list]:
    """The train, dev and test `Sentence` objects of one bifonia set."""
    return bifonia_split(ds.name, bifonia_rows(ds))


def in_domain(dataset: str, treebanks) -> bool:
    return dataset in treebanks or SAME_CORPUS.get(dataset) in treebanks


def examples(sentences) -> List[Example]:
    return [([t[0] for t in s.tokens], [t[1] if isinstance(t[1], str) else None for t in s.tokens])
            for s in sentences]


def split(name: str, part: str) -> List[Example]:
    """One official file of a UD treebank."""
    return examples(load(replace(DATASETS[name], split=part)))


def slice_every(items: list, every: int) -> Dict[str, list]:
    """index % every == 0 is test (the benchmark rule), every // 2 is dev, the rest is train."""
    out = {"train": [], "dev": [], "test": []}
    for i, item in enumerate(items):
        r = i % every
        out["test" if r == 0 else "dev" if r == every // 2 else "train"].append(item)
    return out


def parts(ds: Dataset) -> Dict[str, List[Example]]:
    """The train, dev and test examples of one dataset."""
    if ds.reader is None:
        out = {part: split(ds.name, part) for part in UD_PARTS[ds.name]}
        if "train" in out and "dev" not in out:
            carved = slice_every(out["train"], DEV_EVERY)
            out["train"], out["dev"] = carved["train"] + carved["test"], carved["dev"]
        return {"train": [], "dev": [], **out}
    if ds.name in BIFONIA:
        return {part: examples(rows) for part, rows in bifonia_sentences(ds).items()}
    if ds.every == 1 or ds.access:
        return {"train": [], "dev": [], "test": examples(load(ds))}
    return slice_every(examples(ds.reader(ds)), ds.every)


def trainable() -> List[str]:
    """Datasets with a train part: the default sources."""
    return [name for name, ds in DATASETS.items()
            if name not in SAME_CORPUS and not ds.access
            and (ds.reader is None and "train" in UD_PARTS.get(name, ()) or ds.every > 1)]


def token_counts(exs: List[Example]) -> Tuple[int, int]:
    """(tokens with a UPOS, tokens without one)."""
    tagged = sum(t is not None for _, tags in exs for t in tags)
    return tagged, sum(len(tags) for _, tags in exs) - tagged


@dataclass
class Data:
    sources: List[str]
    train: Dict[str, List[Example]] = field(default_factory=dict)
    dev: Dict[str, List[Example]] = field(default_factory=dict)
    test: Dict[str, List[Example]] = field(default_factory=dict)
    rows: Dict[str, dict] = field(default_factory=dict)
    skipped: Dict[str, str] = field(default_factory=dict)


def guard(data: Dict[str, Dict[str, List[Example]]], sources: List[str], seed: int = SEED,
          max_sentences: Optional[int] = None) -> Data:
    """Apply the leak guard and the dedup to the parts of every dataset, keep train and dev of `sources`."""
    # An empty key (a sentence of punctuation only) says nothing about a leak.
    banned: Set[str] = {sentence_key(w) for name, p in data.items() for w, _ in p["test"]
                        if SAME_CORPUS.get(name) not in sources} - {""}
    dev_keys: Set[str] = set()
    dev_leaks = {}
    out = Data(sources=[s for s in sources if s in data])
    for name in out.sources:
        dev = [ex for ex in data[name]["dev"] if sentence_key(ex[0]) not in banned]
        dev_leaks[name] = len(data[name]["dev"]) - len(dev)
        out.dev[name] = dev[:max_sentences]
        dev_keys |= {sentence_key(w) for w, _ in out.dev[name]}
    seen = set(dev_keys)
    for name in out.sources:
        kept, leaks, dups = [], 0, 0
        for ex in data[name]["train"]:
            key = sentence_key(ex[0])
            if key in banned:
                leaks += 1
            elif key in seen:
                dups += 1
            else:
                seen.add(key)
                kept.append(ex)
        random.Random(seed).shuffle(kept)
        out.train[name] = kept[:max_sentences]
        out.rows[name] = {"train_in": len(data[name]["train"]), "dropped_leak": leaks, "dropped_dup": dups,
                          "dev_dropped_leak": dev_leaks[name]}
    for name, p in data.items():
        out.test[name] = p["test"][:max_sentences]
    for name in data:
        row = out.rows.setdefault(name, {"train_in": len(data[name]["train"]), "dropped_leak": 0,
                                         "dropped_dup": 0, "dev_dropped_leak": 0})
        for part in ("train", "dev", "test"):
            exs = getattr(out, part).get(name, [])
            row[f"{part}_sentences"] = len(exs)
            row[f"{part}_tokens"], row[f"{part}_no_upos"] = token_counts(exs)
    assert not any(sentence_key(w) in banned for p in (out.train, out.dev) for exs in p.values() for w, _ in exs)
    return out


def build(sources=None, seed: int = SEED, max_sentences: Optional[int] = None) -> Data:
    """Load every readable dataset, then `guard`. `sources` defaults to `trainable()`."""
    sources = list(sources or trainable())
    data, skipped = {}, {}
    for name, ds in DATASETS.items():
        if ds.missing():
            skipped[name] = ds.missing().split(". ")[0]
            continue
        data[name] = parts(ds)
    out = guard(data, sources, seed, max_sentences)
    out.skipped = skipped
    return out


def weights(tokens: Dict[str, int], mode: str) -> Dict[str, float]:
    """Weight of one token of each dataset; the weighted token count equals the plain one.

    sqrt gives each dataset a mass in proportion to the square root of its size; equal gives each the same mass.
    """
    raw = {name: {"none": 1.0, "sqrt": n ** -0.5, "equal": 1.0 / n}[mode] for name, n in tokens.items() if n}
    scale = sum(tokens[name] for name in raw) / sum(tokens[name] * w for name, w in raw.items())
    return {name: w * scale for name, w in raw.items()}


def restricted(names) -> List[str]:
    """The datasets whose terms are non-commercial or leave commercial use unverified."""
    return sorted(n for n in names if "nc" in DATASETS[n].license.lower().replace("-", " ").split()
                  or "commercial" in DATASETS[n].license.lower())


def table(data: Data) -> str:
    head = ("| Dataset | Train sent. | Train tok. | Dev sent. | Dev tok. | Test sent. | Test tok. "
            "| No UPOS (train) | Leak drops | Dup drops |")
    lines = [head, "| :--- |" + " ---: |" * 9]
    for name, r in data.rows.items():
        lines.append(f"| {name} | {r['train_sentences']} | {r['train_tokens']} | {r['dev_sentences']} | {r['dev_tokens']} "
                     f"| {r['test_sentences']} | {r['test_tokens']} | {r['train_no_upos']} "
                     f"| {r['dropped_leak'] + r['dev_dropped_leak']} | {r['dropped_dup']} |")
    return "\n".join(lines)


def add_args(parser):
    parser.add_argument("--sources", nargs="+", choices=list(DATASETS), help="datasets to train on (default: all with a train part)")
    parser.add_argument("--exclude", nargs="+", default=[], choices=list(DATASETS), help="datasets to leave out of training")
    parser.add_argument("--variant", choices=list(VARIANTS), default="clean",
                        help="clean leaves out the CC BY-NC-ND corpora; full trains on every source")
    parser.add_argument("--balance", choices=BALANCE, default="sqrt", help="per-dataset sample weights")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-sentences", type=int, help="cut each part of each dataset to N sentences, for a smoke test")


def chosen(args) -> List[str]:
    return [s for s in (args.sources or trainable()) if s not in args.exclude + list(VARIANTS[args.variant])]


def main():
    parser = argparse.ArgumentParser()
    add_args(parser)
    args = parser.parse_args()
    data = build(chosen(args), args.seed, args.max_sentences)
    print(f"UD release {UD_RELEASE}; variant {args.variant}; sources {data.sources}")
    for name, why in data.skipped.items():
        print(f"skipped {name}: {why}")
    print(table(data))
    tokens = {name: data.rows[name]["train_tokens"] for name in data.sources}
    print(f"weights ({args.balance}):", {k: round(v, 3) for k, v in weights(tokens, args.balance).items()})


if __name__ == "__main__":
    main()
