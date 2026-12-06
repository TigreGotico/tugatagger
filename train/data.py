"""Training data: UD train and dev splits, with every benchmark test sentence removed.

    python -m train.data [--treebank bosque gsd ...]

The UD files come from `benchmarks.datasets` at its pinned release. A training sentence
whose word sequence is also in any dataset that `benchmarks/run.py` scores is dropped,
and an assertion checks that no such sentence is left.
"""
import argparse
import hashlib
import random
from dataclasses import replace
from typing import Dict, List, Set, Tuple

from benchmarks.datasets import DATASETS, UD_RELEASE, load

SEED = 13
TRAIN_TREEBANKS = ("bosque", "gsd", "porttinari", "petrogold")
# Benchmark sets that hold a whole training treebank, train split included. They are
# scored as in-domain and are not part of the overlap check.
SAME_CORPUS = {"floresta-bosque": "bosque"}

# (words, UPOS tags) for one sentence
Example = Tuple[List[str], List[str]]


_ARTICLES = ("o", "a", "os", "as")
_DEMONSTRATIVES = ("ele", "ela", "eles", "elas", "este", "esta", "estes", "estas", "isto", "esse", "essa",
                   "esses", "essas", "isso", "aquele", "aquela", "aqueles", "aquelas", "aquilo", "outro",
                   "outra", "outros", "outras", "um", "uma", "uns", "umas")
# Syntactic word pairs of UD -> the surface contraction, so "de os" and "dos" give one key.
CONTRACTIONS = {
    **{("de", w): "d" + w for w in _ARTICLES + _DEMONSTRATIVES + ("aqui", "ali", "aí", "onde")},
    **{("em", w): "n" + w for w in _ARTICLES + _DEMONSTRATIVES},
    **{("por", w): "pel" + w[1:] for w in _ARTICLES},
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


def split(name: str, part: str) -> List[Example]:
    """The sentences of one UD split. A token with no single gold UPOS is skipped with its sentence."""
    out = []
    for sent in load(replace(DATASETS[name], split=part)):
        if all(isinstance(t[1], str) for t in sent.tokens):
            out.append(([t[0] for t in sent.tokens], [t[1] for t in sent.tokens]))
    return out


def benchmark_hashes() -> Dict[str, Set[str]]:
    """Sentence hashes of every dataset that benchmarks/run.py can score now."""
    out = {}
    for name, ds in DATASETS.items():
        if ds.missing():
            continue
        out[name] = {sentence_hash([t[0] for t in s.tokens]) for s in load(ds)}
    return out


def in_domain(dataset: str, treebanks) -> bool:
    return dataset in treebanks or SAME_CORPUS.get(dataset) in treebanks


def build(treebanks=("bosque",), seed: int = SEED):
    """Return (train, dev, report). Dev is the dev split of the first treebank."""
    train = [ex for name in treebanks for ex in split(name, "train")]
    dev = split(treebanks[0], "dev")
    bench = benchmark_hashes()
    same = {name: bench.pop(name) for name in list(bench) if SAME_CORPUS.get(name) in treebanks}
    banned = set().union(*bench.values())
    kept = [ex for ex in train if sentence_hash(ex[0]) not in banned]
    overlap = {name: sum(sentence_hash(ex[0]) in hashes for ex in train) for name, hashes in bench.items()}
    assert not any(sentence_hash(ex[0]) in banned for ex in kept)
    random.Random(seed).shuffle(kept)
    report = {"ud_release": UD_RELEASE, "treebanks": list(treebanks), "seed": seed,
              "train_in": len(train), "train_out": len(kept), "dev": len(dev),
              "benchmark_datasets_checked": sorted(bench), "dropped_by_dataset": {k: v for k, v in overlap.items() if v},
              "same_corpus_not_checked": {k: sum(sentence_hash(ex[0]) in h for ex in train) for k, h in same.items()}}
    return kept, dev, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--treebank", nargs="+", default=["bosque"], choices=TRAIN_TREEBANKS)
    args = parser.parse_args()
    _, _, report = build(tuple(args.treebank))
    for key, value in report.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
