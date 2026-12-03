"""Score every engine on every dataset and write benchmarks/results/<dataset>.json.

    python -m benchmarks.run [--dataset gsd ...] [--engine rules ...]

Each engine runs in its own process, because "bare" engines run with the optional
packages blocked. Input to every engine is the gold syntactic words joined by one space
(a contraction such as "do" is the two words "de o"), and every engine is scored on
the same gold tokens through `align`.
"""
import argparse
import importlib.metadata
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from benchmarks.datasets import DATASETS, UD_RELEASE, load

RESULTS = Path(__file__).parent / "results"
OPTIONAL = ("tugamorph", "tugalex")

# engine name -> (TugaTagger engine, optional packages blocked)
ENGINES = {
    "dummy": ("dummy", OPTIONAL),
    "dummy+tugamorph": ("dummy", ("tugalex",)),
    "lexicon": ("lexicon", ()),
    "brill": ("brill", ()),
    "rules": ("rules", OPTIONAL),
    "rules+extras": ("rules", ()),
}


def align(gold_forms, predicted):
    """Return the predicted tag of each gold token, or None when the engine split it differently.

    Both token lists are laid over the same text with spaces removed. A gold token takes the
    tag of the engine token that starts at the same character, and counts as aligned only
    when that engine token ends at the same character.
    """
    pred_at, pos = {}, 0
    for form, tag in predicted:
        pred_at[pos] = (pos + len(form), tag)
        pos += len(form)
    out, pos = [], 0
    for form in gold_forms:
        end_tag = pred_at.get(pos)
        out.append(end_tag[1] if end_tag and end_tag[0] == pos + len(form) else None)
        pos += len(form)
    if pos != sum(len(form) for form, _ in predicted):
        return [None] * len(gold_forms)
    return out


def accepts(gold_upos, tag):
    return tag == gold_upos or (isinstance(gold_upos, list) and tag in gold_upos)


def score(tagger, sentences, variety_of):
    """Return {variety or "all": [sentences, scored tokens, correct, unaligned, excluded, excluded by tag, open by tag]}.

    A gold token with no UPOS (a tag the tagset documentation does not cover) is excluded.
    "open by tag" counts the scored tokens whose gold UPOS is a list of accepted values.
    """
    totals = {}
    for sent in sentences:
        forms = [t[0] for t in sent.tokens]
        tags = align(forms, tagger.tag(" ".join(forms)))
        keys = ["all"] + ([variety_of(sent.sent_id)] if variety_of else [])
        scored = [(tag, gold[1]) for tag, gold in zip(tags, sent.tokens) if gold[1] is not None]
        native = sent.tags or ("",) * len(forms)
        excluded = Counter(n for n, gold in zip(native, sent.tokens) if gold[1] is None)
        lenient = Counter(n for n, gold in zip(native, sent.tokens) if isinstance(gold[1], list))
        for key in keys:
            row = totals.setdefault(key, [0, 0, 0, 0, 0, Counter(), Counter()])
            row[5].update(excluded)
            row[6].update(lenient)
            row[0] += 1
            row[1] += len(scored)
            row[2] += sum(accepts(gold, tag) for tag, gold in scored)
            row[3] += sum(tag is None for tag, _ in scored)
            row[4] += len(forms) - len(scored)
    return totals


def worker(engine, names):
    """Print the scores of one engine on the named datasets as JSON."""
    kind, blocked = ENGINES[engine]
    for module in blocked:
        sys.modules[module] = None  # makes `import module` raise ImportError
    from tugatagger import TugaTagger

    tagger = TugaTagger(engine=kind)
    result = {}
    for name in names:
        ds = DATASETS[name]
        result[name] = score(tagger, load(ds), ds.variety_of)
    print(json.dumps(result))


def versions():
    out = {}
    for pkg in ("tugatagger", "tugalex", "tugamorph", "brill-postagger"):
        out[pkg] = importlib.metadata.version(pkg)
    return out


def write_unavailable(name):
    ds = DATASETS[name]
    result = {"dataset": name, "status": "data not available", "reason": ds.unavailable,
              "license": ds.license, "variety": ds.variety, "variety_evidence": ds.variety_evidence}
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{name}: data not available")


def write(name, scores):
    ds = DATASETS[name]
    result = {
        "dataset": name,
        "treebank": ds.treebank,
        "release": UD_RELEASE if not ds.reader else "; ".join(u.rsplit("/", 1)[1] for u in ds.urls),
        "split": ds.split,
        "license": ds.license,
        "variety": ds.variety,
        "variety_evidence": ds.variety_evidence,
        "words": "syntactic words (multiword tokens split)" if not ds.reader else
                 f"the words of the corpus, tags converted from {ds.tagset} by tugatagger.tagsets",
        "versions": versions(),
    }
    first = next(iter(scores.values()))
    result["sentences"], result["tokens"] = first["all"][:2]
    if ds.reader:
        result["excluded_tokens"] = first["all"][4]
        result["excluded_by_tag"] = dict(sorted(first["all"][5].items(), key=lambda kv: (-kv[1], kv[0])))
        result["open_class_by_tag"] = dict(sorted(first["all"][6].items(), key=lambda kv: (-kv[1], kv[0])))
    result["engines"] = {
        engine: {"accuracy": round(100 * s["all"][2] / s["all"][1], 2),
                 "unaligned_tokens": s["all"][3]}
        for engine, s in scores.items()}
    if ds.variety_of:
        result["by_variety"] = {
            v: {"sentences": first[v][0], "tokens": first[v][1],
                "engines": {engine: round(100 * s[v][2] / s[v][1], 2)
                            for engine, s in scores.items()}}
            for v in sorted(k for k in first if k != "all")}
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{name}: {result['tokens']} tokens -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--engine", nargs="*", default=list(ENGINES), choices=list(ENGINES))
    parser.add_argument("--worker")
    args = parser.parse_args()
    available = [n for n in args.dataset if not DATASETS[n].unavailable]
    if args.worker:
        return worker(args.worker, available)
    per_engine = {}
    for engine in args.engine:
        proc = subprocess.run(
            [sys.executable, "-m", "benchmarks.run", "--worker", engine, "--dataset", *available],
            capture_output=True, text=True, check=True)
        per_engine[engine] = json.loads(proc.stdout.splitlines()[-1])
    for name in args.dataset:
        if DATASETS[name].unavailable:
            write_unavailable(name)
        else:
            write(name, {engine: per_engine[engine][name] for engine in args.engine})
    print(f"{len(available)} datasets x {len(args.engine)} engines scored, "
          f"{len(args.dataset) - len(available)} not available")


if __name__ == "__main__":
    main()
