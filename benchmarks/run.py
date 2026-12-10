"""Score every engine on every dataset and write benchmarks/results/<dataset>.json.

    python -m benchmarks.run [--dataset gsd ...] [--engine rules ...] [--model <dir>]

The `onnx` engine runs only with `--model`, a model directory (docs/onnx.md). A dataset
whose train split, or whose corpus, is in the `trained_on` treebanks of the model is
marked in-domain.

Each engine runs in its own process, because "bare" engines run with the optional
packages blocked. Input to every engine is the gold syntactic words joined by one space
(a contraction such as "do" is the two words "de o"), and every engine is scored on
the same gold tokens through `align`.

Each UD treebank is also scored on its raw text (the `# text` line): the engine tokenises it, and
a gold token is a surface token ("do"), with the UPOS of its first syntactic word for a multiword
token. This is `surface_accuracy` in the result file. It shows a mismatch between the tokens of
training and the tokens of the engine, which the syntactic-word input above hides.

An engine that reads UD FEATS (the `rules` engine with tugamorph installed) is also scored on
FEATS. An engine that reads none gets null, never 0.
"""
import argparse
import importlib.metadata
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from benchmarks.datasets import DATASETS, UD_RELEASE, load, load_surface
from train.data import in_domain

RESULTS = Path(__file__).parent / "results"
OPTIONAL = ("tugamorph", "tugalex")
FEATURES = ("Mood", "Tense", "VerbForm", "Person", "Number", "Gender")
VERBAL_UPOS = {"VERB", "AUX"}

# engine name -> (TugaTagger engine, optional packages blocked)
ENGINES = {
    "dummy": ("dummy", OPTIONAL),
    "dummy+tugamorph": ("dummy", ("tugalex",)),
    "lexicon": ("lexicon", ()),
    "brill": ("brill", ()),
    "rules": ("rules", OPTIONAL),
    "rules+tugamorph": ("rules", ("tugalex",)),
    "rules+lexicon": ("rules", ("tugamorph",)),
    "rules+tugamorph+lexicon": ("rules", ()),
    "spacy": ("spacy", ()),
    "stanza": ("stanza", ()),
    "onnx": ("onnx", ()),
}

# engine -> (model, trained_on): the treebanks whose train split the pretrained model saw. Sources are in docs/benchmarks.md.
PRETRAINED = {
    "spacy": ("pt_core_news_lg", ["bosque"]),
    "stanza": ("pt", ["bosque"]),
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


def tag(tagger, text):
    """(form, (UPOS, FEATS)) per engine token. FEATS is None for an engine that reads none."""
    if tagger.engine == "rules":
        return [(span.text, (span.upos, span.feats)) for span in tagger.analyze(text)]
    return [(form, (upos, None)) for form, upos in tagger.tag(text)]


def feats_stats(stats, gold_upos, gold_feats, pred):
    """Add one token to `stats`. `pred` is None for an unaligned token, else (UPOS, FEATS or None)."""
    upos, feats = pred if pred else (None, None)
    pred_feats = feats or {}
    stats["seen"] += feats is not None
    gold_verb = bool(VERBAL_UPOS & set([gold_upos] if isinstance(gold_upos, str) else gold_upos))
    if gold_verb:
        stats["verb"] += 1
        stats["verb_feats"] += bool(gold_feats)
    stats["all"] += 1
    stats["alltags"] += accepts(gold_upos, upos) and pred_feats == gold_feats
    if gold_feats:
        stats["full_tokens"] += 1
        stats["full"] += pred_feats == gold_feats
    gold_core = {k: v for k, v in gold_feats.items() if k in FEATURES}
    if gold_core:
        stats["core_tokens"] += 1
        stats["core"] += {k: v for k, v in pred_feats.items() if k in FEATURES} == gold_core
    for name in FEATURES:
        if name in gold_feats:
            stats[f"n:{name}"] += 1
            stats[f"c:{name}"] += pred_feats.get(name) == gold_feats[name]
            if gold_verb:
                stats[f"vn:{name}"] += 1
                stats[f"vc:{name}"] += pred_feats.get(name) == gold_feats[name]
            stats[f"g:{name}={gold_feats[name]}"] += 1
        if name in pred_feats:
            stats[f"p:{name}={pred_feats[name]}"] += 1
            stats[f"t:{name}={pred_feats[name]}"] += gold_feats.get(name) == pred_feats[name]


# One tag counts for both: the datasets label a proper noun or an auxiliary by the reading of the homograph.
HOMOGRAPH_TAG = {"PROPN": "NOUN", "AUX": "VERB"}


def homograph_hit(upos, pos):
    """True when the tag of the homograph is in `pos` (`A|B` accepts both), with NOUN = PROPN and VERB = AUX."""
    fold = lambda tag: HOMOGRAPH_TAG.get(tag, tag)
    return fold(upos) in {fold(p) for p in pos.split("|")}


def score(tagger, sentences, variety_of):
    """Return {variety or "all": [sentences, scored tokens, correct, unaligned, excluded, excluded by tag, open by tag, FEATS counts, UPOS counts, homograph counts]}.

    A gold token with no UPOS (a tag the tagset documentation does not cover) is excluded.
    "open by tag" counts the scored tokens whose gold UPOS is a list of accepted values.
    "homograph counts" holds, for the bifonia rows, "rows" and "hit" (all rows), "first_*" (the homograph is the first word) and
    "other_*", and "unaligned" (counted as a miss). "UPOS counts" holds "n:<UPOS>" (scored tokens) and "c:<UPOS>" (correct). A token with a list of accepted values
    counts under the predicted UPOS when it is accepted, else under the first listed value.
    """
    totals = {}
    for sent in sentences:
        forms = [t[0] for t in sent.tokens]
        tags = align(forms, tag(tagger, " ".join(forms)))
        keys = ["all"] + ([variety_of(sent.sent_id)] if variety_of else [])
        scored = [(pred, gold) for pred, gold in zip(tags, sent.tokens) if gold[1] is not None]
        native = sent.tags or ("",) * len(forms)
        excluded = Counter(n for n, gold in zip(native, sent.tokens) if gold[1] is None)
        lenient = Counter(n for n, gold in zip(native, sent.tokens) if isinstance(gold[1], list))
        for key in keys:
            row = totals.setdefault(key, [0, 0, 0, 0, 0, Counter(), Counter(), Counter(), Counter(), Counter()])
            row[5].update(excluded)
            row[6].update(lenient)
            row[0] += 1
            row[1] += len(scored)
            row[2] += sum(accepts(gold[1], pred and pred[0]) for pred, gold in scored)
            row[3] += sum(pred is None for pred, _ in scored)
            row[4] += len(forms) - len(scored)
            if sent.homograph >= 0:
                pred = tags[sent.homograph]
                where = "first" if sent.homograph == 0 else "other"
                hit = pred is not None and homograph_hit(pred[0], sent.pos)
                row[9].update({"rows": 1, "hit": hit, f"{where}_rows": 1, f"{where}_hit": hit, "unaligned": pred is None})
            for pred, gold in scored:
                feats_stats(row[7], gold[1], gold[2], pred)
                hit = accepts(gold[1], pred and pred[0])
                upos = pred[0] if hit else gold[1][0] if isinstance(gold[1], list) else gold[1]
                row[8][f"n:{upos}"] += 1
                row[8][f"c:{upos}"] += hit
    return totals


def score_surface(tagger, sentences):
    """[surface tokens, correct, unaligned] for the raw text of each sentence.

    The text is the "# text" line, so the engine tokenises it and splits contractions itself. A
    gold token is a surface token ("do"); a multiword token has the UPOS of its first word.
    """
    total = correct = unaligned = 0
    for sent in sentences:
        gold = [(form, upos) for form, upos in sent.tokens if upos != "_"]
        tags = align([form for form, _ in gold], tag(tagger, sent.text))
        total += len(gold)
        correct += sum(pred is not None and pred[0] == upos for pred, (_, upos) in zip(tags, gold))
        unaligned += sum(pred is None for pred in tags)
    return [total, correct, unaligned]


def worker(engine, names, model=None):
    """Print the scores of one engine on the named datasets as JSON."""
    kind, blocked = ENGINES[engine]
    for module in blocked:
        sys.modules[module] = None  # makes `import module` raise ImportError
    from tugatagger import TugaTagger

    tagger = TugaTagger(engine=kind, model=model)
    result = {}
    for name in names:
        ds = DATASETS[name]
        result[name] = score(tagger, load(ds), ds.variety_of)
        surface = load_surface(ds)
        if surface:
            result[f"surface:{name}"] = score_surface(tagger, surface)
    print(json.dumps(result))


def feats_result(stats):
    """The FEATS scores of one engine, or None when the engine reads no FEATS or the gold has none."""
    stats = Counter(stats)  # the worker sends it as JSON
    if not stats["seen"] or not stats["full_tokens"]:
        return None

    def share(correct, tokens):
        return {"tokens": tokens, "correct": correct, "accuracy": round(100 * correct / tokens, 2) if tokens else None}

    values = sorted({k[2:] for k in stats if k[:2] in ("g:", "p:")})
    return {
        "full": share(stats["full"], stats["full_tokens"]),
        "core": share(stats["core"], stats["core_tokens"]),
        "alltags": share(stats["alltags"], stats["all"]),
        "features": {f: share(stats[f"c:{f}"], stats[f"n:{f}"]) for f in FEATURES},
        "verb_features": {f: share(stats[f"vc:{f}"], stats[f"vn:{f}"]) for f in FEATURES},
        "values": {v: {"gold": stats[f"g:{v}"], "predicted": stats[f"p:{v}"], "correct": stats[f"t:{v}"]}
                   for v in values}}


def homograph_result(counts):
    """The homograph score of an engine, or None for a dataset with no homograph rows."""
    counts = Counter(counts)
    if not counts["rows"]:
        return None
    pct = lambda hit, rows: round(100 * hit / rows, 2) if rows else None
    return {"rows": counts["rows"], "accuracy": pct(counts["hit"], counts["rows"]),
            "first_rows": counts["first_rows"], "first_accuracy": pct(counts["first_hit"], counts["first_rows"]),
            "other_rows": counts["other_rows"], "other_accuracy": pct(counts["other_hit"], counts["other_rows"]),
            "unaligned_rows": counts["unaligned"]}


def per_tag(counts):
    """{UPOS: {"tokens", "correct"}} from the "n:" and "c:" counts of `score`."""
    counts = Counter(counts)
    return {k[2:]: {"tokens": n, "correct": counts[f"c:{k[2:]}"]} for k, n in sorted(counts.items()) if k[:2] == "n:"}


def feats_gold(stats):
    """What the gold gives: tokens with any FEATS, and how many verbs and auxiliaries carry FEATS."""
    stats = Counter(stats)
    return {"tokens_with_feats": stats["full_tokens"], "tokens_with_core_feats": stats["core_tokens"],
            "verb_tokens": stats["verb"], "verb_tokens_with_feats": stats["verb_feats"],
            "by_feature": {f: stats[f"n:{f}"] for f in FEATURES}}


def versions():
    out = {}
    for pkg in ("tugatagger", "tugalex", "tugamorph", "brill-postagger"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def write_unavailable(name):
    ds = DATASETS[name]
    result = {"dataset": name, "status": "data not available", "corpus_status": ds.status, "reason": ds.missing(),
              "access": ds.access, "env_var": ds.env_var if ds.access else "", "format_gap": ds.gap,
              "license": ds.license, "variety": ds.variety, "variety_evidence": ds.variety_evidence}
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{name}: data not available")


def trained_treebanks(trained_on):
    """The treebanks of every training stage of a model: its `treebanks` and those of each `init` stage."""
    names = list(trained_on["treebanks"])
    if "init" in trained_on:
        names += trained_treebanks(trained_on["init"])
    return list(dict.fromkeys(names))


def model_info(model):
    """The model directory and every treebank it trained on, from tagger.json."""
    config = json.loads((Path(model) / "tagger.json").read_text(encoding="utf-8"))
    return {"model": Path(model).name, "trained_on": trained_treebanks(config["trained_on"])}


def onnx_label(model):
    """The engine column of an ONNX model: one column for each model directory."""
    return f"onnx:{Path(model).name}"


def write(name, scores, model=None, surface=None):
    ds = DATASETS[name]
    result = {
        "dataset": name,
        "treebank": ds.treebank,
        "release": UD_RELEASE if not ds.reader else "; ".join(u.rsplit("/", 1)[1] for u in ds.urls) or f"local copy from {ds.env_var}",
        "split": ds.split,
        "license": ds.license,
        "variety": ds.variety,
        "variety_evidence": ds.variety_evidence,
        "words": "syntactic words (multiword tokens split)" if not ds.reader else
                 f"the words of the corpus, tags converted from {ds.tagset} by tugatagger.tagsets" if ds.tagset else
                 "the words of the corpus",
        "versions": versions(),
    }
    first = next(iter(scores.values()))
    result["sentences"], result["tokens"] = first["all"][:2]
    if ds.reader:
        result["excluded_tokens"] = first["all"][4]
        result["excluded_by_tag"] = dict(sorted(first["all"][5].items(), key=lambda kv: (-kv[1], kv[0])))
        result["open_class_by_tag"] = dict(sorted(first["all"][6].items(), key=lambda kv: (-kv[1], kv[0])))
    path = RESULTS / f"{name}.json"
    previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    result["engines"] = dict(previous.get("engines", {}))
    result["engines"].update({
        engine: {"accuracy": round(100 * s["all"][2] / s["all"][1], 2),
                 "unaligned_tokens": s["all"][3],
                 "feats": feats_result(s["all"][7]),
                 "per_tag": per_tag(s["all"][8])}
        for engine, s in scores.items()})
    for engine, s in scores.items():
        if homograph_result(s["all"][9]):
            result["engines"][engine]["homograph"] = homograph_result(s["all"][9])
    for engine, (tokens, correct, unaligned) in (surface or {}).items():
        result["engines"][engine].update(surface_tokens=tokens, surface_accuracy=round(100 * correct / tokens, 2),
                                         surface_unaligned_tokens=unaligned)
    for engine, (model_name, trained_on) in PRETRAINED.items():
        if engine in scores:
            result["engines"][engine].update(model=model_name, trained_on=trained_on, in_domain=in_domain(name, trained_on))
    if model and onnx_label(model) in scores:
        info = model_info(model)
        result["engines"][onnx_label(model)].update(info, in_domain=in_domain(name, info["trained_on"]))
    result["feats_gold"] = feats_gold(first["all"][7])
    if ds.variety_of:
        result["by_variety"] = {
            v: {"sentences": first[v][0], "tokens": first[v][1],
                "engines": {engine: round(100 * s[v][2] / s[v][1], 2)
                            for engine, s in scores.items()}}
            for v in sorted(k for k in first if k != "all")}
        for v, row in result["by_variety"].items():
            kept = previous.get("by_variety", {}).get(v, {}).get("engines", {})
            row["engines"] = {**kept, **row["engines"]}
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{name}: {result['tokens']} tokens -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--engine", nargs="*", choices=list(ENGINES), help="default: every engine; onnx only with --model")
    parser.add_argument("--worker")
    parser.add_argument("--model", help="model directory for the onnx engine")
    args = parser.parse_args()
    if args.engine is None:
        args.engine = [e for e in ENGINES if e != "onnx" or args.model]
    if "onnx" in args.engine and not args.model:
        parser.error("the onnx engine needs --model")
    available = [n for n in args.dataset if not DATASETS[n].missing()]
    if args.worker:
        return worker(args.worker, available, args.model)
    per_engine = {}
    for engine in args.engine:
        proc = subprocess.run(
            [sys.executable, "-m", "benchmarks.run", "--worker", engine, "--dataset", *available,
             *(["--model", args.model] if args.model else [])],
            capture_output=True, text=True)
        if proc.returncode:
            sys.exit(f"worker {engine} failed with exit code {proc.returncode}:\n{proc.stderr}")
        per_engine[onnx_label(args.model) if engine == "onnx" else engine] = json.loads(proc.stdout.splitlines()[-1])
    for name in args.dataset:
        if DATASETS[name].missing():
            write_unavailable(name)
        else:
            write(name, {engine: runs[name] for engine, runs in per_engine.items()}, args.model,
                  {engine: runs[f"surface:{name}"] for engine, runs in per_engine.items() if f"surface:{name}" in runs})
    print(f"{len(args.dataset)} datasets in, {len(available)} scored x {len(args.engine)} engines, "
          f"{len(args.dataset) - len(available)} not available")


if __name__ == "__main__":
    main()
