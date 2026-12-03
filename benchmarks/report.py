"""Build docs/benchmarks.md and the figure data from benchmarks/results/*.json.

    python -m benchmarks.report

Every number on the page comes from the result files. `docs/img/plot_benchmarks.py`
draws the figure from `figure_data`.
"""
import json
import re
from pathlib import Path

from benchmarks.datasets import DATASETS

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
PAGE = ROOT / "docs" / "benchmarks.md"
FIGURE = "docs/img/benchmarks"
FIGURE_FEATS = "docs/img/benchmarks-feats"
FEATURES = ("Mood", "Tense", "VerbForm", "Person", "Number", "Gender")
METRICS = {"full": "FEATS exact match", "core": "Exact match on the six features", "alltags": "AllTags (UPOS and FEATS)"}


def read_results():
    return [json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
            for name in DATASETS if (RESULTS / f"{name}.json").exists()]


def scored(results):
    return [r for r in results if "engines" in r]


def rows(results):
    """One row per dataset, and one per variety for a dataset that has sentence-level varieties."""
    out = []
    for r in scored(results):
        out.append((r["dataset"], r["variety"], r["tokens"],
                    {e: v["accuracy"] for e, v in r["engines"].items()}))
        for variety, v in r.get("by_variety", {}).items():
            out.append((f"{r['dataset']} {variety}", variety, v["tokens"], v["engines"]))
    return out


def figure_data(results):
    table = rows(results)
    engines = list(scored(results)[0]["engines"])
    return {"engines": engines,
            "datasets": [name for name, _, _, _ in table],
            "accuracy": {name: [acc[e] for e in engines] for name, _, _, acc in table}}


def feats_results(results):
    """The scored datasets whose gold has FEATS."""
    return [r for r in scored(results) if r["feats_gold"]["tokens_with_feats"]]


def feats_engines(results):
    """The engines that read FEATS on at least one dataset."""
    return [e for e in scored(results)[0]["engines"]
            if any(r["engines"][e]["feats"] for r in feats_results(results))]


def feats_figure_data(results):
    engines = feats_engines(results)
    data = feats_results(results)
    return {"engines": engines, "features": list(FEATURES),
            "datasets": [r["dataset"] for r in data],
            **{metric: {r["dataset"]: [r["engines"][e]["feats"][metric]["accuracy"] if r["engines"][e]["feats"] else None
                                       for e in engines] for r in data} for metric in METRICS},
            "by_feature": {r["dataset"]: {e: [r["engines"][e]["feats"]["features"][f]["accuracy"] if r["engines"][e]["feats"] else None
                                              for f in FEATURES] for e in engines} for r in data}}


def cell(value):
    return "–" if value is None else f"{value:.2f}"


def feats_tables(results):
    engines = list(scored(results)[0]["engines"])
    data = feats_results(results)
    blocks = []
    for metric, title in METRICS.items():
        lines = [f"| {title} | " + " | ".join(engines) + " |", "|" + " :--- |" + " ---: |" * len(engines)]
        for r in data:
            cells = " | ".join(cell(r["engines"][e]["feats"][metric]["accuracy"] if r["engines"][e]["feats"] else None)
                               for e in engines)
            lines.append(f"| {r['dataset']} | {cells} |")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def feature_table(results):
    lines = ["| Dataset | Engine | " + " | ".join(FEATURES) + " |", "|" + " :--- |" * 2 + " ---: |" * len(FEATURES)]
    for r in feats_results(results):
        for e in feats_engines(results):
            feats = r["engines"][e]["feats"]
            cells = " | ".join("–" if not feats or not feats["features"][f]["tokens"]
                               else f"{feats['features'][f]['accuracy']:.2f} ({feats['features'][f]['tokens']})"
                               for f in FEATURES)
            lines.append(f"| {r['dataset']} | {e} | {cells} |")
    return "\n".join(lines)


def coverage_table(results):
    lines = ["| Dataset | Tokens | With FEATS | Verbs and auxiliaries | With FEATS | " + " | ".join(FEATURES) + " |",
             "|" + " :--- |" + " ---: |" * (4 + len(FEATURES))]
    for r in scored(results):
        g = r["feats_gold"]
        verbs = f"{g['verb_tokens_with_feats']} ({100 * g['verb_tokens_with_feats'] / g['verb_tokens']:.1f}%)" if g["verb_tokens"] else "0"
        lines.append(f"| {r['dataset']} | {r['tokens']} | {g['tokens_with_feats']} | {g['verb_tokens']} | {verbs} | "
                     + " | ".join(str(g["by_feature"][f]) for f in FEATURES) + " |")
    return "\n".join(lines)


def never_emitted(results):
    """For each engine that reads FEATS, the gold values it never predicts on any dataset."""
    lines = []
    for e in feats_engines(results):
        gold, predicted = {}, set()
        for r in feats_results(results):
            feats = r["engines"][e]["feats"]
            for value, n in (feats["values"] if feats else {}).items():
                gold[value] = gold.get(value, 0) + n["gold"]
                if n["predicted"]:
                    predicted.add(value)
        missing = sorted(((v, n) for v, n in gold.items() if n and v not in predicted), key=lambda kv: (-kv[1], kv[0]))
        lines.append(f"- {e}: " + (", ".join(f"{v} ({n} gold tokens)" for v, n in missing) or "none") + ".")
    return "\n".join(lines)


def tag_classes(counts, top=8):
    """Group the tags that join words (P+D-F, VB-D+CL) into one class, then list the largest classes."""
    grouped = {}
    for tag, n in counts.items():
        key = "tags that join words (+ or !)" if re.search("[+!]", tag) else tag
        grouped[key] = grouped.get(key, 0) + n
    ranked = sorted(grouped.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{tag} {n}" for tag, n in ranked[:top]) + (" and others" if len(ranked) > top else "")


def exclusions(results):
    lines = []
    for r in scored(results):
        if "excluded_by_tag" not in r:
            continue
        total = r["tokens"] + r["excluded_tokens"]
        lenient = sum(r["open_class_by_tag"].values())
        lines.append(
            f"- {r['dataset']}: {r['excluded_tokens']} of {total} sampled tokens "
            f"({100 * r['excluded_tokens'] / total:.1f}%) have no UPOS and are excluded: "
            f"{tag_classes(r['excluded_by_tag'])}. {lenient} scored tokens "
            f"({100 * lenient / r['tokens']:.1f}%) have a form-dependent tag, where any listed UPOS counts as correct: "
            f"{tag_classes(r['open_class_by_tag'])}.")
    return "\n".join(lines)


def render(results):
    engines = list(scored(results)[0]["engines"])
    head = "| Dataset | Variety | Tokens | " + " | ".join(engines) + " |"
    lines = [head, "|" + " :--- |" * 3 + " ---: |" * len(engines)]
    for name, variety, tokens, acc in rows(results):
        cells = " | ".join(f"{acc[e]:.2f}" for e in engines)
        lines.append(f"| {name} | {variety} | {tokens} | {cells} |")
    sources = ["| Dataset | Source | Release | Split | License | Evidence for the variety |",
               "| :--- | :--- | :--- | :--- | :--- | :--- |"]
    for r in scored(results):
        sources.append(f"| {r['dataset']} | {r['treebank']} | {r['release']} | {r['split']} "
                       f"| {r['license']} | {r['variety_evidence']} |")
    missing = ["| Dataset | Variety | License | Why the data is not available |", "| :--- | :--- | :--- | :--- |"]
    for r in results:
        if "engines" not in r:
            missing.append(f"| {r['dataset']} | {r['variety']} | {r['license']} | {r['reason']} |")
    first = scored(results)[0]
    alt = ", ".join(f"{n} {max(a):.1f}%" for n, a in figure_data(results)["accuracy"].items())
    return PAGE_TEMPLATE.format(
        table="\n".join(lines), sources="\n".join(sources), missing="\n".join(missing), alt=alt,
        exclusions=exclusions(results), feats_tables=feats_tables(results),
        feature_table=feature_table(results), coverage=coverage_table(results),
        never_emitted=never_emitted(results), feats_engines=", ".join(f"`{e}`" for e in feats_engines(results)),
        feats_alt=", ".join(f"{r['dataset']} {r['engines'][feats_engines(results)[-1]]['feats']['core']['accuracy']:.1f}%"
                            for r in feats_results(results) if r["engines"][feats_engines(results)[-1]]["feats"]),
        tugatagger=first["versions"]["tugatagger"])


PAGE_TEMPLATE = """# Benchmarks

<!-- agent-hint: This page is generated by `python -m benchmarks.report` from `benchmarks/results/*.json`. Never edit a number by hand. verify: `python -m pytest tests/test_benchmarks.py` -->

Each engine tags the test split of every open Universal Dependencies (UD) Portuguese treebank, and three other Portuguese corpora whose tags tugatagger converts to UPOS. The score is UPOS accuracy in percent.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/benchmarks-dark.svg">
  <img alt="UPOS accuracy of the best engine per dataset: {alt}" src="img/benchmarks.svg">
</picture>

`img/plot_benchmarks.py` makes this figure from `benchmarks/results/*.json`.

## Results

{table}

The columns are the engines. `dummy` and `rules` run with the optional packages `tugamorph` and `tugalex` blocked. `dummy+tugamorph`, `lexicon`, `brill` and `rules+extras` run with them installed. A treebank with sentence-level varieties has one extra row for each variety.

## Method

- Gold: the syntactic words of a UD treebank, with multiword tokens split. The input to each engine is the gold words joined by one space, so a contraction such as "do" is the two words "de o". Every engine is scored on the same gold tokens.
- Other corpora: the native tags (Mac-Morpho, Tycho Brahe, Floresta) convert to UPOS through `tugatagger.tagsets`. A tag that the tagset documentation does not cover has no UPOS, and its token is excluded from the score. The result file lists the excluded count. Where the documentation leaves the class open (for example a participle can be a verb or an adjective), any listed UPOS counts as correct. Mac-Morpho and Tycho Brahe have no split, so the runner scores a fixed sample of every n-th sentence, named in the split column.
- brill: its Portuguese model is `pt_bosque-ud-brill`. Its Bosque scores are in-domain, and the overlap of its training split with the Bosque test split is not checked.
- Alignment: the gold tokens and the engine tokens lie over the same text without spaces. A gold token takes the tag of the engine token that starts at the same character. If that engine token ends elsewhere, the token counts as wrong and is listed under `unaligned_tokens` in the result file.
- Data: each treebank downloads on demand from its UD release tag into a cache directory, and never enters this repository. Set `TUGATAGGER_BENCH_CACHE` to move the cache.
- Run: `python -m benchmarks.run` writes the result files, and `python -m benchmarks.report` writes this page.
- Tagger version: tugatagger {tugatagger}.

## FEATS

The engines that read UD features are {feats_engines}. They take the verb features (Mood, Tense, VerbForm, Person, Number) and the participle Gender and Number from tugamorph, through the table `tugatagger/tagsets/tugamorph_ud.json`. The other engines give no FEATS, so their cells hold "–" and not 0. `rules` runs with tugamorph blocked and reads none either.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/benchmarks-feats-dark.svg">
  <img alt="Accuracy on each of the six features per dataset, and the exact match on the six features: {feats_alt}" src="img/benchmarks-feats.svg">
</picture>

`img/plot_benchmarks.py` makes this figure from `benchmarks/results/*.json`. The data is in `img/benchmarks-feats.json`.

Three scores, each in percent, over the scored tokens of the gold:

- FEATS exact match: the predicted features equal all gold features, on tokens where the gold has any feature. The engine reads six features only, so a token with a gold feature outside them (PronType, Definite, Degree) never matches.
- Exact match on the six features: the same test with both sides cut to Mood, Tense, VerbForm, Person, Number and Gender, on tokens where the gold has any of them.
- AllTags: the UPOS is correct and the predicted features equal the gold features, on every scored token. A token with no features on both sides counts as correct.

{feats_tables}

The next table gives the accuracy on each feature separately. A feature is scored on the tokens where the gold has it, and the engine counts as wrong when it predicts another value or none. The cell shows the accuracy and, in brackets, the number of gold tokens. The engine reads Number and Gender on verbs and participles only, so a nominal token with a gold Number or Gender counts as wrong.

{feature_table}

A treebank can give FEATS to some tokens only. This table counts what the gold itself gives, before any engine runs. A dataset with 0 tokens with FEATS has no FEATS score.

{coverage}

UD values that the gold has and the engine never predicts on any dataset:

{never_emitted}

## Excluded and lenient tokens

{exclusions}

## Sources

{sources}

## Data that is not available

The loader of each corpus below needs data that does not download without registration or a click-through licence, or whose host did not answer. The data never enters this repository.

{missing}

## Add a dataset

Add one `Dataset` entry to `benchmarks/datasets.py`. For a UD treebank the entry names the repository, the file prefix, the license and the evidence for the variety. For another corpus the entry also names a reader function that returns sentences, and the tagset that converts its tags.

---

[Home](index.md) · [Tagset converters →](tagsets.md)
"""


def main():
    results = read_results()
    PAGE.write_text(render(results), encoding="utf-8")
    print(f"{len(results)} result files -> {PAGE}")


if __name__ == "__main__":
    main()
