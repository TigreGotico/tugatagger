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
MODELS = RESULTS / "models.json"
FIGURE_LEFT_OUT = ("dummy", "dummy+tugamorph", "lexicon", "rules+tugamorph", "rules+lexicon",
                   "onnx:linearsvc-morph", "onnx:linearsvc-window", "onnx:linearsvc-morph-2e16-int16", "onnx:mlp-morph")
# The out-of-domain sets of every model in the Models section: no model or pretrained engine saw their train split.
FAIR = ("pud", "pprincipe", "cintil", "cordial-sin")
FAMILY_ORDER = ("rules", "brill", "spacy", "stanza", "linearsvc", "mlp", "crf", "bilstm")
FAMILY_NAMES = {"rules": "rules", "brill": "Brill", "spacy": "spaCy", "stanza": "Stanza", "linearsvc": "linear SVM",
                "mlp": "MLP", "crf": "CRF", "bilstm": "BiLSTM"}
BRILL_TRAINED_ON = ["bosque"]
MAX_MODELS = 8
FIGURES_MODELS = ("models-fair", "models-speed", "models-size", "models-raw", "models-variety", "models-per-tag",
                  "models-domain")
FEATURES = ("Mood", "Tense", "VerbForm", "Person", "Number", "Gender")
METRICS = {"full": "FEATS exact match", "core": "Exact match on the six features", "alltags": "AllTags (UPOS and FEATS)"}


def read_models():
    return json.loads(MODELS.read_text(encoding="utf-8"))["models"]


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
    engines = [e for e in scored(results)[0]["engines"] if e not in FIGURE_LEFT_OUT]
    return {"engines": engines,
            "datasets": [name for name, _, _, _ in table],
            "accuracy": {name: [acc[e] for e in engines] for name, _, _, acc in table}}


def is_in_domain(label, row, dataset):
    """Whether the engine saw the train split of `dataset`. Only the Brill row lacks the flag in the result file."""
    from train.data import in_domain

    return in_domain(dataset, BRILL_TRAINED_ON) if label == "brill" else bool(row.get("in_domain"))


def macro(values):
    """The unweighted mean in percent, or None for no values."""
    return round(sum(values) / len(values), 2) if values else None


def models(results):
    """The models of the Models section in family order, each with the numbers of its engine column.

    A model is a row of models.json that also has a column in the result files.
    """
    table = {r["dataset"]: r for r in scored(results)}
    speed = read_models()
    out = []
    for label in sorted(speed, key=lambda m: (FAMILY_ORDER.index(speed[m]["family"]), m)):
        if label not in scored(results)[0]["engines"]:
            continue
        rows = {name: r["engines"][label] for name, r in table.items() if label in r["engines"]}
        out.append({
            "label": label, "family": speed[label]["family"],
            "tokens_per_second": speed[label]["tokens_per_second"], "size_bytes": speed[label]["size_bytes"],
            "gold": {n: row["accuracy"] for n, row in rows.items()},
            "raw": {n: row["surface_accuracy"] for n, row in rows.items() if "surface_accuracy" in row},
            "in_domain": {n: is_in_domain(label, row, n) for n, row in rows.items()},
            "per_tag": {n: row["per_tag"] for n, row in rows.items() if "per_tag" in row},
            "by_variety": {n: {v: x["engines"][label] for v, x in r.get("by_variety", {}).items() if label in x["engines"]}
                           for n, r in table.items()},
            "fair": macro([rows[n]["accuracy"] for n in FAIR])})
    assert 0 < len(out) <= MAX_MODELS, f"{len(out)} models: the figures hold {MAX_MODELS} series colours"
    return out


def model_labels(results):
    return [m["label"] for m in models(results)]


def short(label):
    return label.removeprefix("onnx:").replace("rules+tugamorph+lexicon", "rules")


def figure_models_fair(results):
    ms = models(results)
    return {"models": [m["label"] for m in ms], "datasets": list(FAIR),
            "accuracy": {m["label"]: [m["gold"][n] for n in FAIR] for m in ms},
            "macro": {m["label"]: m["fair"] for m in ms}}


def figure_models_speed(results):
    return {"models": {m["label"]: {"accuracy": m["fair"], "tokens_per_second": m["tokens_per_second"]}
                       for m in models(results)}, "order": model_labels(results)}


def figure_models_size(results):
    return {"models": {m["label"]: {"accuracy": m["fair"], "size_bytes": m["size_bytes"]} for m in models(results)},
            "order": model_labels(results)}


def figure_models_raw(results):
    ms = models(results)
    names = ("pud", "bosque")
    return {"models": [m["label"] for m in ms], "datasets": list(names),
            "gold": {m["label"]: {n: m["gold"][n] for n in names} for m in ms},
            "raw": {m["label"]: {n: m["raw"][n] for n in names} for m in ms},
            "in_domain": {m["label"]: {n: m["in_domain"][n] for n in names} for m in ms}}


def figure_models_variety(results):
    ms = models(results)
    names = ("bosque", "floresta-bosque")
    return {"models": [m["label"] for m in ms], "datasets": list(names), "varieties": ["pt-PT", "pt-BR"],
            "accuracy": {m["label"]: {n: {v: m["by_variety"][n][v] for v in ("pt-PT", "pt-BR")} for n in names} for m in ms},
            "in_domain": {m["label"]: {n: m["in_domain"][n] for n in names} for m in ms}}


def figure_models_per_tag(results, minimum=100):
    """Recall of each UPOS summed over the fair sets, for the models whose result files carry per-tag counts."""
    ms = [m for m in models(results) if all(n in m["per_tag"] for n in FAIR)]
    pooled = {m["label"]: {} for m in ms}
    for m in ms:
        for n in FAIR:
            for tag, c in m["per_tag"][n].items():
                t = pooled[m["label"]].setdefault(tag, [0, 0])
                t[0] += c["tokens"]
                t[1] += c["correct"]
    tokens = {}
    for tag in {t for p in pooled.values() for t in p}:
        tokens[tag] = max(p[tag][0] for p in pooled.values() if tag in p)
    tags = sorted((t for t, n in tokens.items() if n >= minimum), key=lambda t: (-tokens[t], t))
    return {"datasets": list(FAIR), "models": [m["label"] for m in ms], "tags": tags, "tokens": {t: tokens[t] for t in tags},
            "recall": {label: {t: round(100 * p[t][1] / p[t][0], 2) for t in tags} for label, p in pooled.items()}}


def figure_models_domain(results):
    """Macro accuracy on the datasets the model trained on, and on the four fair sets."""
    ms = models(results)
    inside = {m["label"]: [n for n, flag in m["in_domain"].items() if flag] for m in ms}
    return {"models": [m["label"] for m in ms], "fair_datasets": list(FAIR), "in_domain_datasets": inside,
            "in_domain": {m["label"]: macro([m["gold"][n] for n in inside[m["label"]]]) for m in ms},
            "out_of_domain": {m["label"]: m["fair"] for m in ms}}


FIGURE_DATA = {"models-fair": figure_models_fair, "models-speed": figure_models_speed, "models-size": figure_models_size,
               "models-raw": figure_models_raw, "models-variety": figure_models_variety,
               "models-per-tag": figure_models_per_tag, "models-domain": figure_models_domain}


def megabytes(n):
    return "n/a" if n is None else f"{n / 1e6:.1f} MB"


def models_table(results):
    ms = models(results)
    names = ("pud", "pprincipe", "cintil", "cordial-sin")

    def star(m, name, value):
        return f"{value:.2f}" + ("*" if m["in_domain"][name] else "")

    lines = ["| Model | Family | " + " | ".join(names) + " | Macro of the four | bosque | pud raw text | bosque raw text | Tokens/s | Size |",
             "| :--- | :--- |" + " ---: |" * (len(names) + 6)]
    for m in ms:
        gold = " | ".join(star(m, n, m["gold"][n]) for n in names)
        lines.append(f"| {short(m['label'])} | {FAMILY_NAMES[m['family']]} | {gold} | {m['fair']:.2f} | {star(m, 'bosque', m['gold']['bosque'])} "
                     f"| {star(m, 'pud', m['raw']['pud'])} | {star(m, 'bosque', m['raw']['bosque'])} "
                     f"| {m['tokens_per_second']:,} | {megabytes(m['size_bytes'])} |")
    return "\n".join(lines)


def models_alt(results):
    ms = sorted(models(results), key=lambda m: -m["fair"])
    return ", ".join(f"{short(m['label'])} {m['fair']:.1f}%" for m in ms)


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
    return "n/a" if value is None else f"{value:.2f}"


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
            cells = " | ".join("n/a" if not feats or not feats["features"][f]["tokens"]
                               else f"{feats['features'][f]['accuracy']:.2f} ({feats['features'][f]['tokens']})"
                               for f in FEATURES)
            lines.append(f"| {r['dataset']} | {e} | {cells} |")
    return "\n".join(lines)


def verb_feature_table(results):
    """The six features on gold verbs and auxiliaries only: one cell is accuracy and, in brackets, the gold tokens."""
    lines = ["| Dataset | Engine | " + " | ".join(FEATURES) + " |", "|" + " :--- |" * 2 + " ---: |" * len(FEATURES)]
    for r in feats_results(results):
        for e in feats_engines(results):
            feats = r["engines"][e]["feats"]
            cells = " | ".join("n/a" if not feats or not feats["verb_features"][f]["tokens"]
                               else f"{feats['verb_features'][f]['accuracy']:.2f} ({feats['verb_features'][f]['tokens']})"
                               for f in FEATURES)
            lines.append(f"| {r['dataset']} | {e} | {cells} |")
    return "\n".join(lines)


def false_positives(feats, feature):
    """Predicted values of `feature` that differ from the gold: the values block counts predicted and correct."""
    return sum(n["predicted"] - n["correct"] for v, n in feats["values"].items() if v.startswith(f"{feature}="))


def false_positive_table(results):
    lines = ["| Dataset | Engine | " + " | ".join(FEATURES) + " |", "|" + " :--- |" * 2 + " ---: |" * len(FEATURES)]
    for r in feats_results(results):
        for e in feats_engines(results):
            feats = r["engines"][e]["feats"]
            cells = " | ".join("n/a" if not feats else str(false_positives(feats, f)) for f in FEATURES)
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
    in_domain = {e: {r["dataset"] for r in scored(results) if r["engines"][e].get("in_domain")} for e in engines}
    for name, variety, tokens, acc in rows(results):
        cells = " | ".join(f"{acc[e]:.2f}" + ("*" if name.split()[0] in in_domain[e] else "")
                           for e in engines)
        lines.append(f"| {name} | {variety} | {tokens} | {cells} |")
    sources = ["| Dataset | Source | Release | Split | License | Evidence for the variety |",
               "| :--- | :--- | :--- | :--- | :--- | :--- |"]
    for r in scored(results):
        sources.append(f"| {r['dataset']} | {r['treebank']} | {r['release']} | {r['split']} "
                       f"| {r['license']} | {r['variety_evidence']} |")
    missing = ["| Dataset | Variety | License | Status | Access | Gap in the format notes |", "| :--- | :--- | :--- | :--- | :--- | :--- |"]
    for r in results:
        if "engines" in r:
            ds = DATASETS[r["dataset"]]
            access = ds.access or "Downloads on demand"
            missing.append(f"| {r['dataset']} | {r['variety']} | {r['license']} | scored | {access} | {ds.gap or 'n/a'} |")
        else:
            missing.append(f"| {r['dataset']} | {r['variety']} | {r['license']} | {r['corpus_status']} | "
                           f"{r['access'] or r['reason']} | {r['format_gap']} |")
    first = scored(results)[0]
    alt = ", ".join(f"{n} {max(a):.1f}%" for n, a in figure_data(results)["accuracy"].items())
    return PAGE_TEMPLATE.format(
        table="\n".join(lines), sources="\n".join(sources), missing="\n".join(missing), alt=alt,
        exclusions=exclusions(results), feats_tables=feats_tables(results),
        feature_table=feature_table(results), verb_feature_table=verb_feature_table(results),
        false_positive_table=false_positive_table(results), coverage=coverage_table(results),
        never_emitted=never_emitted(results), feats_engines=", ".join(f"`{e}`" for e in feats_engines(results)),
        feats_alt=", ".join(f"{r['dataset']} {r['engines'][feats_engines(results)[-1]]['feats']['core']['accuracy']:.1f}%"
                            for r in feats_results(results) if r["engines"][feats_engines(results)[-1]]["feats"]),
        models_table=models_table(results), models_alt=models_alt(results),
        tugatagger=first["versions"]["tugatagger"])


PAGE_TEMPLATE = """# Benchmarks

<!-- agent-hint
covers: the model comparison (accuracy, speed, size), UPOS accuracy of every engine on each treebank and corpus, the FEATS scores, the excluded tokens and the sources of the data
source: benchmarks/results/*.json, benchmarks/report.py
generated: yes, by python -m benchmarks.report. Edit the generator, never a number
verify: .venv/bin/python -m pytest -q tests/test_benchmarks.py::test_docs_page_matches_result_files
see: tagsets.md
-->

Each engine tags the test split of every open Universal Dependencies (UD) Portuguese treebank, and four other Portuguese corpora whose tags tugatagger converts to UPOS. The score is UPOS accuracy in percent.

![UPOS accuracy of the best engine per dataset: {alt}](img/benchmarks.png)

`img/plot_benchmarks.py` makes this figure from `benchmarks/results/*.json`. The figure leaves out the baseline and ablation columns (`dummy`, `dummy+tugamorph`, `lexicon`, `rules+tugamorph`, `rules+lexicon`) and the four model columns of the next section, to stay within the eight series colours.

## Models

The table compares the best model of each family. `rules` is the `rules+tugamorph+lexicon` column, the best of the four rules variants. `brill`, `spacy` and `stanza` are the engines of the Results table. The four `onnx:` rows are the ONNX models `linearsvc-morph` (linear SVM, `morph-v1` features, 262,144 hash buckets), `linearsvc-window` (the same SVM, `window-v1` features), `linearsvc-morph-2e16-int16` (the `morph-v1` SVM with 65,536 buckets and weights quantised to 16-bit integers) and `mlp-morph` (a multilayer perceptron on `morph-v1`). A family without a row, such as a CRF or a BiLSTM, appears in the table and in every figure of this section when its model has a column in the result files and a row in `benchmarks/results/models.json`.

{models_table}

The four datasets `pud`, `pprincipe`, `cintil` and `cordial-sin` are the fair datasets. No model in the table trained on them: the ONNX models train on the nine treebanks that `tagger.json` lists, spaCy, Stanza and Brill train on Bosque, and `rules` does not train. The macro column is the unweighted mean of the four scores. A star marks an in-domain score, where the model trained on the train part of the dataset. The two raw-text columns score the engine on the `# text` line of the sentence, with its own tokenizer, and exist for the UD treebanks only. The Tokens/s column is the speed on the raw text of the first 400 Bosque test sentences, one sentence per call, on one CPU core, as measured by `benchmarks/models.py`. The Size column is the bytes on disk of what the engine loads. The numbers for `spacy` and `stanza` come from the benchmark of those two engines, on a shared machine, and the size of Stanza is not measured. The speed of every row changes with the machine, so use it to rank the rows and not as an absolute value.

![Accuracy of each model on the four fair datasets, in the order of the macro score: {models_alt}](img/models-fair.png)

`img/plot_models_fair.py` makes this figure from `benchmarks/results/*.json`. The data is in `img/models-fair.json`.

![Macro accuracy on the four fair datasets against speed in tokens per second on a log scale](img/models-speed.png)

`img/plot_models_speed.py` makes this figure from `benchmarks/results/models.json`. The data is in `img/models-speed.json`.

![Macro accuracy on the four fair datasets against size on disk on a log scale](img/models-size.png)

`img/plot_models_size.py` makes this figure from `benchmarks/results/models.json`. The data is in `img/models-size.json`. A model with no measured size has no point.

![Accuracy of each model on gold words and on raw text, for pud and bosque](img/models-raw.png)

`img/plot_models_raw.py` makes this figure from `benchmarks/results/*.json`. A filled dot is the score on gold words, an empty dot the score on raw text. The gap is the cost of the tokenizer of the engine. The data is in `img/models-raw.json`.

![Accuracy of each model on pt-PT and pt-BR sentences, for bosque and floresta-bosque](img/models-variety.png)

`img/plot_models_variety.py` makes this figure from the `by_variety` blocks of the result files. Both treebanks are in-domain for the ONNX models, spaCy, Stanza and Brill. The data is in `img/models-variety.json`.

![Recall of each UPOS tag on the four fair datasets, for the models with per-tag counts](img/models-per-tag.png)

`img/plot_models_per_tag.py` makes this figure from the `per_tag` blocks of the result files. A run of `benchmarks.run` writes `per_tag` for each engine it scores, so a row measured before that change has none and has no dots. The label of each tag holds its number of gold tokens. A gold token with several accepted tags counts under the predicted tag when it is accepted, else under the first listed tag. The data is in `img/models-per-tag.json`.

![Macro accuracy of each model on the four fair datasets and on the datasets it trained on](img/models-domain.png)

`img/plot_models_domain.py` makes this figure from `benchmarks/results/*.json`. The light bar is the mean over the datasets that carry a star for the model, which are public test parts the model never saw but whose train parts it saw. The data is in `img/models-domain.json`.

## Results

{table}

The columns are the engines. `dummy` and `rules` run with the optional packages `tugamorph` and `tugalex` blocked. `dummy+tugamorph` and `rules+tugamorph` run with `tugamorph` installed and `tugalex` blocked. `rules+lexicon` runs with `tugalex` installed and `tugamorph` blocked. `lexicon`, `brill` and `rules+tugamorph+lexicon` run with both packages installed. `spacy` is the spaCy model `pt_core_news_lg` and `stanza` is the Stanza `pt` pipeline. Both are optional comparison engines that tugatagger does not depend on, and their pretrained models ship outside this repository. A column shows only after a benchmark run measures it. A treebank with sentence-level varieties has one extra row for each variety. Each `onnx:<name>` column is the model in the directory `<name>`, trained by `train/sklearn_<name>.py`: `logreg` is a logistic regression, `linearsvc` a linear SVM and `mlp` a multilayer perceptron. The result file names the training datasets of each model. A star marks an in-domain score: the model trained on the train part of that dataset, or the dataset holds a training treebank. An in-domain score is on a public test part that the model never saw, but it is not a held-out score.

## Method

- Gold: the syntactic words of a UD treebank, with multiword tokens split. The input to each engine is the gold words joined by one space, so a contraction such as "do" is the two words "de o". Every engine is scored on the same gold tokens.
- Other corpora: the native tags (Mac-Morpho, Tycho Brahe, CORDIAL-SIN, Floresta) convert to UPOS through `tugatagger.tagsets`. A tag that the tagset documentation does not cover has no UPOS, and its token is excluded from the score. The result file lists the excluded count. Where the documentation leaves the class open (for example a participle can be a verb or an adjective), any listed UPOS counts as correct. Mac-Morpho, Tycho Brahe and CORDIAL-SIN have no split, so the runner scores a fixed sample of every n-th sentence, named in the split column.
- onnx:*: the training and dev data exclude every sentence that is also in the test part of a dataset, except in Floresta Bosque, which holds all of UD Bosque. `train/data.py` checks this by sentence key. Some train sentences differ from a test sentence only in numbers (template lines in DANTEStocks, GSD and Mac-Morpho), and these raise the in-domain scores.
- spacy, stanza: the pretrained models of the two libraries are not trained by this repository. `pt_core_news_lg` lists "UD Portuguese Bosque v2.8" (and WikiNER, for entities only) in the `sources` of its `meta.json`. The default Stanza `pt` pipeline uses the `bosque` models for the tokenizer, the multiword tokens and the tagger (`default_processors` for `pt` in Stanza `resources.json`: `tokenize: bosque_nocharlm`, `mwt: bosque`, `pos: bosque_charlm`). Bosque is therefore in-domain for both engines, and so is Floresta Bosque, which holds all of UD Bosque. The model card names the treebank and release (v2.8 for spaCy), not the split, so the Bosque test part may overlap with the training data of an engine. No other treebank is in-domain for either engine. Stanza has other packages (`gsd`, `cintil`, `petrogold`, `dantestocks`, `porttinari`) that the benchmark does not use. Stanza gives a multiword token ("do") one token with the tag of its first word, as the `rules` and `onnx` engines do.
- brill: its Portuguese model is `pt_bosque-ud-brill`. Its Bosque scores are in-domain, and the overlap of its training split with the Bosque test split is not checked.
- Alignment: the gold tokens and the engine tokens lie over the same text without spaces. A gold token takes the tag of the engine token that starts at the same character. If that engine token ends elsewhere, the token counts as wrong and is listed under `unaligned_tokens` in the result file. `unaligned_tokens` counts the scored gold tokens that no engine token covers exactly. CINTIL marks the pieces of a multiword token (`de_` + `o`, `encontrá#` + `-la`). The loader removes the marks, so the gold words are those of the other treebanks.
- Raw text: a UD treebank is also scored on the `# text` line of each sentence, which the engine tokenises itself. A gold token is a surface token ("do", "Vi-o"). A multiword token has the UPOS of its first syntactic word, which is the tag that the `rules` and `onnx` engines give to a contraction or to a verb with an enclitic. The result file holds this as `surface_accuracy`, `surface_tokens` and `surface_unaligned_tokens` for each engine. The score shows a mismatch between the tokens of training and the tokens of the engine, which the syntactic-word input hides.
- Abbreviations: `tugatagger/data/abbreviations.json` comes from the same test splits that the benchmark scores. The tokenizer score on those splits is therefore in-sample.
- Data: each treebank downloads on demand from its UD release tag into a cache directory, and never enters this repository. Set `TUGATAGGER_BENCH_CACHE` to move the cache. CORDIAL-SIN (CC BY-NC-ND) also downloads to the cache, for evaluation only. The corpora behind a registration or click-through licence read from the directory in `TUGATAGGER_BENCH_<NAME>_DIR`, for example `TUGATAGGER_BENCH_CINTIL_DEFINITIONS_DIR`.
- Run: `python -m benchmarks.run` writes the result files, and `python -m benchmarks.report` writes this page. A run replaces the columns it measures and keeps the other columns of the file, so `--engine spacy` updates one column. An engine that no run measured since it was added has no `surface_accuracy`.
- Tagger version: tugatagger {tugatagger}.

## FEATS

The engines that read UD features are {feats_engines}. They take the verb features (Mood, Tense, VerbForm, Person, Number) and the participle Gender and Number from tugamorph, through the table `tugatagger/tagsets/tugamorph_ud.json`. The other engines give no FEATS, so their cells hold "n/a" and not 0. `rules` runs with tugamorph blocked and reads none either.

![Accuracy on each of the six features per dataset, and the exact match on the six features: {feats_alt}](img/benchmarks-feats.png)

`img/plot_benchmarks.py` makes this figure from `benchmarks/results/*.json`. The data is in `img/benchmarks-feats.json`.

Three scores, each in percent, over the scored tokens of the gold:

- FEATS exact match: the predicted features equal all gold features, on tokens where the gold has any feature. The engine reads six features only, so a token with a gold feature outside them (PronType, Definite, Degree) never matches.
- Exact match on the six features: the same test with both sides cut to Mood, Tense, VerbForm, Person, Number and Gender, on tokens where the gold has any of them.
- AllTags: the UPOS is correct and the predicted features equal the gold features, on every scored token. A token with no features on both sides counts as correct.

{feats_tables}

The next table gives the accuracy on each feature separately. A feature is scored on the tokens where the gold has it, and the engine counts as wrong when it predicts another value or none. The cell shows the accuracy and, in brackets, the number of gold tokens. The engine reads Number and Gender on verbs and participles only, so a nominal token with a gold Number or Gender counts as wrong.

{feature_table}

The same features on gold verbs and auxiliaries only (gold UPOS VERB or AUX). A verb with a gold feature counts as wrong when the engine predicts another value or none. This is the fair test for an engine that reads verb features only.

{verb_feature_table}

False positives: the values that the engine predicts and the gold does not give, counted per feature over all scored tokens. A value counts when the gold token has another value or none of that feature. The counts come from the `values` block of each result file.

{false_positive_table}

A treebank can give FEATS to some tokens only. This table counts what the gold itself gives, before any engine runs. A dataset with 0 tokens with FEATS has no FEATS score.

{coverage}

UD values that the gold has and the engine never predicts on any dataset:

{never_emitted}

## Excluded and lenient tokens

{exclusions}

## Sources

{sources}

## All datasets and their access

Every Portuguese POS corpus in the survey has an entry. A dataset is "scored" when its data downloads on demand. It is "reader ready, data not available" when the reader exists, and the data sits behind a registration or a click-through licence: the benchmark never downloads it and never submits a form. Set the named environment variable to the directory of the corpus to score it. It is "reader unverified" when the reader exists and the saved notes give no sample of the file layout, so the layout is assumed and not checked on real data. It is "format undocumented" when the saved notes lack the file layout or the tagset and no reader exists. The data never enters this repository.

{missing}

## Add a dataset

Add one `Dataset` entry to `benchmarks/datasets.py`. For a UD treebank the entry names the repository, the file prefix, the license and the evidence for the variety. For another corpus the entry also names a reader function that returns sentences, and the tagset that converts its tags. For a corpus that needs a licence, give the access route in `access`. The name of the environment variable follows from the dataset name. Write a unit test on a small synthetic sample in the documented format.

---

[← Advanced](advanced.md) · [Home](index.md) · [Tagset converters →](tagsets.md)
"""


def main():
    results = read_results()
    PAGE.write_text(render(results), encoding="utf-8")
    print(f"{len(results)} result files -> {PAGE}")


if __name__ == "__main__":
    main()
