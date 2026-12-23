"""Build docs/benchmarks.md and the figure data from benchmarks/results/*.json.

    python -m benchmarks.report

Every number on the page comes from the result files. `docs/img/plot_benchmarks.py`
draws the figure from `figure_data`.
"""
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from benchmarks.datasets import DATASETS
from train.data import BIFONIA

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
PAGE = ROOT / "docs" / "benchmarks.md"
FIGURE = "docs/img/benchmarks"
FIGURE_FEATS = "docs/img/benchmarks-feats"
MODELS = RESULTS / "models.json"
FIGURE_LEFT_OUT = ("dummy", "dummy+tugamorph", "lexicon", "rules+tugamorph", "rules+lexicon")
# The datasets that no ranked model trained on: no model or pretrained engine of the ranking saw their train split.
FAIR = ("pud", "pprincipe", "cintil", "cordial-sin")
FAMILY_ORDER = ("rules", "brill", "linearsvc", "nupyml", "bilstm", "bertimbau", "spacy", "stanza")
FAMILY_NAMES = {"rules": "rules", "brill": "Brill", "linearsvc": "linear SVM", "nupyml": "nupyml", "bilstm": "BiLSTM",
                "bertimbau": "BERTimbau", "spacy": "spaCy", "stanza": "Stanza"}
BRILL_TRAINED_ON = ["bosque"]
RAW_SHOWN = ("bosque", "pud")
# Datasets whose gold has one tag per token, so every engine counts the same tokens per tag.
PER_TAG_SETS = ("pud", "pprincipe", "cintil")
FIGURES_MODELS = ("models-fair", "models-datasets", "models-all", "models-speed", "models-size", "models-raw",
                  "models-variety", "models-per-tag", "models-vs-stanza", "models-domain")
FEATURES = ("Mood", "Tense", "VerbForm", "Person", "Number", "Gender")
METRICS = {"full": "FEATS exact match", "core": "Exact match on the six features", "alltags": "AllTags (UPOS and FEATS)"}


def read_models():
    return json.loads(MODELS.read_text(encoding="utf-8"))["models"]


def read_results():
    return [json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
            for name in DATASETS if name not in BIFONIA and (RESULTS / f"{name}.json").exists()]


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
    engines = [e for e in table_engines(results) if e not in FIGURE_LEFT_OUT]
    return {"engines": engines,
            "datasets": [name for name, _, _, _ in table],
            "accuracy": {name: [acc[e] for e in engines] for name, _, _, acc in table}}


def is_in_domain(label, row, dataset):
    """Whether the engine saw the train split of `dataset`. Only the Brill row lacks the flag in the result file."""
    from train.data import in_domain

    return in_domain(dataset, BRILL_TRAINED_ON) if label == "brill" else bool(row.get("in_domain"))


def macro(values):
    """The unweighted mean in percent, rounded half up on the decimal values, or None for no values.

    Python 3.12 sums floats more exactly than 3.11, so a mean that lies on a rounding tie rounds differently.
    """
    if not values:
        return None
    total = sum(Decimal(str(v)) for v in values)
    return float((total / len(values)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def models(results):
    """Every model that has a column in the result files and a row in models.json, in family order.

    A model is ranked when it trained on none of the FAIR datasets. Its `fair` score is the macro of the FAIR scores.
    """
    table = {r["dataset"]: r for r in scored(results)}
    speed = read_models()
    out = []
    for label in sorted(speed, key=lambda m: (FAMILY_ORDER.index(speed[m]["family"]), m)):
        if label not in scored(results)[0]["engines"]:
            continue
        rows = {name: r["engines"][label] for name, r in table.items()}
        in_domain = {n: is_in_domain(label, row, n) for n, row in rows.items()}
        out.append({
            "label": label, "family": speed[label]["family"],
            "tokens_per_second": speed[label]["tokens_per_second"], "size_bytes": speed[label]["size_bytes"],
            "gold": {n: row["accuracy"] for n, row in rows.items()},
            "raw": {n: row["surface_accuracy"] for n, row in rows.items() if "surface_accuracy" in row},
            "in_domain": in_domain,
            "ranked": not any(in_domain[n] for n in FAIR),
            "per_tag": {n: row["per_tag"] for n, row in rows.items() if "per_tag" in row},
            "by_variety": {n: {v: x["engines"][label] for v, x in r.get("by_variety", {}).items() if label in x["engines"]}
                           for n, r in table.items()},
            "fair": macro([rows[n]["accuracy"] for n in FAIR])})
    return out


def best_of_family(results):
    """The ranked model with the highest FAIR macro of each family."""
    best = {}
    for m in models(results):
        if m["ranked"] and (m["family"] not in best or m["fair"] > best[m["family"]]["fair"]):
            best[m["family"]] = m
    return [best[f] for f in FAMILY_ORDER if f in best]


def table_engines(results):
    """The engine columns of the Results table: every column except the models of the Models section."""
    listed = {m["label"] for m in models(results) if m["label"].startswith("onnx:")}
    return [e for e in scored(results)[0]["engines"] if e not in listed]


def short(label):
    return label.removeprefix("onnx:").replace("rules+tugamorph+lexicon", "rules")


def family_of(ms):
    return {m["label"]: m["family"] for m in ms}


def raw_datasets(ms):
    """The datasets on which every model has a raw-text score."""
    return [n for n in ms[0]["gold"] if all(n in m["raw"] for m in ms)]


def figure_models_fair(results):
    ms = best_of_family(results)
    return {"models": [m["label"] for m in ms], "family": family_of(ms), "datasets": list(FAIR),
            "accuracy": {m["label"]: [m["gold"][n] for n in FAIR] for m in ms},
            "macro": {m["label"]: m["fair"] for m in ms}}


def figure_models_datasets(results):
    ms = best_of_family(results)
    names = list(ms[0]["gold"])
    return {"models": [m["label"] for m in ms], "family": family_of(ms), "datasets": names,
            "accuracy": {m["label"]: [m["gold"][n] for n in names] for m in ms},
            "in_domain": {m["label"]: [m["in_domain"][n] for n in names] for m in ms}}


def figure_models_all(results):
    ms = sorted(models(results), key=lambda m: -m["fair"] if m["ranked"] else -macro(list(m["gold"].values())))
    return {"models": [m["label"] for m in ms], "family": family_of(ms),
            "ranked": {m["label"]: m["ranked"] for m in ms},
            "macro": {m["label"]: m["fair"] if m["ranked"] else macro(list(m["gold"].values())) for m in ms},
            "best": [m["label"] for m in best_of_family(results)]}


def figure_models_speed(results):
    ms = models(results)
    return {"models": {m["label"]: {"accuracy": m["fair"] if m["ranked"] else macro(list(m["gold"].values())),
                                    "ranked": m["ranked"], "tokens_per_second": m["tokens_per_second"]} for m in ms},
            "family": family_of(ms), "best": [m["label"] for m in best_of_family(results)]}


def figure_models_size(results):
    ms = [m for m in models(results) if m["size_bytes"] is not None]
    return {"models": {m["label"]: {"accuracy": m["fair"] if m["ranked"] else macro(list(m["gold"].values())),
                                    "ranked": m["ranked"], "size_bytes": m["size_bytes"]} for m in ms},
            "family": family_of(ms), "best": [m["label"] for m in best_of_family(results)]}


def figure_models_raw(results):
    ms = best_of_family(results)
    names = raw_datasets(ms)
    return {"models": [m["label"] for m in ms], "family": family_of(ms), "datasets": names,
            "gold": {m["label"]: {n: m["gold"][n] for n in names} for m in ms},
            "raw": {m["label"]: {n: m["raw"][n] for n in names} for m in ms},
            "in_domain": {m["label"]: {n: m["in_domain"][n] for n in names} for m in ms}}


def figure_models_variety(results):
    ms = best_of_family(results)
    names = ("bosque", "floresta-bosque")
    return {"models": [m["label"] for m in ms], "family": family_of(ms), "datasets": list(names),
            "varieties": ["pt-PT", "pt-BR"],
            "accuracy": {m["label"]: {n: {v: m["by_variety"][n][v] for v in ("pt-PT", "pt-BR")} for n in names} for m in ms},
            "in_domain": {m["label"]: {n: m["in_domain"][n] for n in names} for m in ms}}


def pooled_recall(m):
    """{UPOS: [gold tokens, correct]} summed over PER_TAG_SETS, or None when one of them has no per-tag counts."""
    if not all(n in m["per_tag"] for n in PER_TAG_SETS):
        return None
    pooled = {}
    for n in PER_TAG_SETS:
        for tag, c in m["per_tag"][n].items():
            t = pooled.setdefault(tag, [0, 0])
            t[0] += c["tokens"]
            t[1] += c["correct"]
    return pooled


def figure_models_per_tag(results, minimum=100):
    """Recall of each UPOS summed over PER_TAG_SETS, for the best models that have per-tag counts."""
    pooled = {}
    for m in best_of_family(results):
        if pooled_recall(m):
            pooled[m["label"]] = pooled_recall(m)
    tokens = {}
    for tag in {t for p in pooled.values() for t in p}:
        tokens[tag] = max(p[tag][0] for p in pooled.values() if tag in p)
    tags = sorted((t for t, n in tokens.items() if n >= minimum), key=lambda t: (-tokens[t], t))
    return {"datasets": list(PER_TAG_SETS), "models": list(pooled), "family": {l: dict(family_of(best_of_family(results)))[l] for l in pooled},
            "tags": tags, "tokens": {t: tokens[t] for t in tags},
            "recall": {label: {t: round(100 * p[t][1] / p[t][0], 2) for t in tags} for label, p in pooled.items()}}


def figure_models_vs_stanza(results, minimum=100):
    """Recall of the best tugatagger model minus the recall of Stanza, for each UPOS, on the pooled PER_TAG_SETS datasets."""
    ms = {m["label"]: m for m in best_of_family(results)}
    ours = max((m for m in ms.values() if m["family"] not in ("spacy", "stanza") and pooled_recall(m)), key=lambda m: m["fair"])
    stanza = pooled_recall(ms["stanza"])
    own = pooled_recall(ours)
    tags = sorted((t for t, c in own.items() if c[0] >= minimum), key=lambda t: (-own[t][0], t))
    recall = lambda p, t: round(100 * p[t][1] / p[t][0], 2)  # noqa: E731
    return {"model": ours["label"], "reference": "stanza", "datasets": list(PER_TAG_SETS), "tags": tags,
            "family": {ours["label"]: ours["family"], "stanza": "stanza"},
            "tokens": {t: own[t][0] for t in tags},
            "model_recall": {t: recall(own, t) for t in tags}, "stanza_recall": {t: recall(stanza, t) for t in tags}}


def figure_models_domain(results):
    """Macro accuracy on the datasets the model trained on, and on the FAIR datasets."""
    ms = best_of_family(results)
    inside = {m["label"]: [n for n, flag in m["in_domain"].items() if flag] for m in ms}
    return {"models": [m["label"] for m in ms], "family": family_of(ms), "fair_datasets": list(FAIR),
            "in_domain_datasets": inside,
            "in_domain": {m["label"]: macro([m["gold"][n] for n in inside[m["label"]]]) for m in ms},
            "out_of_domain": {m["label"]: m["fair"] for m in ms}}


FIGURE_DATA = {"models-fair": figure_models_fair, "models-datasets": figure_models_datasets,
               "models-all": figure_models_all, "models-speed": figure_models_speed, "models-size": figure_models_size,
               "models-raw": figure_models_raw, "models-variety": figure_models_variety,
               "models-per-tag": figure_models_per_tag, "models-vs-stanza": figure_models_vs_stanza,
               "models-domain": figure_models_domain}


def megabytes(n):
    return "n/a" if n is None else f"{n / 1e6:,.1f} MB"


def star(m, name, value):
    return f"{value:.2f}" + ("*" if m["in_domain"][name] else "")


def source_note(results):
    """A sentence for each model whose size comes from another CI run than its speed."""
    rows = read_models()
    return " ".join(f"The size of `{short(label)}` comes from run {row['size_source_run']} and its speed from run {row['source_run']}."
                    for label, row in rows.items() if row.get("size_source_run") not in (None, row["source_run"]))


def best_table(results):
    ms = best_of_family(results)
    raw = RAW_SHOWN
    lines = ["| Model | Family | " + " | ".join(FAIR) + " | Macro of the four | bosque | "
             + " | ".join(f"{n} raw text" for n in raw) + " | Tokens/s | Size |",
             "| :--- | :--- |" + " ---: |" * (len(FAIR) + 2 + len(raw) + 2)]
    for m in ms:
        gold = " | ".join(star(m, n, m["gold"][n]) for n in FAIR)
        rawcells = " | ".join(star(m, n, m["raw"][n]) for n in raw)
        lines.append(f"| {short(m['label'])} | {FAMILY_NAMES[m['family']]} | {gold} | {m['fair']:.2f} "
                     f"| {star(m, 'bosque', m['gold']['bosque'])} | {rawcells} "
                     f"| {m['tokens_per_second']:,} | {megabytes(m['size_bytes'])} |")
    return "\n".join(lines)


def all_gold_table(results):
    """Every model, every dataset: gold-word accuracy, with the macro of the FAIR sets for a ranked model."""
    ms = models(results)
    names = list(ms[0]["gold"])
    lines = ["| Model | Family | Ranked | " + " | ".join(names) + " | Macro of the four | Tokens/s | Size |",
             "| :--- | :--- | :--- |" + " ---: |" * (len(names) + 3)]
    for m in ms:
        cells = " | ".join(star(m, n, m["gold"][n]) for n in names)
        macro_cell = f"{m['fair']:.2f}" if m["ranked"] else "n/a"
        lines.append(f"| {short(m['label'])} | {FAMILY_NAMES[m['family']]} | {'yes' if m['ranked'] else 'no'} | {cells} "
                     f"| {macro_cell} | {m['tokens_per_second']:,} | {megabytes(m['size_bytes'])} |")
    return "\n".join(lines)


def all_raw_table(results):
    """Raw-text accuracy of every model on every UD dataset, and the mean loss against the gold-word score."""
    ms = models(results)
    raw = raw_datasets(ms)
    lines = ["| Model | " + " | ".join(raw) + " | Mean loss |", "| :--- |" + " ---: |" * (len(raw) + 1)]
    for m in ms:
        loss = macro([m["gold"][n] - m["raw"][n] for n in raw])
        lines.append(f"| {short(m['label'])} | " + " | ".join(star(m, n, m["raw"][n]) for n in raw) + f" | {loss:.2f} |")
    return "\n".join(lines)


def all_variety_table(results):
    ms = [m for m in models(results) if m["by_variety"].get("bosque")]
    names = ("bosque", "floresta-bosque")
    cols = [(n, v) for n in names for v in ("pt-PT", "pt-BR")]
    lines = ["| Model | " + " | ".join(f"{n} {v}" for n, v in cols) + " |", "| :--- |" + " ---: |" * len(cols)]
    for m in ms:
        lines.append(f"| {short(m['label'])} | " + " | ".join(star(m, n, m["by_variety"][n][v]) for n, v in cols) + " |")
    return "\n".join(lines)


def models_alt(results):
    ms = sorted(best_of_family(results), key=lambda m: -m["fair"])
    return ", ".join(f"{short(m['label'])} {m['fair']:.1f}%" for m in ms)


def alts(results):
    """The alt text of each figure: its main result, from the same data as the figure."""
    ms = models(results)
    best = best_of_family(results)
    ranked = sorted((m for m in ms if m["ranked"]), key=lambda m: -m["fair"])
    names = list(ms[0]["gold"])
    top = {n: max(best, key=lambda m: m["gold"][n]) for n in names}
    fastest, slowest = max(ms, key=lambda m: m["tokens_per_second"]), min(ms, key=lambda m: m["tokens_per_second"])
    sized = [m for m in ms if m["size_bytes"] is not None]
    small, large = min(sized, key=lambda m: m["size_bytes"]), max(sized, key=lambda m: m["size_bytes"])
    raw = raw_datasets(best)
    loss = {m["label"]: macro([m["gold"][n] - m["raw"][n] for n in raw]) for m in best}
    low, high = min(loss, key=loss.get), max(loss, key=loss.get)
    figure_vs = figure_models_vs_stanza(results)
    ahead = sum(figure_vs["model_recall"][t] > figure_vs["stanza_recall"][t] for t in figure_vs["tags"])
    per_tag = figure_models_per_tag(results)
    weakest = min(per_tag["tags"], key=lambda t: max(per_tag["recall"][m][t] for m in per_tag["models"]))
    domain = figure_models_domain(results)
    gap = {m: domain["in_domain"][m] - domain["out_of_domain"][m] for m in domain["models"] if domain["in_domain"][m]}
    return {
        "datasets": "UPOS accuracy of the best model of each family on 14 datasets, with the highest score on each: "
                    + ", ".join(f"{n} {short(top[n]['label'])} {top[n]['gold'][n]:.1f}%" for n in names),
        "all": f"Macro UPOS accuracy of {len(ms)} models: the best ranked model is {short(ranked[0]['label'])} at "
               f"{ranked[0]['fair']:.1f}% on the fair sets and the lowest is {short(ranked[-1]['label'])} at {ranked[-1]['fair']:.1f}%",
        "speed": f"Accuracy against speed: {short(fastest['label'])} is the fastest at {fastest['tokens_per_second']:,} tokens per second, "
                 f"{short(slowest['label'])} is the slowest at {slowest['tokens_per_second']:,}, and the best ranked model "
                 f"{short(ranked[0]['label'])} runs at {ranked[0]['tokens_per_second']:,}",
        "size": f"Accuracy against size on disk: {short(small['label'])} is the smallest at {small['size_bytes'] / 1e6:.1f} MB, "
                f"{short(large['label'])} is the largest at {large['size_bytes'] / 1e6:,.0f} MB, and the best ranked model "
                f"{short(ranked[0]['label'])} takes {ranked[0]['size_bytes'] / 1e6:,.0f} MB",
        "raw": f"Gold-word and raw-text accuracy on {len(raw)} UD datasets: the mean loss on raw text is smallest for "
               f"{short(low)} at {loss[low]:.2f} points and largest for {short(high)} at {loss[high]:.2f} points",
        "variety": "Accuracy on pt-PT and pt-BR sentences of bosque and floresta-bosque: " + ", ".join(
            f"{short(m['label'])} {m['by_variety']['bosque']['pt-PT']:.1f}% pt-PT and {m['by_variety']['bosque']['pt-BR']:.1f}% pt-BR on bosque"
            for m in best if m["label"] in (best[0]["label"], best[-1]["label"], ranked[0]["label"])),
        "per_tag": f"Recall of each UPOS tag on pud, pprincipe and cintil for {len(per_tag['models'])} models: "
                   f"the tag with the lowest best recall is {weakest} at "
                   f"{max(per_tag['recall'][m][weakest] for m in per_tag['models']):.1f}%",
        "vs_stanza": f"Recall of each UPOS tag for {short(figure_vs['model'])} and Stanza: the model is ahead on {ahead} of "
                     f"{len(figure_vs['tags'])} tags",
        "domain": "Macro accuracy on the fair sets and on the datasets each model trained on: the largest gap is "
                  f"{short(max(gap, key=gap.get))} at {max(gap.values()):.1f} points and the smallest is "
                  f"{short(min(gap, key=gap.get))} at {min(gap.values()):.1f} points"}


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
    engines = table_engines(results)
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
        best_table=best_table(results), source_note=source_note(results), all_gold_table=all_gold_table(results), all_raw_table=all_raw_table(results),
        all_variety_table=all_variety_table(results), models_alt=models_alt(results), **{f'alt_{k}': v for k, v in alts(results).items()},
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

`img/plot_benchmarks.py` makes this figure from `benchmarks/results/*.json`. The figure leaves out the baseline and ablation columns (`dummy`, `dummy+tugamorph`, `lexicon`, `rules+tugamorph`, `rules+lexicon`) and the model columns of the Models section, to stay within the eight series colours.

## Models

This section compares every model with a row in `benchmarks/results/models.json`. The models are the ONNX folders of the Hugging Face repository `TigreGotico/tugatagger-models`, the `rules` and `brill` engines, and the optional comparison engines `spacy` and `stanza`. `rules` is the `rules+tugamorph+lexicon` column, the best of the four rules variants. The families are `linearsvc` (a linear SVM on hashed features), `nupyml` (the perceptron, MEMM, hashed linear and HMM taggers of the nupyml library), `bilstm` (a bidirectional LSTM) and `bertimbau` (a fine-tuned BERTimbau base encoder). A tiny transformer has no published model, so it has no row.

The ONNX scores come from the benchmark workflow `.github/workflows/benchmark.yml`, which runs on a GitHub-hosted runner and scores one model folder on the 14 public datasets. The speed and size come from the same run (`benchmarks/models.py`).

### Best of each family

The table shows the best ranked model of each family. A model is ranked when it trained on none of four datasets: `pud`, `pprincipe`, `cintil` and `cordial-sin`. These are the fair datasets. The macro column is the unweighted mean of the four scores, and the best model of a family is the one with the highest macro. A star marks an in-domain score, where the model trained on the train part of the dataset. The raw-text columns score the engine on the `# text` line of the sentence, with its own tokenizer, and exist for the UD treebanks and CINTIL only, and the table shows two of them. The Tokens/s column is the speed on the raw text of the first 400 Bosque test sentences, one sentence per call, on one CPU core. The Size column is the bytes on disk of what the engine loads.

{best_table}

{source_note}

![Accuracy of the best model of each family on the four fair datasets, in the order of the macro score: {models_alt}](img/models-fair.png)

`img/plot_models_fair.py` makes this figure from `benchmarks/results/*.json`. The data is in `img/models-fair.json`.

![{alt_datasets}](img/models-datasets.png)

`img/plot_models_datasets.py` makes this figure from `benchmarks/results/*.json`. A hatched bar is an in-domain score: the model trained on the train part of that dataset, or the dataset holds a training treebank. The data is in `img/models-datasets.json`.

### Every model

The next table lists every model. A model that trained on one of the fair datasets is not ranked, and its macro cell is "n/a". The `full` models and the `pt-pt` model of BERTimbau are in this group. The figure shows the macro of the fair datasets for a ranked model, and the macro of all 14 datasets for the others, in hatched bars.

{all_gold_table}

![{alt_all}](img/models-all.png)

`img/plot_models_all.py` makes this figure from `benchmarks/results/*.json`. The data is in `img/models-all.json`.

### Speed and size

The speed of every row changes with the machine, so use it to rank the rows and not as an absolute value. All rows were measured on the same type of runner, with `OMP_NUM_THREADS=1`, `TUGATAGGER_ONNX_THREADS=1` and `taskset -c 0`.

![{alt_speed}](img/models-speed.png)

`img/plot_models_speed.py` makes this figure from `benchmarks/results/models.json`. The data is in `img/models-speed.json`.

![{alt_size}](img/models-size.png)

`img/plot_models_size.py` makes this figure from `benchmarks/results/models.json`. The data is in `img/models-size.json`.

### Gold words and raw text

The gold score tags the gold words, joined by one space. The raw-text score tags the `# text` line and uses the tokenizer of the engine, so the gap between the two is the cost of the tokenizer. The table shows the raw-text score. The last column is the mean of the gold score minus the raw-text score, in points, over the datasets of the table.

{all_raw_table}

![{alt_raw}](img/models-raw.png)

`img/plot_models_raw.py` makes this figure from `benchmarks/results/*.json`. A filled dot is the score on gold words, an empty dot the score on raw text. The data is in `img/models-raw.json`.

### Portuguese varieties

Sentences of Bosque and Floresta Bosque carry a variety (pt-PT or pt-BR) in their identifiers.

{all_variety_table}

![{alt_variety}](img/models-variety.png)

`img/plot_models_variety.py` makes this figure from the `by_variety` blocks of the result files. The data is in `img/models-variety.json`.

### Per tag

![{alt_per_tag}](img/models-per-tag.png)

`img/plot_models_per_tag.py` makes this figure from the `per_tag` blocks of the result files. The label of each tag holds its number of gold tokens. The figure pools `pud`, `pprincipe` and `cintil`, whose gold has one tag per token, so every engine counts the same tokens for each tag. `cordial-sin` is left out because some of its tokens accept several tags. The data is in `img/models-per-tag.json`.

![{alt_vs_stanza}](img/models-vs-stanza.png)

`img/plot_models_vs_stanza.py` makes this figure from the `per_tag` blocks of the result files. The data is in `img/models-vs-stanza.json`.

### In-domain and out-of-domain

![{alt_domain}](img/models-domain.png)

`img/plot_models_domain.py` makes this figure from `benchmarks/results/*.json`. The light bar is the mean over the datasets that carry a star for the model, which are public test parts the model never saw but whose train parts it saw. The data is in `img/models-domain.json`.

## Results

{table}

The columns are the engines. `dummy` and `rules` run with the optional packages `tugamorph` and `tugalex` blocked. `dummy+tugamorph` and `rules+tugamorph` run with `tugamorph` installed and `tugalex` blocked. `rules+lexicon` runs with `tugalex` installed and `tugamorph` blocked. `lexicon`, `brill` and `rules+tugamorph+lexicon` run with both packages installed. `spacy` is the spaCy model `pt_core_news_lg` and `stanza` is the Stanza `pt` pipeline. Both are optional comparison engines that tugatagger does not depend on, and their pretrained models ship outside this repository. A column shows only after a benchmark run measures it. A treebank with sentence-level varieties has one extra row for each variety. Each `onnx:<name>` column is the model in the directory `<name>`: `logreg` is a logistic regression, `linearsvc` a linear SVM and `mlp` a multilayer perceptron, trained by `train/sklearn_<name>.py`. The other ONNX models have a column in the result files and a row in the Models section, and the table leaves them out. The result file names the training datasets of each model. A star marks an in-domain score: the model trained on the train part of that dataset, or the dataset holds a training treebank. An in-domain score is on a public test part that the model never saw, but it is not a held-out score.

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
- CINTIL corpora: `cintil-definitions`, `cintil-upos` and `cintil-corpus` are for evaluation only. The runner scores one sentence in 3 (`cintil-definitions`) or in 10 (`cintil-upos`, `cintil-corpus`), which gives about 100 000 tokens each. `cintil-upos` holds a contraction ("ao") as one token with the tag of its first word. A check by sentence text (sentences of 15 characters or more) found that 63% of the `cintil-upos` sample and 10% of the `cintil-corpus` sample also occur in a split of the UD CINTIL treebank, and none of the `cintil-definitions` sample does. A model that trained on UD CINTIL has seen those sentences.
- Run: the benchmark workflow `.github/workflows/benchmark.yml` scores one folder of `TigreGotico/tugatagger-models` on the datasets and uploads the result files and the speed and size rows. `python -m benchmarks.run` writes the result files, and `python -m benchmarks.report` writes this page. A run replaces the columns it measures and keeps the other columns of the file, so `--engine spacy` updates one column. An engine that no run measured since it was added has no `surface_accuracy`.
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

[← Advanced](advanced.md) · [Home](index.md) · [Homograph benchmark →](bifonia.md)
"""


def main():
    results = read_results()
    PAGE.write_text(render(results), encoding="utf-8")
    print(f"{len(results)} result files -> {PAGE}")


if __name__ == "__main__":
    main()
