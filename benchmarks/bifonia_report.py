"""Make benchmarks/results/bifonia/table.md and docs/img/bifonia-homograph.png from the result files of `benchmarks.bifonia`."""
import json
import sys
from collections import Counter
from pathlib import Path

from benchmarks.bifonia import RESULTS, SETS
from benchmarks.datasets import DATASETS
from train.data import bifonia_sentences

ROOT = Path(__file__).parent.parent
IMG = ROOT / "docs" / "img"
# synth "sample" is the ranking part: every system scores the same rows. synth "test" is the whole test file, scored by the systems that are not slow.
PARTS = (("bifonia-synth", "sample"), ("bifonia-synth", "test"), ("bifonia-wild", "test"), ("bifonia-wild", "all"),
         ("bifonia-gold", "test"), ("bifonia-gold", "all"))


def read():
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*.json")) if not p.name.startswith("sample-")]
    return sorted(results, key=lambda r: -r["sets"]["bifonia-synth"]["sample"]["homograph"]["accuracy"])


def cell(value):
    return "n/a" if value is None else f"{value:.2f}"


def table(results):
    head = ("| System | Set | Part | Sentences | Tokens | UPOS acc. | Homograph rows | Homograph | Homograph, first word | "
            "Homograph, other words |")
    lines = [head, "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        for name, part in PARTS:
            if part not in r["sets"][name]:
                continue
            s = r["sets"][name][part]
            h = s["homograph"]
            lines.append(f"| {r['system']} | {name} | {part} | {s['sentences']} | {s['tokens']} | "
                         f"{cell(s['accuracy'])} | {h['rows']} | {cell(h['accuracy'])} | "
                         f"{cell(h['first_accuracy'])} ({h['first_rows']}) | {cell(h['other_accuracy'])} ({h['other_rows']}) |")
    return "\n".join(lines)


def plot_data(results):
    return {r["system"]: {name: r["sets"][name]["sample" if name == "bifonia-synth" else "test"]["homograph"]["accuracy"] for name in SETS} for r in results}


def draw(fig, theme, data):
    ax = fig.subplots()
    systems = list(data)[::-1]  # best on the synth sample at the top
    height = 0.8 / len(SETS)
    for k, name in enumerate(SETS):
        ax.barh([i + (k - 1) * height for i in range(len(systems))], [data[s][name] for s in systems], height,
                color=theme["series"][k], label=name)
    ax.set_yticks(range(len(systems)), systems, fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Homograph score (%). synth: the same 4,842 homograph rows for every system")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncols=3, fontsize=8)
    ax.set_title("Tag of the homograph in the pos of its row, by system and set")


def dataset_files(results):
    """benchmarks/results/<set>.json: the license, split and variety of each set, and the scores of each system.

    `homograph_pos` counts the homograph rows of the test part (and of the synth sample) by the `pos` of the row.
    The key is `systems`, not `engines`: benchmarks.report reads `engines` for the dataset table of the docs.
    """
    for name in SETS:
        ds = DATASETS[name]
        parts = {"test": bifonia_sentences(ds)["test"]}
        if name == "bifonia-synth":
            ids = set(json.loads((RESULTS / "sample-synth-test.json").read_text(encoding="utf-8"))["ids"])
            parts["sample"] = [s for s in parts["test"] if s.sent_id in ids]
        pos = {part: dict(sorted(Counter(s.pos for s in rows if s.homograph >= 0).items())) for part, rows in parts.items()}
        out = {"dataset": name, "license": ds.license, "split": ds.split, "variety": ds.variety,
               "variety_evidence": ds.variety_evidence, "urls": list(ds.urls), "homograph_pos": pos,
               "systems": {r["system"]: r["sets"][name] for r in results}}
        (ROOT / "benchmarks" / "results" / f"{name}.json").write_text(
            json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def check():
    """Compare every cell of table.md with the result files, recomputing the accuracy from the counts."""
    results = {r["system"]: r for r in read()}
    cells = 0
    for line in (RESULTS / "table.md").read_text(encoding="utf-8").splitlines()[2:]:
        system, name, part, sentences, tokens, acc, rows, hom, first, other = [c.strip() for c in line.strip("|").split("|")]
        s = json.loads((RESULTS / f"{results[system]['system'].replace(':', '-')}.json").read_text(encoding="utf-8"))["sets"][name][part]
        h = s["homograph"]
        pct = lambda hit, n: f"{100 * hit / n:.2f}"
        want = [str(s["sentences"]), str(s["tokens"]), pct(s["correct"], s["tokens"]), str(h["rows"]), f"{h['accuracy']:.2f}",
                f"{h['first_accuracy']:.2f} ({h['first_rows']})", f"{h['other_accuracy']:.2f} ({h['other_rows']})"]
        assert [sentences, tokens, acc, rows, hom, first, other] == want, (system, name, part)
        assert h["first_rows"] + h["other_rows"] == h["rows"]
        mix = (h["first_accuracy"] * h["first_rows"] + h["other_accuracy"] * h["other_rows"]) / h["rows"]
        assert abs(mix - h["accuracy"]) < 0.01, (system, name, part, mix, h["accuracy"])
        cells += 7
    print(f"{cells} cells of {len(results)} systems match the result files")


def report():
    sys.path.insert(0, str(IMG))
    from plot_style import save

    results = read()
    (RESULTS / "table.md").write_text(table(results) + "\n", encoding="utf-8")
    dataset_files(results)
    save(str(IMG / "bifonia-homograph"), draw, plot_data(results), width=8.0, height=0.34 * len(results) + 1.6)
    check()
    print(f"{len(results)} result files -> {RESULTS / 'table.md'} and {IMG / 'bifonia-homograph.png'}")
