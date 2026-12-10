"""Make benchmarks/results/bifonia/table.md and docs/img/bifonia-homograph.png from the result files of `benchmarks.bifonia`."""
import json
import sys
from pathlib import Path

from benchmarks.datasets import DATASETS
from benchmarks.bifonia import RESULTS, SETS

ROOT = Path(__file__).parent.parent
IMG = ROOT / "docs" / "img"
PARTS = (("bifonia-synth", "test"), ("bifonia-wild", "test"), ("bifonia-wild", "all"), ("bifonia-gold", "test"), ("bifonia-gold", "all"))


def read():
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*.json"))]
    return sorted(results, key=lambda r: (r["system"] != "rules", r["system"] != "brill", r["system"]))


def cell(value):
    return "n/a" if value is None else f"{value:.2f}"


def table(results):
    head = ("| System | Set | Part | Sentences | Tokens | UPOS acc. | Homograph rows | Homograph | Homograph, first word | "
            "Homograph, other words |")
    lines = [head, "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        for name, part in PARTS:
            s = r["sets"][name][part]
            h = s["homograph"]
            note = " (sample)" if name == "bifonia-synth" and r["sampled_synth"] else ""
            lines.append(f"| {r['system']} | {name}{note} | {part} | {s['sentences']} | {s['tokens']} | "
                         f"{cell(s['accuracy'])} | {h['rows']} | {cell(h['accuracy'])} | "
                         f"{cell(h['first_accuracy'])} ({h['first_rows']}) | {cell(h['other_accuracy'])} ({h['other_rows']}) |")
    return "\n".join(lines)


def plot_data(results):
    return {r["system"]: {name: r["sets"][name]["test"]["homograph"]["accuracy"] for name in SETS} for r in results}


def draw(fig, theme, data):
    ax = fig.subplots()
    systems = list(data)[::-1]
    height = 0.8 / len(SETS)
    for k, name in enumerate(SETS):
        ax.barh([i + (k - 1) * height for i in range(len(systems))], [data[s][name] for s in systems], height,
                color=theme["series"][k], label=name)
    ax.set_yticks(range(len(systems)), systems, fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Homograph score on the test part (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncols=3, fontsize=8)
    ax.set_title("Tag of the homograph in the pos of its row, by system and set")


def dataset_files(results):
    """benchmarks/results/<set>.json: the license, split and variety of each set, and the scores of the test part.

    The key is `systems`, not `engines`: benchmarks.report reads `engines` for the dataset table of the docs.
    """
    for name in SETS:
        ds = DATASETS[name]
        out = {"dataset": name, "license": ds.license, "split": ds.split, "variety": ds.variety,
               "variety_evidence": ds.variety_evidence, "urls": list(ds.urls),
               "systems": {r["system"]: r["sets"][name]["test"] for r in results}}
        (ROOT / "benchmarks" / "results" / f"{name}.json").write_text(
            json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def report():
    sys.path.insert(0, str(IMG))
    from plot_style import save

    results = read()
    (RESULTS / "table.md").write_text(table(results) + "\n", encoding="utf-8")
    dataset_files(results)
    save(str(IMG / "bifonia-homograph"), draw, plot_data(results), width=8.0, height=0.34 * len(results) + 1.6)
    print(f"{len(results)} result files -> {RESULTS / 'table.md'} and {IMG / 'bifonia-homograph.png'}")
