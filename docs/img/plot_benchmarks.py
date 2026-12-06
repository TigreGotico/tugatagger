"""Draw benchmarks.png and benchmarks-feats.png from benchmarks/results/*.json. Run from the repository root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmarks.report import FIGURE, FIGURE_FEATS, feats_figure_data, figure_data, read_results  # noqa: E402
from plot_style import save  # noqa: E402


def draw(fig, theme, data):
    ax = fig.subplots()
    engines, datasets = data["engines"], data["datasets"]
    height = 0.8 / len(engines)
    for i, engine in enumerate(engines):
        ys = [j + (i - (len(engines) - 1) / 2) * height for j in range(len(datasets))]
        ax.barh(ys, [data["accuracy"][d][i] for d in datasets], height=height,
                color=theme["series"][i], label=engine)
    ax.set_yticks(range(len(datasets)), datasets)
    ax.invert_yaxis()
    ax.set_xlim(40, 100)
    ax.set_xlabel("UPOS accuracy (%)")
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0))


def draw_feats(fig, theme, data):
    """Accuracy of the last FEATS engine on each feature, one bar group per dataset."""
    ax = fig.subplots()
    engine = data["engines"][-1]
    features, datasets = data["features"], data["datasets"]
    height = 0.8 / len(features)
    for i, feature in enumerate(features):
        ys = [j + (i - (len(features) - 1) / 2) * height for j in range(len(datasets))]
        ax.barh(ys, [data["by_feature"][d][engine][i] or 0 for d in datasets], height=height,
                color=theme["series"][i], label=feature)
    ax.set_yticks(range(len(datasets)), datasets)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"Accuracy of {engine} on the gold tokens that have the feature (%)")
    ax.legend(ncols=6, loc="lower left", bbox_to_anchor=(0, 1.0))


if __name__ == "__main__":
    results = read_results()
    save(FIGURE, draw, figure_data(results), height=11.0)
    save(FIGURE_FEATS, draw_feats, feats_figure_data(results), height=5.0)
