"""Draw benchmarks.svg from benchmarks/results/*.json. Run from the repository root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmarks.report import FIGURE, figure_data, read_results  # noqa: E402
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


if __name__ == "__main__":
    save(FIGURE, draw, figure_data(read_results()), height=11.0)
