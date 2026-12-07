"""Shared helpers of the plot_models_*.py scripts. Run each script from the repository root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmarks.report import FAMILY_NAMES, FAMILY_ORDER, FIGURE_DATA, read_results, short  # noqa: E402
from plot_style import LIGHT, save  # noqa: E402

__all__ = ["LIGHT", "FAMILY_NAMES", "family_legend", "figure", "short"]

FAMILY_COLOUR = dict(zip(FAMILY_ORDER, LIGHT["series"]))


def family_legend(ax, families, extra=(), **kwargs):
    """A legend with one patch for each family in `families`, in family order, then the `extra` handles."""
    from matplotlib.patches import Patch

    handles = [Patch(color=FAMILY_COLOUR[f], label=FAMILY_NAMES[f]) for f in FAMILY_ORDER if f in set(families)]
    ax.legend(handles=[*handles, *extra], **kwargs)


def figure(name, draw, width=7.0, height=3.6):
    """Write docs/img/<name>.json and .png. draw(fig, theme, data, colour) builds the plot.

    `colour` maps each model label to the colour of its family, so a family keeps its colour in every figure.
    """
    data = FIGURE_DATA[name](read_results())
    colour = {label: FAMILY_COLOUR[family] for label, family in data.get("family", {}).items()}
    save(f"docs/img/{name}", lambda fig, theme, d: draw(fig, theme, d, colour), data, width=width, height=height)


OFFSETS = [(8, 10, "left"), (8, -16, "left"), (-8, 10, "right"), (-8, -16, "right")]


def annotate_best(ax, data, xkey):
    """Label the best model of each family, with offsets that cycle so that labels of close points do not overlap."""
    models = data["models"]
    best = sorted(data["best"], key=lambda m: models[m][xkey])
    for k, model in enumerate(best):
        dx, dy, align = OFFSETS[k % len(OFFSETS)]
        ax.annotate(short(model), (models[model][xkey] / (1e6 if xkey == "size_bytes" else 1), models[model]["accuracy"]),
                    textcoords="offset points", xytext=(dx, dy), ha=align, color=LIGHT["text"], fontsize=8)
