"""Shared helpers of the plot_models_*.py scripts. Run each script from the repository root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmarks.report import FIGURE_DATA, model_labels, read_results, short  # noqa: E402
from plot_style import LIGHT, save  # noqa: E402

__all__ = ["LIGHT", "colours", "figure", "short"]


def colours(results):
    """One colour per model, by the family order of the Models section, so a model keeps its colour in every figure."""
    return dict(zip(model_labels(results), LIGHT["series"]))


def figure(name, draw, width=7.0, height=3.6):
    """Write docs/img/<name>.json and .png. draw(fig, theme, data, colour) builds the plot."""
    results = read_results()
    colour = colours(results)
    save(f"docs/img/{name}", lambda fig, theme, data: draw(fig, theme, data, colour), FIGURE_DATA[name](results),
         width=width, height=height)
