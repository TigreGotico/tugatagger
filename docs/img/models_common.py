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


ANGLES = [i * 15.0 for i in range(24)]
DISTANCES = (22, 38, 58, 84, 118, 160, 210, 270)


def annotate_best(fig, ax, data, xkey):
    """Label the best model of each family beside its own dot, joined by a thin line.

    Each label takes the free spot nearest to its dot: one that overlaps no dot, no earlier label and no legend,
    and stays inside the axes.
    """
    import math

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    scale = 1e6 if xkey == "size_bytes" else 1
    models = data["models"]
    to_px = lambda m: ax.transData.transform((models[m][xkey] / scale, models[m]["accuracy"]))  # noqa: E731
    dots = {m: to_px(m) for m in models}
    legend = ax.get_legend().get_window_extent(renderer).expanded(1.05, 1.1)
    axes_box = ax.get_window_extent(renderer)
    placed = []
    for model in sorted(data["best"], key=lambda m: models[m][xkey]):
        best = None
        for dist in DISTANCES:
            for angle in ANGLES:
                dx, dy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
                note = ax.annotate(short(model), (models[model][xkey] / scale, models[model]["accuracy"]),
                                   textcoords="offset points", xytext=(dx * dist / 2, dy * dist / 2),
                                   ha="left" if dx > 0.3 else "right" if dx < -0.3 else "center",
                                   va="bottom" if dy > 0.3 else "top" if dy < -0.3 else "center",
                                   color=LIGHT["text"], fontsize=8)
                box = note.get_window_extent(renderer).expanded(1.06, 1.2)
                hits = sum(box.x0 - 8 < x < box.x1 + 8 and box.y0 - 8 < y < box.y1 + 8 for other_model, (x, y) in dots.items() if other_model != model)
                hits += sum(box.overlaps(other) for other in placed) + box.overlaps(legend)
                hits += 5 * (box.x0 < axes_box.x0 or box.x1 > axes_box.x1 or box.y0 < axes_box.y0 or box.y1 > axes_box.y1)
                score = hits * 100 + dist
                if best is None or score < best[0]:
                    if best:
                        best[1].remove()
                    best = (score, note, box, (dx, dy, dist))
                else:
                    note.remove()
            if best and best[0] < 100:
                break
        placed.append(best[2])
        note = best[1]
        note.set_text("")
        ax.annotate(short(model), (models[model][xkey] / scale, models[model]["accuracy"]), textcoords="offset points",
                    xytext=note.xyann, ha=note.get_ha(), va=note.get_va(), color=LIGHT["text"], fontsize=8,
                    arrowprops={"arrowstyle": "-", "color": LIGHT["muted"], "linewidth": 0.6, "shrinkA": 2, "shrinkB": 5})
