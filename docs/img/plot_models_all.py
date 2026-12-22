"""Draw models-all.png: every model by macro UPOS accuracy. Run from the repository root."""
from models_common import figure, family_legend, short


def draw(fig, theme, data, colour):
    ax = fig.subplots()
    models = data["models"]
    for y, model in enumerate(models):
        ranked = data["ranked"][model]
        ax.barh(y, data["macro"][model], height=0.75, color=colour[model], hatch=None if ranked else "///",
                edgecolor=colour[model] if ranked else theme["surface"], linewidth=0)
        ax.text(data["macro"][model] + 0.2, y, f"{data['macro'][model]:.1f}", va="center", fontsize=8, color=theme["text"])
    ax.set_yticks(range(len(models)), [short(m) + (" *" if m in data["best"] else "") for m in models])
    ax.invert_yaxis()
    ax.set_xlim(75, 100)
    ax.set_xlabel("Macro UPOS accuracy (%), axis starts at 75")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    hatched = Patch(facecolor=theme["muted"], hatch="///", edgecolor=theme["surface"],
                    label="hatched: trained on a fair set, macro of all 14 datasets")
    family_legend(ax, data["family"].values(), extra=[hatched], loc="upper center", bbox_to_anchor=(0.4, -0.09), fontsize=8, ncols=3)
    ax.set_title("* best of its family. Solid bars: macro of the four fair sets", fontsize=9, loc="left")


if __name__ == "__main__":
    figure("models-all", draw, width=8.0, height=7.0)
