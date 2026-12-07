"""Draw models-datasets.png: UPOS accuracy of the best model of each family on every dataset. Run from the repository root."""
from models_common import figure, short


def draw(fig, theme, data, colour):
    from matplotlib.patches import Patch

    ax = fig.subplots()
    models, names = data["models"], data["datasets"]
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        xs = [j + (i - (len(models) - 1) / 2) * width for j in range(len(names))]
        for x, acc, inside in zip(xs, data["accuracy"][model], data["in_domain"][model]):
            ax.bar(x, acc, width=width * 0.92, color=colour[model], hatch="///" if inside else None,
                   edgecolor=theme["surface"] if inside else colour[model], linewidth=0)
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_ylim(55, 100)
    ax.set_ylabel("UPOS accuracy (%), axis starts at 55")
    ax.grid(axis="x", visible=False)
    handles = [Patch(color=colour[m], label=short(m)) for m in models]
    handles.append(Patch(facecolor=theme["muted"], hatch="///", edgecolor=theme["surface"], label="hatched: in-domain"))
    ax.legend(handles=handles, ncols=5, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)


if __name__ == "__main__":
    figure("models-datasets", draw, width=12.0, height=5.4)
