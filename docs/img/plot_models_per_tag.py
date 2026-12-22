"""Draw models-per-tag.png: recall of each UPOS on pud, pprincipe and cintil. Run from the repository root."""
from models_common import figure, short


def draw(fig, theme, data, colour):
    ax = fig.subplots()
    tags = data["tags"]
    ys = range(len(tags))
    for model in data["models"]:
        ax.scatter([data["recall"][model][t] for t in tags], ys, s=45, color=colour[model], label=short(model), zorder=3)
    ax.set_yticks(ys, [f"{t} ({data['tokens'][t]:,})" for t in tags])
    ax.invert_yaxis()
    ax.set_xlabel("Recall on the gold tag (%), pud, pprincipe and cintil pooled")
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)


if __name__ == "__main__":
    figure("models-per-tag", draw, width=9.0, height=6.5)
