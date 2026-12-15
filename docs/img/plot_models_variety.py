"""Draw models-variety.png: accuracy on pt-PT and pt-BR sentences, per model. Run from the repository root."""
from models_common import figure, short


def draw(fig, theme, data, colour):
    axes = fig.subplots(1, len(data["datasets"]), sharey=True)
    first = data["datasets"][0]
    order = sorted(data["models"], key=lambda m: -sum(data["accuracy"][m][first].values()))
    for ax, name in zip(axes, data["datasets"]):
        for y, model in enumerate(order):
            pt, br = (data["accuracy"][model][name][v] for v in data["varieties"])
            ax.plot([pt, br], [y, y], color=colour[model], linewidth=2, zorder=2)
            ax.scatter([pt], [y], s=60, marker="o", color=colour[model], zorder=3)
            ax.scatter([br], [y], s=60, marker="s", color=colour[model], zorder=3)
        ax.set_yticks(range(len(order)), [short(m) + ("*" if data["in_domain"][m][name] else "") for m in order])
        ax.invert_yaxis()
        ax.set_title(name)
        ax.set_xlabel("UPOS accuracy (%)")
    axes[0].scatter([], [], s=60, marker="o", color=theme["muted"], label="pt-PT sentences")
    axes[0].scatter([], [], s=60, marker="s", color=theme["muted"], label="pt-BR sentences")
    axes[0].legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1.1))
    fig.supxlabel("* in-domain: the model or engine trained on this treebank", fontsize=8, color=theme["muted"])


if __name__ == "__main__":
    figure("models-variety", draw, width=9.0, height=4.6)
