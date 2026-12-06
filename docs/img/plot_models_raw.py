"""Draw models-raw.png: accuracy on gold words and on raw text, per model. Run from the repository root."""
from models_common import figure, short


def draw(fig, theme, data, colour):
    axes = fig.subplots(1, len(data["datasets"]), sharey=True)
    order = sorted(data["models"], key=lambda m: -data["raw"][m]["pud"])
    for ax, name in zip(axes, data["datasets"]):
        for y, model in enumerate(order):
            gold, raw = data["gold"][model][name], data["raw"][model][name]
            ax.plot([raw, gold], [y, y], color=colour[model], linewidth=2, zorder=2)
            ax.scatter([gold], [y], s=60, color=colour[model], zorder=3)
            ax.scatter([raw], [y], s=60, facecolor=theme["surface"], edgecolor=colour[model], linewidth=2, zorder=3)
        ax.set_yticks(range(len(order)), [short(m) + ("*" if data["in_domain"][m][name] else "") for m in order])
        ax.invert_yaxis()
        ax.set_title(name + (" (* in-domain)" if any(data["in_domain"][m][name] for m in order) else ""))
        ax.set_xlabel("UPOS accuracy (%)")
    axes[0].scatter([], [], s=60, color=theme["muted"], label="gold words")
    axes[0].scatter([], [], s=60, facecolor=theme["surface"], edgecolor=theme["muted"], linewidth=2, label="raw text")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1))


if __name__ == "__main__":
    figure("models-raw", draw, width=9.0, height=4.6)
