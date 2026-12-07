"""Draw models-raw.png: accuracy on gold words and on raw text, per model and dataset. Run from the repository root."""
from models_common import figure, short


def draw(fig, theme, data, colour):
    ax = fig.subplots()
    models, names = data["models"], data["datasets"]
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        for j, name in enumerate(names):
            x = j + (i - (len(models) - 1) / 2) * width
            gold, raw = data["gold"][model][name], data["raw"][model][name]
            ax.plot([x, x], [raw, gold], color=colour[model], linewidth=2, zorder=2)
            ax.scatter([x], [gold], s=22, color=colour[model], zorder=3)
            ax.scatter([x], [raw], s=22, facecolor=theme["surface"], edgecolor=colour[model], linewidth=1.5, zorder=3)
    ax.set_xticks(range(len(names)), [n + ("*" if any(data["in_domain"][m][n] for m in models) else "") for n in names],
                  rotation=35, ha="right")
    ax.set_ylim(60, 100)
    ax.set_ylabel("UPOS accuracy (%), axis starts at 60")
    ax.grid(axis="x", visible=False)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], marker="o", linestyle="", color=colour[m], label=short(m)) for m in models]
    handles += [Line2D([], [], marker="o", linestyle="", color=theme["muted"], label="gold words"),
                Line2D([], [], marker="o", linestyle="", markerfacecolor=theme["surface"], color=theme["muted"], label="raw text")]
    ax.legend(handles=handles, ncols=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    fig.supxlabel("* in-domain for at least one of the models", fontsize=8, color=theme["muted"])


if __name__ == "__main__":
    figure("models-raw", draw, width=11.0, height=5.0)
