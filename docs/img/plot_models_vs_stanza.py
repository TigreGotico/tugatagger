"""Draw models-vs-stanza.png: recall of each UPOS for the best model and for Stanza. Run from the repository root."""
from models_common import figure, short


def draw(fig, theme, data, colour):
    ax = fig.subplots()
    tags = data["tags"]
    ys = range(len(tags))
    ours, stanza = data["model_recall"], data["stanza_recall"]
    for y, t in zip(ys, tags):
        ax.plot([stanza[t], ours[t]], [y, y], color=theme["grid"], linewidth=3, zorder=1)
    ax.scatter([stanza[t] for t in tags], ys, s=55, color=colour["stanza"], label="Stanza", zorder=3)
    ax.scatter([ours[t] for t in tags], ys, s=55, color=colour[data["model"]], label=short(data["model"]), zorder=3)
    ax.set_yticks(ys, [f"{t} ({data['tokens'][t]:,})" for t in tags])
    ax.invert_yaxis()
    ax.set_xlabel("Recall on the gold tag (%), pud, pprincipe and cintil pooled")
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(0, 1.0))


if __name__ == "__main__":
    figure("models-vs-stanza", draw, height=5.5)
