"""Draw models-domain.png: accuracy on trained-on datasets and on the four fair sets, per model. Run from the repository root."""
from models_common import figure, short


def draw(fig, theme, data, colour):
    ax = fig.subplots()
    order = sorted(data["models"], key=lambda m: -data["out_of_domain"][m])
    for y, model in enumerate(order):
        ax.barh(y - 0.2, data["out_of_domain"][model], height=0.38, color=colour[model])
        ax.text(data["out_of_domain"][model] + 0.3, y - 0.2, f"{data['out_of_domain'][model]:.1f}", va="center", fontsize=8, color=theme["text"])
        inside = data["in_domain"][model]
        if inside is None:
            ax.text(60.5, y + 0.2, "no training data", va="center", fontsize=8, color=theme["muted"])
            continue
        ax.barh(y + 0.2, inside, height=0.38, color=colour[model], alpha=0.4)
        ax.text(inside + 0.3, y + 0.2, f"{inside:.1f}", va="center", fontsize=8, color=theme["text"])
    ax.set_yticks(range(len(order)), [short(m) for m in order])
    ax.invert_yaxis()
    ax.set_xlim(60, 100)
    ax.set_xlabel("Macro UPOS accuracy (%), axis starts at 60")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=theme["muted"], label="four fair sets (never seen)"),
                       Patch(color=theme["muted"], alpha=0.4, label="datasets it trained on (public test parts)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, ncols=2)

if __name__ == "__main__":
    figure("models-domain", draw, width=9.0, height=5.0)
