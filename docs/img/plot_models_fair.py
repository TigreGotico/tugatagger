"""Draw models-fair.png: UPOS accuracy of each model on the four fair datasets. Run from the repository root."""
from models_common import figure, short


def draw(fig, theme, data, colour):
    ax = fig.subplots()
    order = sorted(data["models"], key=lambda m: -data["macro"][m])
    width = 0.8 / len(order)
    for i, model in enumerate(order):
        xs = [j + (i - (len(order) - 1) / 2) * width for j in range(len(data["datasets"]))]
        ax.bar(xs, [data["accuracy"][model][j] for j in range(len(data["datasets"]))], width=width * 0.92,
               color=colour[model], label=f"{short(model)} ({data['macro'][model]:.1f})")
    ax.set_xticks(range(len(data["datasets"])), data["datasets"])
    ax.set_ylim(60, 100)
    ax.set_ylabel("UPOS accuracy (%), axis starts at 60")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0), title="Model (macro of the four sets)",
              title_fontproperties={"weight": "normal"}, alignment="left", fontsize=8)


if __name__ == "__main__":
    figure("models-fair", draw, width=9.0, height=5.0)
