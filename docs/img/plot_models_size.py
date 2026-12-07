"""Draw models-size.png: macro accuracy against model size on disk. Run from the repository root."""
from models_common import annotate_best, figure, family_legend


def draw(fig, theme, data, colour):
    ax = fig.subplots()
    models = data["models"]
    for model, v in models.items():
        ax.scatter(v["size_bytes"] / 1e6, v["accuracy"], s=80 if model in data["best"] else 40, color=colour[model],
                   facecolor=colour[model] if v["ranked"] else theme["surface"], linewidth=1.8, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Size on disk (MB, log scale)")
    ax.set_ylabel("Macro UPOS accuracy (%)")
    ax.margins(x=0.15, y=0.12)
    family_legend(ax, data["family"].values(), loc="lower right", fontsize=8, ncols=2)
    ax.set_title("Large dots: best of the family. Hollow dots: trained on a fair set (macro of 14 datasets)", fontsize=9, loc="left")
    annotate_best(fig, ax, data, "size_bytes")


if __name__ == "__main__":
    figure("models-size", draw, height=5.0)
