"""Draw models-speed.png: macro accuracy against tokens per second. Run from the repository root."""
from models_common import annotate_best, figure, family_legend


def draw(fig, theme, data, colour):
    ax = fig.subplots()
    models = data["models"]
    for model, v in models.items():
        ax.scatter(v["tokens_per_second"], v["accuracy"], s=80 if model in data["best"] else 40, color=colour[model],
                   facecolor=colour[model] if v["ranked"] else theme["surface"], linewidth=1.8, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Speed on raw text (tokens per second, log scale, one core)")
    ax.set_ylabel("Macro UPOS accuracy (%)")
    ax.margins(x=0.15, y=0.12)
    family_legend(ax, data["family"].values(), loc="lower right", fontsize=8, ncols=2)
    ax.set_title("Large dots: best of the family. Hollow dots: trained on a fair set (macro of 14 datasets)", fontsize=9, loc="left")
    annotate_best(fig, ax, data, "tokens_per_second")


if __name__ == "__main__":
    figure("models-speed", draw, height=5.0)
