"""Draw models-speed.png: fair-set accuracy against tokens per second. Run from the repository root."""
from models_common import figure, short


def draw(fig, theme, data, colour):
    ax = fig.subplots()
    models = data["models"]
    for model in data["order"]:
        ax.scatter(models[model]["tokens_per_second"], models[model]["accuracy"], s=70, color=colour[model], zorder=3)
    for k, model in enumerate(sorted(data["order"], key=lambda m: models[m]["tokens_per_second"])):
        dy = 9 if k % 2 == 0 else -14
        ax.annotate(short(model), (models[model]["tokens_per_second"], models[model]["accuracy"]),
                    textcoords="offset points", xytext=(6, dy), color=theme["text"], fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Speed on raw text (tokens per second, log scale, one core)")
    ax.set_ylabel("Macro UPOS accuracy on the four fair sets (%)")
    ax.margins(x=0.15, y=0.12)


if __name__ == "__main__":
    figure("models-speed", draw, height=4.6)
