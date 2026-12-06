"""Draw models-size.png: fair-set accuracy against model size on disk. Run from the repository root."""
from models_common import figure, short


def draw(fig, theme, data, colour):
    ax = fig.subplots()
    models = {m: v for m, v in data["models"].items() if v["size_bytes"] is not None}
    for model, v in models.items():
        ax.scatter(v["size_bytes"] / 1e6, v["accuracy"], s=70, color=colour[model], zorder=3)
    for k, model in enumerate(sorted(models, key=lambda m: models[m]["size_bytes"])):
        dy = 9 if k % 2 == 0 else -14
        ax.annotate(short(model), (models[model]["size_bytes"] / 1e6, models[model]["accuracy"]),
                    textcoords="offset points", xytext=(6, dy), color=theme["text"], fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Size on disk (MB, log scale)")
    ax.set_ylabel("Macro UPOS accuracy on the four fair sets (%)")
    ax.margins(x=0.15, y=0.12)
    missing = [short(m) for m, v in data["models"].items() if v["size_bytes"] is None]
    if missing:
        ax.text(0.01, 0.01, f"Size not measured: {', '.join(missing)}", transform=ax.transAxes, color=theme["muted"], fontsize=8)


if __name__ == "__main__":
    figure("models-size", draw, height=4.6)
