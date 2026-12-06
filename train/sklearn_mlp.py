"""Train an MLP UPOS tagger on window-v1 features and export it to ONNX.

    python -m train.sklearn_mlp --out out/mlp [--treebank bosque gsd ...] [--dim 65536]
        [--hidden 256] [--grid] [--max-sentences N] [--repeat]

The first layer is applied to the sparse one-hot of the hashed ids, so it is a sum of weight
rows, one per id: the ONNX graph gathers the rows, sums them, adds the bias, applies ReLU and
the output layer. The model trains one epoch at a time and keeps the epoch with the best dev score.
"""
import copy

import numpy as np
from onnx import helper
from sklearn.neural_network import MLPClassifier

from train.common import accuracy, run, save_onnx

HIDDEN = 256
EPOCHS = 15
BATCH = 4096
PATIENCE = 2
HIDDEN_GRID = (128, 256, 512)


def add_args(parser):
    parser.add_argument("--hidden", type=int, default=HIDDEN)


def candidates(args):
    return [MLPClassifier(hidden_layer_sizes=(h,), batch_size=BATCH, learning_rate_init=0.003, random_state=args.seed)
            for h in (HIDDEN_GRID if args.grid else (args.hidden,))]


def fit(model, x, y, x_dev, y_dev):
    """One epoch per `partial_fit`. The model ends at its best epoch on dev."""
    classes = np.unique(y)
    best, bad = (-1.0, None), 0
    for epoch in range(EPOCHS):
        model.partial_fit(x, y, classes=classes)
        score = accuracy(model.predict(x_dev), y_dev)
        print(f"epoch {epoch + 1}: dev UPOS {score}")
        if score > best[0]:
            best, bad = (score, (copy.deepcopy(model.coefs_), copy.deepcopy(model.intercepts_))), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.coefs_, model.intercepts_ = best[1]


def export(model, dim, path):
    w1, w2 = (c.astype(np.float32) for c in model.coefs_)
    b1, b2 = (b.astype(np.float32) for b in model.intercepts_)
    save_onnx(
        [helper.make_node("Gather", ["W1", "features"], ["rows"], axis=0),
         helper.make_node("ReduceSum", ["rows", "axes"], ["summed"], keepdims=0),
         helper.make_node("Add", ["summed", "b1"], ["pre"]),
         helper.make_node("Relu", ["pre"], ["hidden"]),
         helper.make_node("MatMul", ["hidden", "W2"], ["out"]),
         helper.make_node("Add", ["out", "b2"], ["logits"])],
        "window_v1_mlp",
        {"W1": w1, "b1": b1, "W2": w2, "b2": b2, "axes": np.array([1], np.int64)},
        w2.shape[1], path)


if __name__ == "__main__":
    run(__doc__, "out/mlp", 2 ** 16, candidates, export, fit,
        lambda model: {"hidden": model.hidden_layer_sizes[0]}, add_args)
