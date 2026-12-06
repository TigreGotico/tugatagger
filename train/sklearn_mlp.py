"""Train an MLP UPOS tagger on window-v1 features and export it to ONNX.

    python -m train.sklearn_mlp --out out/mlp [--sources ...] [--exclude ...] [--balance sqrt]
        [--dim 65536] [--hidden 256] [--grid] [--max-sentences N] [--repeat]

The first layer is applied to the sparse one-hot of the hashed ids, so it is a sum of weight
rows, one per id: the ONNX graph gathers the rows, sums them, adds the bias, applies ReLU and
the output layer. The model trains one epoch at a time and keeps the epoch with the best macro dev score.
"""
import copy

import numpy as np
from onnx import helper
from sklearn.neural_network import MLPClassifier

from train.common import run, save_onnx

HIDDEN = 256
EPOCHS = 15
BATCH = 4096
PATIENCE = 2
LEARNING_RATE = 0.003
# (dim, hidden, learning rate). A dim of 2**18 with 512 units needs 1 GiB for each float64 copy of W1.
GRID = [(dim, hidden, lr) for dim in (2 ** 16, 2 ** 17) for hidden in (256, 512) for lr in (0.001, 0.003)]


def add_args(parser):
    parser.add_argument("--hidden", type=int, default=HIDDEN)


def candidates(args):
    grid = GRID if args.grid else [(args.dim, args.hidden, LEARNING_RATE)]
    return [(dim, MLPClassifier(hidden_layer_sizes=(hidden,), batch_size=BATCH, learning_rate_init=lr,
                                random_state=args.seed)) for dim, hidden, lr in grid]


def fit(model, x, y, w, dev_score):
    """One epoch per `partial_fit`. The model ends at its best epoch on macro dev UPOS."""
    classes = np.unique(y)
    best, bad = (-1.0, None), 0
    for epoch in range(EPOCHS):
        model.partial_fit(x, y, sample_weight=w, classes=classes)
        score = dev_score(model)
        print(f"epoch {epoch + 1}: macro dev UPOS {score}")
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
    run(__doc__, "out/mlp", 2 ** 16, candidates, export, fit, add_args)
