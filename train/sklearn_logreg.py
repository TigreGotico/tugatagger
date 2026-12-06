"""Train a logistic-regression UPOS tagger on window-v1 features and export it to ONNX.

    python -m train.sklearn_logreg --out out/logreg [--treebank bosque gsd ...] [--dim 262144]
        [--grid] [--max-sentences N] [--repeat]

The model is linear in a one-hot of the hashed ids, so the ONNX graph gathers one weight
row per id, sums the rows of each token and adds the bias. The output directory follows
the contract of docs/onnx.md.
"""
from sklearn.linear_model import LogisticRegression, SGDClassifier

from train.common import export_linear, run

ALPHA = 1e-6
SGD_EPOCHS = 15
C_GRID = (0.5, 2.0, 8.0)


def candidates(args):
    """The default is one SGD model; `--grid` searches C of a full logistic regression."""
    if args.grid:
        return [LogisticRegression(C=c, max_iter=300, random_state=args.seed) for c in C_GRID]
    return [SGDClassifier(loss="log_loss", alpha=ALPHA, max_iter=SGD_EPOCHS, tol=None, random_state=args.seed)]


if __name__ == "__main__":
    run(__doc__, "out/logreg", 2 ** 18, candidates, export_linear)
