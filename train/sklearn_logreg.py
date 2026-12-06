"""Train a logistic-regression UPOS tagger on window-v1 features and export it to ONNX.

    python -m train.sklearn_logreg --out out/logreg [--sources ...] [--exclude ...] [--balance sqrt]
        [--dim 262144] [--quantize int16] [--grid] [--max-sentences N] [--repeat]

The model is linear in a one-hot of the hashed ids, so the ONNX graph gathers one weight
row per id, sums the rows of each token and adds the bias. The output directory follows
the contract of docs/onnx.md.
"""
from sklearn.linear_model import SGDClassifier

from train.common import export_linear, run

ALPHA = 1e-6
SGD_EPOCHS = 15
ALPHA_GRID = (1e-7, 3e-7, 1e-6, 3e-6)


def candidates(args):
    """One SGD model with log loss; `--grid` searches its L2 strength alpha (the inverse of C)."""
    return [(args.dim, SGDClassifier(loss="log_loss", alpha=a, max_iter=SGD_EPOCHS, tol=None, random_state=args.seed))
            for a in (ALPHA_GRID if args.grid else (ALPHA,))]


if __name__ == "__main__":
    run(__doc__, "out/logreg", 2 ** 18, candidates, export_linear)
