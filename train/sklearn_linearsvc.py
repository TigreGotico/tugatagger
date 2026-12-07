"""Train a linear SVM UPOS tagger on window-v1 features and export it to ONNX.

    python -m train.sklearn_linearsvc --out out/linearsvc [--sources ...] [--exclude ...] [--balance sqrt]
        [--dim 262144] [--quantize int16] [--grid] [--max-sentences N] [--repeat]

The features are those of `sklearn_logreg`. The decision function of each label is the logit,
and the ONNX graph is the linear graph of that script.
"""
from sklearn.svm import LinearSVC

from train.common import export_linear, run

C = 0.1
C_GRID = (0.03, 0.1, 0.3, 1.0)


def candidates(args):
    """The default is one LinearSVC; `--grid` searches its C on dev."""
    return [(args.dim, LinearSVC(C=c, random_state=args.seed)) for c in (C_GRID if args.grid else (C,))]


if __name__ == "__main__":
    run(__doc__, "out/linearsvc", 2 ** 18, candidates, export_linear)
