"""Steps that every training script shares: features, the fit and score loop, the model directory."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from scipy import sparse
from sklearn.base import clone

from benchmarks.datasets import DATASETS
from train.data import SEED, build, split
from tugatagger.features import WINDOW_V1_SLOTS, window_v1


def featurize(examples, dim):
    """(ids [n_tokens, 20], tags) for a list of (words, tags)."""
    ids = np.concatenate([window_v1(words, dim) for words, _ in examples])
    tags = [t for _, tags in examples for t in tags]
    return ids, tags


def one_hot(ids, dim):
    """Sparse [n_tokens, dim] counts; a repeated id in a row counts twice, as the ONNX sum does."""
    n = ids.shape[0]
    rows = np.repeat(np.arange(n), ids.shape[1])
    return sparse.csr_matrix((np.ones(ids.size, np.float32), (rows, ids.ravel())), shape=(n, dim))


def accuracy(pred, gold):
    return round(100 * float(np.mean(np.asarray(pred) == np.asarray(gold))), 2)


def save_onnx(nodes, name, tensors, n_labels, path: Path):
    """Write a graph from `features` [n, 20] int64 to `logits` [n, n_labels]. `tensors` are {name: array}."""
    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info("features", TensorProto.INT64, [None, WINDOW_V1_SLOTS])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, n_labels])],
        [numpy_helper.from_array(a, k) for k, a in tensors.items()],
    )
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx_model.ir_version = 8
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(path / "model.onnx"))


def export_linear(model, dim, path: Path):
    """Logits are the summed weight rows of the ids plus the bias, for any sklearn linear classifier."""
    weights = model.coef_.T.astype(np.float32)  # [dim, n_labels]
    save_onnx(
        [helper.make_node("Gather", ["W", "features"], ["rows"], axis=0),
         helper.make_node("ReduceSum", ["rows", "axes"], ["summed"], keepdims=0),
         helper.make_node("Add", ["summed", "b"], ["logits"])],
        "window_v1_linear",
        {"W": weights, "b": model.intercept_.astype(np.float32), "axes": np.array([1], np.int64)},
        weights.shape[1], path)


def run(description, default_out, default_dim, candidates, export, fit=None, extra_params=None, add_args=None):
    """Train, score, export and check one model.

    `candidates(args)` lists the estimators to try, `export(model, dim, path)` writes model.onnx,
    `fit(model, x, y, x_dev, y_dev)` replaces `model.fit(x, y)` and `extra_params(model)` adds to the feature params and `add_args(parser)` adds options.
    """
    fit = fit or (lambda model, x, y, x_dev, y_dev: model.fit(x, y))
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, default=Path(default_out))
    parser.add_argument("--treebank", nargs="+", default=["bosque"])
    parser.add_argument("--dim", type=int, default=default_dim)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--grid", action="store_true", help="search a small grid on the dev split")
    parser.add_argument("--max-sentences", type=int, help="cut each split to N sentences, for a smoke test")
    parser.add_argument("--repeat", action="store_true", help="fit twice and assert the same dev score")
    if add_args:
        add_args(parser)
    args = parser.parse_args()
    start = time.time()

    train, dev, report = build(tuple(args.treebank), args.seed)
    print(f"train sentences in {report['train_in']}, out {report['train_out']}; dropped {report['dropped_by_dataset']}")
    test = split(args.treebank[0], "test")
    if args.max_sentences:
        train, dev, test = (part[:args.max_sentences] for part in (train, dev, test))
    x_train, y_train = featurize(train, args.dim)
    x_dev, y_dev = featurize(dev, args.dim)
    x_test, y_test = featurize(test, args.dim)
    print(f"tokens: train {len(y_train)}, dev {len(y_dev)}, test {len(y_test)}")

    x_train_1h, x_dev_1h = one_hot(x_train, args.dim), one_hot(x_dev, args.dim)
    best = None
    for model in candidates(args):
        fit(model, x_train_1h, y_train, x_dev_1h, y_dev)
        score = accuracy(model.predict(x_dev_1h), y_dev)
        print(f"{model}: dev UPOS {score}")
        if best is None or score > best[0]:
            best = (score, model)
    dev_score, model = best
    if args.repeat:
        again = clone(model)
        fit(again, x_train_1h, y_train, x_dev_1h, y_dev)
        score = accuracy(again.predict(x_dev_1h), y_dev)
        print(f"repeat with seed {args.seed}: dev UPOS {score}")
        assert score == dev_score
    sk_test = model.predict(one_hot(x_test, args.dim))
    test_score = accuracy(sk_test, y_test)
    train_seconds = round(time.time() - start, 1)
    print(f"selected {model}: dev UPOS {dev_score}, test UPOS {test_score}, {train_seconds} s")

    args.out.mkdir(parents=True, exist_ok=True)
    export(model, args.dim, args.out)
    labels = [str(label) for label in model.classes_]
    session = ort.InferenceSession(str(args.out / "model.onnx"), providers=["CPUExecutionProvider"])
    onnx_test = np.asarray(labels)[session.run(["logits"], {"features": x_test})[0].argmax(axis=1)]
    match = accuracy(onnx_test, sk_test)
    print(f"ONNX == sklearn on {len(sk_test)} test tokens: {match}%")
    assert match == 100.0

    config = {
        "labels": labels,
        "features": {"name": "window-v1", "params": {"dim": args.dim, **(extra_params(model) if extra_params else {})}},
        "trained_on": {"ud_release": report["ud_release"], "treebanks": report["treebanks"],
                       "split": "train", "selection": f"dev split of {args.treebank[0]}", "seed": args.seed,
                       "sentences": report["train_out"], "tokens": len(y_train),
                       "removed_benchmark_sentences": report["dropped_by_dataset"],
                       "model": f"sklearn {model}", "train_seconds": train_seconds},
        "metrics": {"upos_dev": dev_score, f"upos_test_{args.treebank[0]}": test_score},
        "data_terms": {name: DATASETS[name].license for name in report["treebanks"]},
    }
    (args.out / "tagger.json").write_text(json.dumps(config, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
