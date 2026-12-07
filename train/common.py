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

from benchmarks.datasets import DATASETS, UD_RELEASE
from train.data import add_args as data_args, build, chosen, in_domain, restricted, table, weights
from importlib.metadata import version

from tugatagger.features import SPEC_PACKAGES, SPEC_SLOTS, get_spec


def featurize(examples, dim, spec="window-v1"):
    """(ids [n_tokens, slots], tags) for a list of (words, tags). A token with no UPOS gives no row."""
    if not examples:
        return np.zeros((0, SPEC_SLOTS[spec]), np.int64), []
    extract = get_spec(spec)
    ids = np.concatenate([extract(words, dim) for words, _ in examples])
    tags = [t for _, tags in examples for t in tags]
    keep = np.array([t is not None for t in tags])
    return ids[keep], [t for t in tags if t is not None]


def one_hot(ids, dim):
    """Sparse [n_tokens, dim] counts; a repeated id in a row counts twice, as the ONNX sum does."""
    n = ids.shape[0]
    rows = np.repeat(np.arange(n), ids.shape[1])
    return sparse.csr_matrix((np.ones(ids.size, np.float32), (rows, ids.ravel())), shape=(n, dim))


def accuracy(pred, gold):
    return round(100 * float(np.mean(np.asarray(pred) == np.asarray(gold))), 2)


def save_onnx(nodes, name, tensors, n_labels, path: Path):
    """Write a graph from `features` [n, slots] int64 to `logits` [n, n_labels]. `tensors` are {name: array}."""
    graph = helper.make_graph(
        nodes, name,
        [helper.make_tensor_value_info("features", TensorProto.INT64, [None, None])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [None, n_labels])],
        [numpy_helper.from_array(a, k) for k, a in tensors.items()],
    )
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx_model.ir_version = 8
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(path / "model.onnx"))


def export_linear(model, dim, path: Path, quantize="none"):
    """Logits are the summed weight rows of the ids plus the bias, for any sklearn linear classifier.

    With `quantize="int16"` W is stored as int16 with one float32 scale, max|W| / 32767. The graph casts the
    gathered rows to float32, sums them, and multiplies the sum by the scale. Returns the scale, or None.
    """
    weights = model.coef_.T.astype(np.float32)  # [dim, n_labels]
    bias = model.intercept_.astype(np.float32)
    axes = np.array([1], np.int64)
    n_labels = weights.shape[1]
    if quantize == "none":
        save_onnx(
            [helper.make_node("Gather", ["W", "features"], ["rows"], axis=0),
             helper.make_node("ReduceSum", ["rows", "axes"], ["summed"], keepdims=0),
             helper.make_node("Add", ["summed", "b"], ["logits"])],
            "window_v1_linear", {"W": weights, "b": bias, "axes": axes}, n_labels, path)
        return None
    scale = np.float32(np.abs(weights).max() / 32767)
    quantized = np.round(weights / scale).astype(np.int16)
    save_onnx(
        [helper.make_node("Gather", ["W", "features"], ["rows"], axis=0),
         helper.make_node("Cast", ["rows"], ["rows_f"], to=TensorProto.FLOAT),
         helper.make_node("ReduceSum", ["rows_f", "axes"], ["summed"], keepdims=0),
         helper.make_node("Mul", ["summed", "scale"], ["scaled"]),
         helper.make_node("Add", ["scaled", "b"], ["logits"])],
        "window_v1_linear_int16", {"W": quantized, "scale": np.array(scale, np.float32), "b": bias, "axes": axes},
        n_labels, path)
    return float(scale)


class Pool:
    """The features of one `Data` at one dim: pooled train rows with sample weights, dev and test per dataset."""

    def __init__(self, data, dim, balance, spec="window-v1"):
        self.dim = dim
        start = time.time()
        train = {name: featurize(exs, dim, spec) for name, exs in data.train.items()}
        self.weights = weights({name: len(y) for name, (_, y) in train.items()}, balance)
        used = [name for name in train if train[name][1]]
        self.x = one_hot(np.concatenate([train[name][0] for name in used]), dim)
        self.y = [t for name in used for t in train[name][1]]
        self.w = np.concatenate([np.full(len(train[name][1]), self.weights[name], np.float32) for name in used])
        self.dev = {name: (one_hot(ids, dim), y) for name, exs in data.dev.items()
                    for ids, y in [featurize(exs, dim, spec)] if y}
        self.test = {name: featurize(exs, dim, spec) for name, exs in data.test.items()}
        self.test = {name: v for name, v in self.test.items() if v[1]}
        self.seconds = round(time.time() - start, 1)

    def dev_scores(self, model):
        return {name: accuracy(model.predict(x), y) for name, (x, y) in self.dev.items()}


def macro(scores):
    return round(float(np.mean(list(scores.values()))), 2)


def micro(scores, parts):
    total = sum(len(parts[name][1]) for name in scores)
    return round(sum(scores[name] * len(parts[name][1]) for name in scores) / total, 2)


def run(description, default_out, default_dim, candidates, export, fit=None, add_args=None):
    """Train, score, export and check one model.

    `candidates(args)` lists (dim, estimator) pairs to try, `export(model, dim, path)` writes model.onnx,
    `fit(model, x, y, w, dev_score)` replaces `model.fit(x, y, sample_weight=w)`, where `dev_score(model)`
    is the macro dev UPOS, and `add_args(parser)` adds options.
    """
    fit = fit or (lambda model, x, y, w, dev_score: model.fit(x, y, sample_weight=w))
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--features", choices=sorted(SPEC_SLOTS), default="window-v1",
                        help="feature spec; morph-v1 needs tugamorph, lex-v1 needs tugamorph and tugalex")
    parser.add_argument("--out", type=Path, help=f"model directory (default {default_out}-<features>)")
    parser.add_argument("--dim", type=int, help=f"hash table size, a power of two; fixes the dim of a grid (default {default_dim})")
    parser.add_argument("--quantize", choices=("none", "int16"), default="none",
                        help="int16 stores the weights of a linear model as int16 with one float32 scale")
    parser.add_argument("--grid", action="store_true", help="search the grid of the script, select on macro dev UPOS")
    parser.add_argument("--repeat", action="store_true", help="fit twice and assert the same dev score")
    data_args(parser)
    if add_args:
        add_args(parser)
    args = parser.parse_args()
    args.out = args.out or Path(f"{default_out}-{args.features}")
    args.dim_given = args.dim is not None
    args.dim = args.dim or default_dim
    if args.dim < 2 or args.dim & (args.dim - 1):
        parser.error(f"--dim {args.dim} is not a power of two")
    if args.quantize != "none" and export is not export_linear:
        parser.error("--quantize works with the linear models only")
    start = time.time()

    data = build(chosen(args), args.seed, args.max_sentences)
    for name, why in data.skipped.items():
        print(f"skipped {name}: {why}")
    print(table(data))
    in_domain_sources = [name for name in data.sources if data.train[name]]

    pools, best = {}, None
    for dim, model in candidates(args):
        if dim not in pools:
            pools.clear()
            pools[dim] = Pool(data, dim, args.balance, args.features)
            print(f"dim {dim}: {pools[dim].x.shape[0]} train rows, {pools[dim].x.data.nbytes / 2 ** 20:.0f} MiB of one-hot values, featurized in {pools[dim].seconds} s")
        pool = pools[dim]
        fit(model, pool.x, pool.y, pool.w, lambda m: macro(pool.dev_scores(m)))
        scores = pool.dev_scores(model)
        print(f"dim {dim}, {model}: macro dev UPOS {macro(scores)}, micro {micro(scores, pool.dev)}")
        if best is None or macro(scores) > best[0]:
            best = (macro(scores), dim, model, scores)
    dev_macro, dim, model, dev_scores = best
    pool = pools.get(dim) or Pool(data, dim, args.balance, args.features)
    if args.repeat:
        again = clone(model)
        fit(again, pool.x, pool.y, pool.w, lambda m: macro(pool.dev_scores(m)))
        score = macro(pool.dev_scores(again))
        print(f"repeat with seed {args.seed}: macro dev UPOS {score}")
        assert score == dev_macro
    sk_test = {name: model.predict(one_hot(ids, dim)) for name, (ids, _) in pool.test.items()}
    test_scores = {name: accuracy(sk_test[name], y) for name, (_, y) in pool.test.items()}
    train_seconds = round(time.time() - start, 1)
    print(f"selected dim {dim}, {model}: macro dev UPOS {dev_macro}, {train_seconds} s")
    for name, score in test_scores.items():
        print(f"test UPOS {name}: {score}{' (in-domain)' if in_domain(name, in_domain_sources) else ''}")

    args.out.mkdir(parents=True, exist_ok=True)
    scale = export(model, dim, args.out, args.quantize) if args.quantize != "none" else export(model, dim, args.out)
    labels = [str(label) for label in model.classes_]
    session = ort.InferenceSession(str(args.out / "model.onnx"), providers=["CPUExecutionProvider"])
    for name, (ids, _) in pool.test.items():
        onnx_test = np.asarray(labels)[session.run(["logits"], {"features": ids})[0].argmax(axis=1)]
        agreement = accuracy(onnx_test, sk_test[name])
        # int16 weights move near-tied logits, so a few labels may flip.
        assert agreement >= (99.9 if args.quantize == "int16" else 100.0), (name, agreement)
    print(f"ONNX == sklearn on the test part of {len(pool.test)} datasets"
          + (" (at least 99.9 % of labels with int16 weights)" if args.quantize == "int16" else ""))

    nc = restricted(in_domain_sources)
    config = {
        "labels": labels,
        "dim": dim,
        "quantize": args.quantize,
        "scale": scale,
        "features": {"name": args.features, "params": {"dim": dim},
                     **{package: version(package) for package in SPEC_PACKAGES.get(args.features, ())}},
        "trained_on": {"ud_release": UD_RELEASE, "treebanks": in_domain_sources, "seed": args.seed,
                       "split": "train part of each dataset (train/data.py)", "selection": "macro dev UPOS over the datasets",
                       "variant": args.variant, "balance": args.balance, "weights": {k: round(v, 4) for k, v in pool.weights.items()},
                       "max_sentences": args.max_sentences, "skipped": data.skipped,
                       "datasets": data.rows, "tokens": len(pool.y),
                       "grid": [f"dim {d}, {m}" for d, m in candidates(args)] if args.grid else None,
                       "model": f"sklearn {model}", "train_seconds": train_seconds, "featurize_seconds": pool.seconds},
        "metrics": {"upos_dev_macro": dev_macro, "upos_dev_micro": micro(dev_scores, pool.dev),
                    "upos_dev": dev_scores,
                    "upos_test": {name: {"accuracy": score, "in_domain": in_domain(name, in_domain_sources)}
                                  for name, score in test_scores.items()}},
        "data_terms": {name: DATASETS[name].license for name in in_domain_sources},
        "non_commercial_note": (f"Trained on data with non-commercial or unverified commercial terms: {', '.join(nc)}. "
                                "Check those terms before any commercial use." if nc else None),
    }
    (args.out / "tagger.json").write_text(json.dumps(config, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
