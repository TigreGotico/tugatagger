"""Train a nupyml sequence tagger on hashed features and export it to ONNX.

    python -m train.nupyml_taggers --model hashed-linear|crf|perceptron|memm|hmm --out out/nupyml-crf-morph-v1
        [--features window-v1|morph-v1|lex-v1] [--dim 262144] [--grid] [--quantize int16] [--repeat]

The sentences are the int64 id rows of the feature spec. A token with no UPOS is no training row, but it
stays in the feature window of its neighbours. `model.onnx` is the graph of `nupyml.export.to_onnx` and
holds the emissions. A model with a chain (crf, perceptron, memm, hmm) writes `decode`, `transitions`, `start`
and `end` to `tagger.json`; the memm has `decode: "viterbi-local"`. The hmm reads slot 0 as the word id, so its
graph first selects the word slot and the suffix and shape slots from the spec rows.
"""
import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
from nupyml.export import to_onnx
from nupyml.sequence import HashedLinearTagger, HMMTagger, LinearChainCRF, MEMM, StructuredPerceptron

from benchmarks.datasets import DATASETS, UD_RELEASE
from tugatagger.features import SPEC_PACKAGES, SPEC_SLOTS, get_spec
from tugatagger.onnx_engine import viterbi
from train.common import accuracy, macro
from train.data import add_args as data_args, build, chosen, in_domain, restricted, table, weights

# float32 graph against float64 `predict` can flip a near-tied label.
MIN_AGREEMENT = 99.9
PARITY_SENTENCES = 200

# Slots of the hmm: the word w0, then prefixes, suffixes and shape (window-v1), then the tugamorph analysis
# of w0 (morph-v1) and the tugalex class of w0 (lex-v1).
WINDOW_HMM = [3, *range(6, 15)]
MORPH_HMM = [*WINDOW_HMM, 21, *range(23, 30)]
HMM_SLOTS = {"window-v1": WINDOW_HMM, "morph-v1": MORPH_HMM, "lex-v1": [*MORPH_HMM, 32]}

DEFAULT_DIM = 2 ** 18
# Each model: the default candidate and the grid. The l2 of the CRF is per unit of sentence weight.
MODELS = {
    "hashed-linear": (HashedLinearTagger, {"l2": 1.0}, [{"l2": v} for v in (0.1, 0.3, 1.0, 3.0)]),
    "crf": (LinearChainCRF, {"solver": "adagrad", "l2": 1e-5, "max_iter": 10},
            [{"solver": "adagrad", "l2": v, "max_iter": 10} for v in (1e-6, 1e-5, 1e-4, 1e-3)]),
    "perceptron": (StructuredPerceptron, {"max_iter": 10}, [{"max_iter": v} for v in (5, 10, 20)]),
    "memm": (MEMM, {"l2": 1.0}, [{"l2": v} for v in (0.3, 1.0, 3.0)]),
    "hmm": (HMMTagger, {"alpha": 0.1}, [{"alpha": v} for v in (0.01, 0.1, 1.0)]),
}


def candidates(args):
    cls, default, grid = MODELS[args.model]
    return [dict(params) for params in (grid if args.grid else [default])]


def make(args, params, n_labels):
    cls = MODELS[args.model][0]
    extra = {} if cls is HMMTagger else {"random_state": args.seed}
    return cls(**params, n_features=args.dim, n_labels=n_labels, **extra)


def encode(examples, labels, spec, dim):
    """[(spec id rows [T, slots], gold ids, tagged mask)] for the sentences with a tagged token.

    A gold tag that no training sentence has gets id -1, which no prediction equals."""
    index = {label: i for i, label in enumerate(labels)}
    extract = get_spec(spec)
    out = []
    for words, tags in examples:
        if not words or all(t is None for t in tags):
            continue
        ids = extract(words, dim)
        keep = np.array([t is not None for t in tags])
        gold = np.array([index.get(t, -1) for t in tags if t is not None], np.intp)
        out.append((ids, gold, keep))
    return out


def training_set(items, weight, columns):
    """Sentences of tagged tokens only (the id rows keep the window of their untagged neighbours)."""
    return ([view(ids, columns)[keep] for ids, _, keep in items], [gold for _, gold, _ in items],
            [np.full(len(gold), weight, np.float64) for _, gold, _ in items])


def view(ids, columns):
    """The id rows that the model reads: all slots, or the chosen columns for the hmm."""
    return ids if columns is None else ids[:, columns]


def predict(model, items, columns):
    """(predicted ids, gold ids) over the tagged tokens; each sentence is tagged whole."""
    paths = model.predict([view(ids, columns) for ids, _, _ in items])
    pred = np.concatenate([path[keep] for path, (_, _, keep) in zip(paths, items)])
    return pred, np.concatenate([gold for _, gold, _ in items])


def scores_of(model, parts, columns):
    return {name: accuracy(*predict(model, items, columns)) for name, items in parts.items()}


def select_columns(path: Path, columns):
    """Make the graph read `features[:, columns]` instead of `features`."""
    model = onnx.load(str(path))
    graph = model.graph
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == "features":
                node.input[i] = "features_selected"
    index = onnx.helper.make_tensor("selected_columns", onnx.TensorProto.INT64, [len(columns)], columns)
    graph.initializer.append(index)
    graph.node.insert(0, onnx.helper.make_node("Gather", ["features", "selected_columns"], ["features_selected"], axis=1))
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def export(model, args, columns):
    """Write model.onnx; returns the int16 scale, or None."""
    path = args.out / "model.onnx"
    to_onnx(model, path=str(path), weights="float32" if args.quantize == "none" else args.quantize)
    if columns is not None:
        select_columns(path, columns)
    return None if args.quantize == "none" else int16_scale(path)


def int16_scale(path: Path):
    for tensor in onnx.load(str(path)).graph.initializer:
        if tensor.name == "scale":
            return float(numpy_helper.to_array(tensor))
    raise ValueError(f"{path} has no int16 scale")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--features", choices=sorted(SPEC_SLOTS), default="window-v1",
                        help="feature spec; morph-v1 needs tugamorph, lex-v1 needs tugamorph and tugalex")
    parser.add_argument("--out", type=Path, help="model directory (default out/nupyml-<model>-<features>)")
    parser.add_argument("--dim", type=int, help=f"hash table size, a power of two (default {DEFAULT_DIM})")
    parser.add_argument("--quantize", choices=("none", "int16"), default="none",
                        help="int16 stores the emission weights as int16 with one float32 scale; not for hmm")
    parser.add_argument("--grid", action="store_true", help="search the grid of the model, select on macro dev UPOS")
    parser.add_argument("--repeat", action="store_true", help="fit twice and assert the same dev score")
    data_args(parser)
    args = parser.parse_args(argv)
    args.dim = args.dim or DEFAULT_DIM
    args.out = args.out or Path(f"out/nupyml-{args.model}-{args.features}")
    if args.dim < 2 or args.dim & (args.dim - 1):
        parser.error(f"--dim {args.dim} is not a power of two")
    if args.quantize != "none" and args.model == "hmm":
        parser.error("--quantize does not work with hmm")
    sys.stdout.reconfigure(line_buffering=True)
    start = time.time()
    columns = HMM_SLOTS[args.features] if args.model == "hmm" else None

    data = build(chosen(args), args.seed, args.max_sentences)
    for name, why in data.skipped.items():
        print(f"skipped {name}: {why}")
    print(table(data))
    sources = [name for name in data.sources if data.train[name]]
    tokens = {name: sum(t is not None for _, tags in data.train[name] for t in tags) for name in sources}
    wmap = weights(tokens, args.balance)
    labels = sorted({t for name in sources for _, tags in data.train[name] for t in tags if t is not None})
    parts = [training_set(encode(data.train[name], labels, args.features, args.dim), wmap[name], columns)
             for name in sources]
    x, y, w = ([s for part in parts for s in part[i]] for i in range(3))
    dev = {name: items for name, exs in data.dev.items()
           if (items := encode(exs, labels, args.features, args.dim))}
    test = {name: items for name, exs in data.test.items()
            if (items := encode(exs, labels, args.features, args.dim))}
    featurize_seconds = round(time.time() - start, 1)
    n_tokens = sum(tokens.values())
    print(f"{len(x)} train sentences, {n_tokens} tokens, {len(labels)} labels, featurized in {featurize_seconds} s")

    def fit(params):
        model = make(args, params, len(labels))
        model.fit(x, y, w)
        return model

    best = None
    for params in candidates(args):
        model = fit(params)
        dev_s = scores_of(model, dev, columns)
        print(f"{args.model} {params}: macro dev UPOS {macro(dev_s)}")
        if best is None or macro(dev_s) > best[0]:
            best = (macro(dev_s), params, model, dev_s)
    dev_macro, params, model, dev_s = best
    if args.repeat:
        again = macro(scores_of(fit(params), dev, columns))
        print(f"repeat with seed {args.seed}: macro dev UPOS {again}")
        assert again == dev_macro
    test_s = scores_of(model, test, columns)
    train_seconds = round(time.time() - start, 1)
    print(f"selected {params}: macro dev UPOS {dev_macro}, {train_seconds} s")
    for name, score in test_s.items():
        print(f"test UPOS {name}: {score}{' (in-domain)' if in_domain(name, sources) else ''}")

    args.out.mkdir(parents=True, exist_ok=True)
    scale = export(model, args, columns)
    path_scores = {}
    if args.model != "hashed-linear":
        path_scores = {"decode": "viterbi-local" if args.model == "memm" else "viterbi",
                       "transitions": model.transitions_.tolist(), "start": model.start_.tolist(),
                       "end": model.end_.tolist()}
    nc = restricted(sources)
    config = {
        "labels": labels,
        "dim": args.dim,
        "quantize": args.quantize,
        "scale": scale,
        **path_scores,
        "features": {"name": args.features, "params": {"dim": args.dim},
                     **{package: version(package) for package in SPEC_PACKAGES.get(args.features, ())}},
        "trained_on": {"ud_release": UD_RELEASE, "treebanks": sources, "seed": args.seed,
                       "split": "train part of each dataset (train/data.py)", "selection": "macro dev UPOS over the datasets",
                       "variant": args.variant, "balance": args.balance, "weights": {k: round(v, 4) for k, v in wmap.items()},
                       "max_sentences": args.max_sentences, "skipped": data.skipped, "datasets": data.rows,
                       "tokens": n_tokens,
                       "grid": [f"{args.model} {p}" for p in candidates(args)] if args.grid else None,
                       "model": f"nupyml {version('nupyml')} {args.model} {params}",
                       "train_seconds": train_seconds, "featurize_seconds": featurize_seconds},
        "metrics": {"upos_dev_macro": dev_macro, "upos_dev": dev_s,
                    "upos_test": {name: {"accuracy": score, "in_domain": in_domain(name, sources)}
                                  for name, score in test_s.items()}},
        "data_terms": {name: DATASETS[name].license for name in sources},
        "non_commercial_note": (f"Trained on data with non-commercial or unverified commercial terms: {', '.join(nc)}. "
                                "Check those terms before any commercial use." if nc else None),
    }
    tagger_json = args.out / "tagger.json"
    tagger_json.write_text(json.dumps(config, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    session = ort.InferenceSession(str(args.out / "model.onnx"), providers=["CPUExecutionProvider"])
    checked, agreement = 0, {}
    for name, items in test.items():
        same = total = 0
        for ids, _, _ in items[:PARITY_SENTENCES]:
            logits = session.run(["logits"], {"features": ids})[0]
            if path_scores:
                onnx_path = viterbi(logits, model.transitions_.astype(np.float32), model.start_.astype(np.float32),
                                    model.end_.astype(np.float32), local=args.model == "memm")
            else:
                onnx_path = logits.argmax(axis=1).tolist()
            own = model.predict([view(ids, columns)])[0].tolist()
            same += sum(a == b for a, b in zip(onnx_path, own))
            total += len(own)
            checked += 1
        agreement[name] = round(100.0 * same / max(total, 1), 2)
    config["metrics"]["onnx_nupyml_agreement"] = agreement
    tagger_json.write_text(json.dumps(config, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, percent in agreement.items():
        assert percent >= MIN_AGREEMENT, (name, percent)
    print(f"ONNX == nupyml predict on {checked} test sentences (at least {MIN_AGREEMENT} % of labels)")
    print(f"wrote {args.out}")
    return model


if __name__ == "__main__":
    main()
