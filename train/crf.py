"""Train a linear-chain CRF UPOS tagger with torch and export it to ONNX.

    python -m train.crf --out out/crf-morph-v1 --features morph-v1 [--device cuda] [--epochs 20]
        [--optimizer adam|adagrad] [--lr 0.01] [--no-transitions] [--quantize int16] [--time-budget 3600]

The emissions are the hashed linear model of the sklearn scripts: a sum of `[dim, labels]` weight rows over the
ids of a token, plus a bias. A transition matrix and start and end vectors score the label path. The loss is the
negative log-likelihood of the gold path (forward algorithm). A token with no UPOS is summed out of the gold path.
`model.onnx` holds the emissions, and `tagger.json` holds `decode: "viterbi"` and the path scores.
Torch is for training only: the inference engine never imports it.
"""
import argparse
import json
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from benchmarks.datasets import DATASETS, UD_RELEASE
from tugatagger.features import SPEC_PACKAGES, SPEC_SLOTS, get_spec
from tugatagger.onnx_engine import viterbi
from train.common import accuracy, export_linear, macro
from train.data import add_args as data_args, build, chosen, in_domain, restricted, table, weights

IGNORE = -100
# torch and ORT kernels may flip a near-tied argmax.
MIN_AGREEMENT = 99.9
NEG = -1e4


class CRFTagger(nn.Module):
    def __init__(self, dim, n_labels, transitions=True):
        super().__init__()
        self.emb = nn.EmbeddingBag(dim, n_labels, mode="sum")
        nn.init.zeros_(self.emb.weight)
        self.bias = nn.Parameter(torch.zeros(n_labels))
        self.trans = nn.Parameter(torch.zeros(n_labels, n_labels), requires_grad=transitions)
        self.start = nn.Parameter(torch.zeros(n_labels), requires_grad=transitions)
        self.end = nn.Parameter(torch.zeros(n_labels), requires_grad=transitions)

    def emissions(self, ids, mask):
        """ids [B, T, slots], mask [B, T] -> emissions [B, T, labels]; padded tokens get zeros."""
        out = ids.new_zeros(*mask.shape, self.bias.numel(), dtype=torch.float32)
        out[mask] = self.emb(ids[mask]) + self.bias
        return out

    def log_partition(self, e, mask):
        return log_partition(e, mask, self.trans, self.start, self.end)

    def nll(self, ids, mask, gold):
        """Negative log-likelihood of the gold path per sentence, [B]. A token with gold IGNORE takes any label."""
        return path_nll(self.emissions(ids, mask), mask, gold, self.trans, self.start, self.end)

    @torch.no_grad()
    def decode(self, ids, mask):
        """Best label path of each sentence: [B, T] ids; padded tokens repeat the last label."""
        return viterbi_paths(self.emissions(ids, mask), mask, self.trans, self.start, self.end)


def log_partition(e, mask, trans, start, end):
    """Log of the summed score of every label path, [B]. `e` is [B, T, labels]."""
    alpha = start + e[:, 0]
    for t in range(1, e.shape[1]):
        step = torch.logsumexp(alpha.unsqueeze(2) + trans, dim=1) + e[:, t]
        alpha = torch.where(mask[:, t, None], step, alpha)
    return torch.logsumexp(alpha + end, dim=1)


def path_nll(e, mask, gold, trans, start, end):
    """Negative log-likelihood of the gold path per sentence, [B]. A token with gold IGNORE takes any label."""
    allowed = (gold.unsqueeze(-1) == torch.arange(e.shape[-1], device=e.device)) | (gold == IGNORE).unsqueeze(-1)
    return log_partition(e, mask, trans, start, end) - log_partition(e.masked_fill(~allowed, NEG), mask, trans, start, end)


@torch.no_grad()
def viterbi_paths(e, mask, trans, start, end):
    """Best label path of each sentence: [B, T] ids; padded tokens repeat the last label."""
    delta = start + e[:, 0]
    identity = torch.arange(e.shape[-1], device=e.device).expand(e.shape[0], -1)
    back = [identity]
    for t in range(1, e.shape[1]):
        best, arg = (delta.unsqueeze(2) + trans).max(dim=1)
        delta = torch.where(mask[:, t, None], best + e[:, t], delta)
        back.append(torch.where(mask[:, t, None], arg, identity))
    label = (delta + end).argmax(dim=1)
    path = [label]
    for t in range(e.shape[1] - 1, 0, -1):
        label = back[t].gather(1, label[:, None])[:, 0]
        path.append(label)
    return torch.stack(path[::-1], dim=1)


def encode(examples, labels, spec, dim, weight=1.0):
    """[(ids [T, slots], gold ids, sentence weight)]; an untagged token has gold id -100."""
    index = {label: i for i, label in enumerate(labels)}
    extract = get_spec(spec)
    return [(extract(words, dim), np.array([index[t] if t is not None else IGNORE for t in tags], np.int64), weight)
            for words, tags in examples if words]


def batches(items, size, shuffle, rng):
    """Batches of sentences of similar length: ids, mask, gold ids, sentence weights."""
    order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        rng.shuffle(chunks)
    for chunk in chunks:
        t = max(len(items[i][1]) for i in chunk)
        ids = np.zeros((len(chunk), t, items[chunk[0]][0].shape[1]), np.int64)
        gold = np.full((len(chunk), t), IGNORE, np.int64)
        mask = np.zeros((len(chunk), t), bool)
        for k, i in enumerate(chunk):
            f, y, _ = items[i]
            ids[k, :len(y)], gold[k, :len(y)], mask[k, :len(y)] = f, y, True
        yield (torch.from_numpy(ids), torch.from_numpy(mask), torch.from_numpy(gold),
               torch.tensor([items[i][2] for i in chunk], dtype=torch.float32))


def train_epoch(model, optimizer, items, size, rng, device, deadline=None):
    """One pass over the sentences; the loss is the weighted NLL over the tagged tokens of the batch."""
    model.train()
    total = 0.0
    for ids, mask, gold, w in batches(items, size, True, rng):
        ids, mask, gold, w = ids.to(device), mask.to(device), gold.to(device), w.to(device)
        loss = (model.nll(ids, mask, gold) * w).sum() / (gold != IGNORE).sum().clamp(min=1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        if deadline and time.time() > deadline:
            break
    return total


def predict(model, items, device, size=128):
    """(predicted ids, gold ids) over the tagged tokens of `items`."""
    model.eval()
    pred, gold = [], []
    for ids, mask, y, _ in batches(items, size, False, None):
        path = model.decode(ids.to(device), mask.to(device)).cpu()
        keep = y != IGNORE
        pred.append(path[keep])
        gold.append(y[keep])
    return torch.cat(pred).numpy(), torch.cat(gold).numpy()


def dev_scores(model, dev, device):
    return {name: accuracy(*predict(model, items, device)) for name, items in dev.items()}


def export(model, labels, dim, path: Path, quantize="none"):
    """model.onnx with the emission graph of `export_linear`. Returns the int16 scale, or None."""
    linear = SimpleNamespace(coef_=model.emb.weight.detach().cpu().numpy().T, intercept_=model.bias.detach().cpu().numpy())
    return export_linear(linear, dim, path, quantize)


def path_scores(model):
    return {"transitions": model.trans.tolist(), "start": model.start.tolist(), "end": model.end.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", choices=sorted(SPEC_SLOTS), default="window-v1",
                        help="feature spec; morph-v1 needs tugamorph, lex-v1 needs tugamorph and tugalex")
    parser.add_argument("--out", type=Path, help="model directory (default out/crf-<features>)")
    parser.add_argument("--dim", type=int, default=2 ** 18, help="hash table size, a power of two")
    parser.add_argument("--quantize", choices=("none", "int16"), default="none",
                        help="int16 stores the emission weights as int16 with one float32 scale")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--optimizer", choices=("adam", "adagrad"), default="adam")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32, help="sentences per batch")
    parser.add_argument("--no-transitions", action="store_true", help="keep transitions at zero: a plain linear model")
    parser.add_argument("--time-budget", type=float, help="stop after this many seconds of training")
    parser.add_argument("--threads", type=int, default=1, help="intra-op threads of torch and of the ONNX parity session")
    data_args(parser)
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    torch.set_num_threads(args.threads)
    if args.dim < 2 or args.dim & (args.dim - 1):
        parser.error(f"--dim {args.dim} is not a power of two")
    args.out = args.out or Path(f"out/crf-{args.features}")
    start = time.time()
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)

    data = build(chosen(args), args.seed, args.max_sentences)
    for name, why in data.skipped.items():
        print(f"skipped {name}: {why}")
    print(table(data))
    sources = [name for name in data.sources if data.train[name]]
    tokens = {name: sum(t is not None for _, tags in data.train[name] for t in tags) for name in sources}
    wmap = weights(tokens, args.balance)
    labels = sorted({t for name in sources for _, tags in data.train[name] for t in tags if t is not None})
    train = [s for name in sources for s in encode(data.train[name], labels, args.features, args.dim, wmap[name])]
    dev = {name: encode(exs, labels, args.features, args.dim) for name, exs in data.dev.items() if exs}
    test = {name: encode(exs, labels, args.features, args.dim) for name, exs in data.test.items() if exs}
    featurize_seconds = round(time.time() - start, 1)
    print(f"{len(train)} train sentences, {len(labels)} labels, featurized in {featurize_seconds} s")

    model = CRFTagger(args.dim, len(labels), not args.no_transitions).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = {"adam": torch.optim.Adam, "adagrad": torch.optim.Adagrad}[args.optimizer](params, lr=args.lr)
    best, bad, state, history = -1.0, 0, None, []
    train_start = time.time()
    deadline = train_start + args.time_budget if args.time_budget else None
    for epoch in range(args.epochs):
        total = train_epoch(model, optimizer, train, args.batch, rng, device, deadline)
        score = macro(dev_scores(model, dev, device))
        history.append(score)
        print(f"epoch {epoch + 1}: loss {total:.1f}, macro dev UPOS {score}, {time.time() - train_start:.0f} s")
        if score > best:
            best, bad, state = score, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= args.patience or (deadline and time.time() > deadline):
            break
    train_seconds_fit = time.time() - train_start
    n_tokens = sum(tokens.values())
    print(f"{n_tokens * len(history) / train_seconds_fit:.0f} train tokens/s")
    model.load_state_dict(state)
    dev_s = dev_scores(model, dev, device)
    test_s = dev_scores(model, test, device)
    train_seconds = round(time.time() - start, 1)
    print(f"selected: macro dev UPOS {macro(dev_s)}, {train_seconds} s")
    for name, score in test_s.items():
        print(f"test UPOS {name}: {score}{' (in-domain)' if in_domain(name, sources) else ''}")

    args.out.mkdir(parents=True, exist_ok=True)
    scale = export(model, labels, args.dim, args.out, args.quantize)
    model = model.cpu()
    scores = path_scores(model)

    nc = restricted(sources)
    config = {
        "labels": labels,
        "dim": args.dim,
        "quantize": args.quantize,
        "scale": scale,
        "decode": "viterbi",
        **scores,
        "features": {"name": args.features, "params": {"dim": args.dim},
                     **{package: version(package) for package in SPEC_PACKAGES.get(args.features, ())}},
        "trained_on": {"ud_release": UD_RELEASE, "treebanks": sources, "seed": args.seed,
                       "split": "train part of each dataset (train/data.py)", "selection": "macro dev UPOS over the datasets",
                       "variant": args.variant, "balance": args.balance, "weights": {k: round(v, 4) for k, v in wmap.items()},
                       "max_sentences": args.max_sentences, "skipped": data.skipped, "datasets": data.rows,
                       "tokens": n_tokens, "epochs_run": len(history), "dev_history": history,
                       "model": f"torch {torch.__version__}, linear-chain CRF over hashed linear emissions, "
                                f"{args.optimizer} lr {args.lr}" + (", no transitions" if args.no_transitions else ""),
                       "train_seconds": train_seconds, "featurize_seconds": featurize_seconds},
        "metrics": {"upos_dev_macro": macro(dev_s), "upos_dev": dev_s,
                    "upos_test": {name: {"accuracy": score, "in_domain": in_domain(name, sources)}
                                  for name, score in test_s.items()}},
        "data_terms": {name: DATASETS[name].license for name in sources},
        "non_commercial_note": (f"Trained on data with non-commercial or unverified commercial terms: {', '.join(nc)}. "
                                "Check those terms before any commercial use." if nc else None),
    }
    tagger_json = args.out / "tagger.json"
    tagger_json.write_text(json.dumps(config, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
    session = ort.InferenceSession(str(args.out / "model.onnx"), options, providers=["CPUExecutionProvider"])
    checked, agreement = 0, {}
    for name, items in test.items():
        same = total = 0
        for ids, y, _ in items[:200]:
            logits = session.run(["logits"], {"features": ids})[0]
            onnx_path = viterbi(logits, np.array(scores["transitions"]), np.array(scores["start"]), np.array(scores["end"]))
            t = torch.from_numpy(ids)[None]
            torch_path = model.decode(t, torch.ones(t.shape[:2], dtype=torch.bool))[0].tolist()
            same += sum(a == b for a, b in zip(onnx_path, torch_path))
            total += len(torch_path)
            checked += 1
        agreement[name] = round(100.0 * same / max(total, 1), 2)
    if args.quantize == "none":
        config["metrics"]["onnx_torch_agreement"] = agreement
        tagger_json.write_text(json.dumps(config, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        for name, percent in agreement.items():
            assert percent >= MIN_AGREEMENT, (name, percent)
    print(f"ONNX + Viterbi checked on {checked} test sentences"
          + (" (int16: not asserted)" if args.quantize != "none" else ""))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
