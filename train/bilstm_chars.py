"""Train a char and word recurrent UPOS tagger with torch and export it to ONNX.

    python -m train.bilstm_chars --out out/bilstm-chars [--device cuda] [--epochs 30]
        [--cell lstm|gru] [--unidirectional] [--char-encoder rnn|cnn] [--time-budget 3600]
        [--word-dropout P] [--crf] [--encoder rnn|transformer --model-dim 128 --layers 2 --heads 4] [--sources ...] [--exclude ...] [--variant full] [--balance sqrt] [--max-sentences N]

Each word goes through a char embedding and a char encoder (a BiLSTM or CNN, masked max pool), and joins a hashed
lower-case word embedding. A 2-layer sentence encoder (LSTM or GRU) gives the UPOS logits. Training stops after
`--patience` epochs with no gain in macro dev UPOS, or at the time budget, and keeps the best epoch.
`--word-dropout P` hides the word and morph ids of a token with probability P in training. `--crf` adds a
linear-chain CRF on the logits: the loss is the CRF NLL, and `tagger.json` carries the Viterbi path scores.
`--encoder transformer` swaps the sentence encoder for a small self-attention encoder trained from scratch: a linear
projection to `--model-dim`, sinusoidal positions computed in the graph (so any sentence length works), and `--layers`
post-norm self-attention blocks of `--heads` heads (feed-forward width 2 * model-dim).
Torch is for training only: the inference engine never imports it.
"""
import argparse
import gzip
import hashlib
import json
import random
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from benchmarks.datasets import DATASETS, UD_RELEASE
from tugatagger.onnx_engine import viterbi
from tugatagger.features import CHARS_V1_WIDTH, SPEC_PACKAGES, get_spec
from train.common import accuracy, macro
from train.crf import path_nll, viterbi_paths
from train.data import add_args as data_args, build, chosen, in_domain, restricted, table, weights

DIM = 2 ** 17
OPSET = 17
MIN_CHAR_COUNT = 3
# torch and ORT LSTM kernels may flip a near-tied argmax.
MIN_AGREEMENT = 99.9
IGNORE = -100
# Hashed ids fill [0, DIM), so no row is free: id 0 is the row of a dropped word. It is also the row of padding and
# of the words that hash to 0; the export and the inference spec are unchanged.
DROPPED = 0


def drop_ids(ids, p):
    """`ids` [B, T, ...] with each token's ids set to DROPPED with probability p (one draw per token)."""
    hide = torch.rand(ids.shape[:2], device=ids.device) < p
    return ids.masked_fill(hide.reshape(*hide.shape, *[1] * (ids.dim() - 2)), DROPPED)


class AttentionBlock(nn.Module):
    """Post-norm self-attention block (as nn.TransformerEncoderLayer). The shapes come from the input tensor, so the
    traced ONNX graph keeps batch and length dynamic; nn.MultiheadAttention freezes them at the dummy length."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad=None):
        """`x` [B, T, dim]; `pad` [B, T] is True on padding."""
        b, t, dim = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        scores = q @ k.transpose(-2, -1) / (dim // self.heads) ** 0.5
        if pad is not None:
            scores = scores.masked_fill(pad[:, None, None, :], -1e9)
        att = (self.drop(torch.softmax(scores, dim=-1)) @ v).transpose(1, 2).reshape(b, t, dim)
        x = self.norm1(x + self.drop(self.proj(att)))
        return self.norm2(x + self.drop(self.ff(x)))


class CharBiLSTMTagger(nn.Module):
    def __init__(self, n_chars, n_labels, dim=DIM, cell="lstm", bidirectional=True, char_encoder="rnn",
                 morph=False, crf=False, char_emb=48, char_hidden=64, word_emb=128, hidden=256, layers=2, dropout=0.3,
                 encoder="rnn", model_dim=128, heads=4):
        super().__init__()
        self.transformer = encoder == "transformer"

        self.morph_emb = nn.Embedding(dim, word_emb) if morph else None
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        ways = 2 if bidirectional else 1
        self.char_emb = nn.Embedding(n_chars, char_emb, padding_idx=0)
        if char_encoder == "rnn":
            self.char_rnn = rnn(char_emb, char_hidden, batch_first=True, bidirectional=bidirectional)
        else:
            self.char_cnn = nn.Conv1d(char_emb, ways * char_hidden, 3, padding=1)
        self.word_emb = nn.Embedding(dim, word_emb)
        self.drop = nn.Dropout(dropout)
        in_dim = ways * char_hidden + word_emb * (2 if morph else 1)
        if self.transformer:
            self.model_dim = model_dim
            self.project = nn.Linear(in_dim, model_dim)
            self.sentence = nn.ModuleList(AttentionBlock(model_dim, heads, dropout) for _ in range(layers))
            self.out = nn.Linear(model_dim, n_labels)
        else:
            self.sentence = rnn(in_dim, hidden, num_layers=layers, batch_first=True, bidirectional=bidirectional, dropout=dropout)
            self.out = nn.Linear(ways * hidden, n_labels)
        self.word_dropout = 0.0
        self.crf = crf
        if crf:
            self.trans = nn.Parameter(torch.zeros(n_labels, n_labels))
            self.start = nn.Parameter(torch.zeros(n_labels))
            self.end = nn.Parameter(torch.zeros(n_labels))

    def forward(self, chars, words, morph=None, lengths=None):
        """chars [B, T, 24], words [B, T], morph [B, T, 30] -> logits [B, T, n_labels]. `lengths` packs a padded batch."""
        b, t, c = chars.shape
        flat = chars.reshape(b * t, c)
        emb = self.drop(self.char_emb(flat))
        if hasattr(self, "char_rnn"):
            states, _ = self.char_rnn(emb)
        else:
            states = torch.relu(self.char_cnn(emb.transpose(1, 2))).transpose(1, 2)
        states = states.masked_fill((flat == 0).unsqueeze(-1), -1e4)
        word_chars = states.max(dim=1).values.reshape(b, t, -1)
        if self.training and self.word_dropout:
            words = drop_ids(words, self.word_dropout)
            if morph is not None:
                morph = drop_ids(morph, self.word_dropout)
        parts = [word_chars, self.word_emb(words)]
        if self.morph_emb is not None:
            parts.append(self.morph_emb(morph).mean(dim=2))
        x = self.drop(torch.cat(parts, dim=-1))
        if self.transformer:
            x = self.project(x) + self.positions(t, x.device)
            mask = None if lengths is None else ~length_mask(lengths, t).to(x.device)
            for block in self.sentence:
                x = block(x, mask)
        elif lengths is None:
            x, _ = self.sentence(x)
        else:
            packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            x, _ = pad_packed_sequence(self.sentence(packed)[0], batch_first=True, total_length=t)
        return self.out(self.drop(x))

    def positions(self, t, device):
        """Sinusoidal position vectors [t, model_dim], computed from the length so the ONNX graph takes any n."""
        pos = torch.arange(t, device=device, dtype=torch.float32)[:, None]
        freq = torch.exp(torch.arange(0, self.model_dim, 2, device=device, dtype=torch.float32) * (-np.log(10000.0) / self.model_dim))
        return torch.cat([torch.sin(pos * freq), torch.cos(pos * freq)], dim=-1)

    def decode(self, mask, **inputs):
        """Viterbi paths [B, T] of a CRF model; `mask` [B, T] marks the real tokens."""
        return viterbi_paths(self(**inputs), mask, self.trans, self.start, self.end)


def char_vocab(train):
    counts = Counter(c for exs in train.values() for words, _ in exs for w in words for c in w[:CHARS_V1_WIDTH])
    return "".join(sorted(c for c, n in counts.items() if n >= MIN_CHAR_COUNT))


def init_word_embedding(embedding, path: Path, params, limit):
    """Set the rows of `embedding` from a fastText text file; a row is the mean of the vectors that hash to it.

    Reads the first `limit` words (the file is sorted by frequency). Returns (words read, rows set, sha256 of the file).
    """
    opener = gzip.open if path.suffix == ".gz" else open
    words, vectors = [], []
    with opener(path, "rt", encoding="utf-8") as f:
        _, dim = map(int, f.readline().split())
        if dim != embedding.embedding_dim:
            raise SystemExit(f"{path} has {dim} dims but the word embedding has {embedding.embedding_dim}: set --word-dim {dim}")
        for line in f:
            if len(words) == limit:
                break
            word, *values = line.rstrip().split(" ")
            if len(values) == dim:
                words.append(word)
                vectors.append(np.array(values, np.float32))
    ids = get_spec("chars-v1")(words, **params)["words"]
    sums = np.zeros(embedding.weight.shape, np.float32)
    np.add.at(sums, ids, np.stack(vectors))
    rows, counts = np.unique(ids, return_counts=True)
    with torch.no_grad():
        embedding.weight[torch.from_numpy(rows)] = torch.from_numpy((sums[rows] / counts[:, None]).astype(np.float32))
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    print(f"word vectors: read {len(words)} words from {path.name}, set {len(rows)} of {embedding.num_embeddings} embedding rows")
    return len(words), len(rows), sha.hexdigest()


def encode(examples, labels, spec, params, weight=1.0):
    """[(feature arrays, tag ids, token weight)] per sentence; an untagged token has tag id -100."""
    index = {label: i for i, label in enumerate(labels)}
    extract = get_spec(spec)
    return [(extract(words, **params), np.array([index[t] if t is not None else IGNORE for t in tags], np.int64), weight)
            for words, tags in examples]


def split_long(items, size):
    """Training sentences cut into pieces of at most `size` tokens, so one long sentence cannot fill the GPU."""
    return [({n: a[i:i + size] for n, a in f.items()}, y[i:i + size], w)
            for f, y, w in items for i in range(0, len(y), size)]


def batches(items, size, shuffle, rng):
    """Batches of sentences of similar length: (feature tensors, lengths, gold ids, token weights)."""
    order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        rng.shuffle(chunks)
    for chunk in chunks:
        t = max(len(items[i][1]) for i in chunk)
        feats = {name: np.zeros((len(chunk), t, *a.shape[1:]), np.int64) for name, a in items[chunk[0]][0].items()}
        gold = np.full((len(chunk), t), IGNORE, np.int64)
        weight = np.zeros((len(chunk), t), np.float32)
        for k, i in enumerate(chunk):
            f, y, wt = items[i]
            for name, a in f.items():
                feats[name][k, :len(y)] = a
            gold[k, :len(y)], weight[k, :len(y)] = y, wt
        lengths = torch.tensor([len(items[i][1]) for i in chunk])
        yield {n: torch.from_numpy(a) for n, a in feats.items()}, lengths, torch.from_numpy(gold), torch.from_numpy(weight)


def length_mask(lengths, t):
    return torch.arange(t) < lengths[:, None]


@torch.no_grad()
def predict(model, items, device, size=16):
    """(predicted ids, gold ids) over the tagged tokens of `items`."""
    model.eval()
    pred, gold = [], []
    for feats, lengths, y, _ in batches(items, size, False, None):
        feats = {n: a.to(device) for n, a in feats.items()}
        if model.crf:
            path = model.decode(length_mask(lengths, y.shape[1]).to(device), **feats, lengths=lengths)
        else:
            path = model(**feats, lengths=lengths).argmax(-1)
        keep = y != IGNORE
        pred.append(path.cpu()[keep])
        gold.append(y[keep])
    return torch.cat(pred).numpy(), torch.cat(gold).numpy()


def dev_scores(model, dev, device):
    return {name: accuracy(*predict(model, items, device)) for name, items in dev.items()}


def path_scores(model):
    return {"transitions": model.trans.tolist(), "start": model.start.tolist(), "end": model.end.tolist()}


def onnx_paths(session, model, items):
    """(ONNX predictions, torch predictions) over the tagged tokens of `items`, one sentence per run."""
    scores = [np.array(v) for v in path_scores(model).values()] if model.crf else None
    onnx_pred = []
    for f, y, _ in items:
        logits = session.run(["logits"], {n: a[None] for n, a in f.items()})[0][0]
        path = viterbi(logits, *scores) if model.crf else logits.argmax(-1)
        onnx_pred.append(np.asarray(path)[y != IGNORE])
    return np.concatenate(onnx_pred), predict(model, items, torch.device("cpu"))[0]


def export(model, spec, params, path: Path):
    """ONNX with the arrays of the spec as inputs [batch, n, ...] and `logits` [batch, n, labels]."""
    model = model.cpu().eval()
    dummy = get_spec(spec)(["O", "gato", "preto"], **params)
    names = list(dummy)
    axes = {name: {0: "batch", 1: "n"} for name in [*names, "logits"]}
    torch.onnx.export(
        model, tuple(torch.from_numpy(dummy[n])[None] for n in names), str(path / "model.onnx"),
        input_names=names, output_names=["logits"], dynamic_axes=axes, opset_version=OPSET, dynamo=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("out/bilstm-chars"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--cell", choices=("lstm", "gru"), default="lstm", help="recurrent cell of both encoders")
    parser.add_argument("--unidirectional", action="store_true", help="forward-only recurrent layers")
    parser.add_argument("--char-encoder", choices=("rnn", "cnn"), default="rnn", help="word-from-chars encoder")
    parser.add_argument("--morph", action=argparse.BooleanOptionalAction, default=True,
                        help="add the morph-v1 ids as a bag of embeddings (default; needs tugamorph)")
    parser.add_argument("--word-vectors", type=Path, help="fastText or word2vec text file (.vec or .vec.gz) that starts the word embedding")
    parser.add_argument("--vectors-limit", type=int, default=200000, help="words to read from --word-vectors, most frequent first")
    parser.add_argument("--word-vectors-licence", help="licence of --word-vectors, recorded in data_terms")
    parser.add_argument("--word-dim", type=int, help="dim of the word embeddings (default 128); set it to the vector dim")
    parser.add_argument("--word-dropout", type=float, default=0.0, metavar="P",
                        help="in training, hide the word and morph ids of a token with probability P")
    parser.add_argument("--crf", action="store_true", help="linear-chain CRF on the logits, decoded with Viterbi")
    parser.add_argument("--encoder", choices=("rnn", "transformer"), default="rnn", help="sentence encoder")
    parser.add_argument("--model-dim", type=int, default=128, help="width of the transformer encoder")
    parser.add_argument("--layers", type=int, default=2, help="transformer layers")
    parser.add_argument("--heads", type=int, default=4, help="attention heads of the transformer encoder")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--gpu-memory-gb", type=float, help="hard cap on the GPU memory of this process, for a shared GPU")
    parser.add_argument("--max-len", type=int, default=128, help="cut longer training sentences into pieces of this many tokens")
    parser.add_argument("--batch", type=int, default=32, help="sentences per batch")
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--time-budget", type=float, help="stop after this many seconds of training")
    parser.add_argument("--threads", type=int, default=1, help="intra-op threads of torch and of the ONNX parity session")
    data_args(parser)
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    torch.set_num_threads(args.threads)
    start = time.time()
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    if args.gpu_memory_gb and device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gb * 2**30 / total), device)

    data = build(chosen(args), args.seed, args.max_sentences)
    for name, why in data.skipped.items():
        print(f"skipped {name}: {why}")
    print(table(data))
    sources = [name for name in data.sources if data.train[name]]
    tokens = {name: sum(t is not None for _, tags in data.train[name] for t in tags) for name in sources}
    wmap = weights(tokens, args.balance)
    labels = sorted({t for name in sources for _, tags in data.train[name] for t in tags if t is not None})
    chars = char_vocab({name: data.train[name] for name in sources})
    spec = "chars-morph-v1" if args.morph else "chars-v1"
    params = {"dim": DIM, "chars": chars}
    train = split_long([s for name in sources for s in encode(data.train[name], labels, spec, params, wmap[name])], args.max_len)
    dev = {name: encode(exs, labels, spec, params) for name, exs in data.dev.items() if exs}
    test = {name: encode(exs, labels, spec, params) for name, exs in data.test.items() if exs}
    print(f"{len(train)} train sentences, {len(labels)} labels, {len(chars)} chars")

    arch = {"cell": args.cell, "bidirectional": not args.unidirectional, "char_encoder": args.char_encoder, "morph": args.morph}
    if args.crf:
        arch["crf"] = True
    if args.word_dim:
        arch["word_emb"] = args.word_dim
    if args.encoder == "transformer":
        if args.model_dim % 2 or args.model_dim % args.heads:
            raise SystemExit("--model-dim must be even and a multiple of --heads")
        arch |= {"encoder": "transformer", "model_dim": args.model_dim, "layers": args.layers, "heads": args.heads}
    model = CharBiLSTMTagger(len(chars) + 2, len(labels), **arch)
    if args.encoder == "transformer":
        hashed = model.word_emb.weight.numel() + (model.morph_emb.weight.numel() if model.morph_emb is not None else 0)
        arch["params"] = sum(p.numel() for p in model.parameters()) - hashed
        print(f"transformer encoder: {arch['params']} parameters outside the hashed embeddings")
    model.word_dropout = args.word_dropout
    vectors = None
    if args.word_vectors:
        vectors = init_word_embedding(model.word_emb, args.word_vectors, params, args.vectors_limit)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, bad, state, history = -1.0, 0, None, []
    train_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for feats, lengths, y, w in batches(train, args.batch, True, rng):
            y, w = y.to(device), w.to(device)
            logits = model(**{n: a.to(device) for n, a in feats.items()}, lengths=lengths)
            if args.crf:
                mask = length_mask(lengths, y.shape[1]).to(device)
                loss = (path_nll(logits, mask, y, model.trans, model.start, model.end) * w[:, 0]).sum()
            else:
                loss = (nn.functional.cross_entropy(logits.transpose(1, 2), y, ignore_index=IGNORE, reduction="none") * w).sum()
            loss = loss / (y != IGNORE).sum().clamp(min=1)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += loss.item()
            if args.time_budget and time.time() - train_start > args.time_budget:
                break
        scores = dev_scores(model, dev, device)
        score = macro(scores)
        history.append(score)
        print(f"epoch {epoch + 1}: loss {total:.1f}, macro dev UPOS {score}, {time.time() - train_start:.0f} s")
        if score > best:
            best, bad, state = score, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= args.patience or (args.time_budget and time.time() - train_start > args.time_budget):
            break
    model.load_state_dict(state)
    dev_s = dev_scores(model, dev, device)
    test_s = dev_scores(model, test, device)
    train_seconds = round(time.time() - start, 1)
    print(f"selected: macro dev UPOS {macro(dev_s)}, {train_seconds} s")
    for name, score in test_s.items():
        print(f"test UPOS {name}: {score}{' (in-domain)' if in_domain(name, sources) else ''}")

    args.out.mkdir(parents=True, exist_ok=True)
    export(model, spec, params, args.out)

    nc = restricted(sources)
    config = {
        "labels": labels,
        **({"decode": "viterbi", **path_scores(model)} if args.crf else {}),
        "features": {"name": spec, "params": params,
                     **{package: version(package) for package in SPEC_PACKAGES.get(spec, ())}},
        "trained_on": {"ud_release": UD_RELEASE, "treebanks": sources, "seed": args.seed,
                       "split": "train part of each dataset (train/data.py)", "selection": "macro dev UPOS over the datasets",
                       "variant": args.variant, "balance": args.balance, "weights": {k: round(v, 4) for k, v in wmap.items()},
                       "word_dropout": args.word_dropout, "max_sentences": args.max_sentences, "skipped": data.skipped, "datasets": data.rows,
                       "tokens": sum(tokens.values()), "epochs_run": len(history), "dev_history": history,
                       "model": f"torch {torch.__version__}, hashed word embedding, " + (
                           f"{args.layers}-layer transformer encoder of {args.model_dim} units" if args.encoder == "transformer"
                           else "2-layer sentence encoder of 256 units"),
                       "architecture": arch,
                       **({"word_vectors": {"file": args.word_vectors.name, "sha256": vectors[2], "limit": args.vectors_limit,
                                            "words_read": vectors[0], "rows_set": vectors[1]}} if vectors else {}),
                       "train_seconds": train_seconds},
        "metrics": {"upos_dev_macro": macro(dev_s), "upos_dev": dev_s,
                    "upos_test": {name: {"accuracy": score, "in_domain": in_domain(name, sources)}
                                  for name, score in test_s.items()}},
        "data_terms": {name: DATASETS[name].license for name in sources} | (
            {"word_vectors": args.word_vectors_licence or "not stated"} if vectors else {}),
        "non_commercial_note": (f"Trained on data with non-commercial or unverified commercial terms: {', '.join(nc)}. "
                                "Check those terms before any commercial use." if nc else None),
    }
    tagger_json = args.out / "tagger.json"
    tagger_json.write_text(json.dumps(config, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
    session = ort.InferenceSession(str(args.out / "model.onnx"), options, providers=["CPUExecutionProvider"])
    agreement = {}
    for name, items in test.items():
        checked = sorted(items[:200], key=lambda item: len(item[1]))
        onnx_pred, torch_pred = onnx_paths(session, model.cpu(), checked)
        agreement[name] = accuracy(onnx_pred, torch_pred)
    config["metrics"]["onnx_torch_agreement"] = agreement
    tagger_json.write_text(json.dumps(config, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, percent in agreement.items():
        assert percent >= MIN_AGREEMENT, (name, percent)
    print(f"ONNX == torch on up to 200 test sentences of {len(test)} datasets (at least {MIN_AGREEMENT} % of labels)")
    print(f"wrote {args.out} (model.onnx {(args.out / 'model.onnx').stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
