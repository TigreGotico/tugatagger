"""Fine-tune a BERT model for UPOS and export it to ONNX.

    python -m train.bert --out out/bertimbau [--device cuda] [--epochs 4] [--lr 5e-5] [--batch 16] [--fp16]
        [--base neuralmind/bert-base-portuguese-cased] [--max-len 256] [--time-budget 3600]
        [--sources ...] [--exclude ...] [--variant full] [--balance sqrt] [--max-sentences N]
        [--init out/pooled/torch_state.pt] [--warmup 0.1]

The base model is `neuralmind/bert-base-portuguese-cased` (BERTimbau, MIT licence). Only the first WordPiece
piece of a word has a label. The learning rate warms up over the first `--warmup` (default 10 %) of the steps and then falls
linearly to 0. Training stops after `--patience` epochs with no gain in macro dev UPOS, or at the time budget,
and keeps the best epoch. The model directory has `model.onnx`, `tagger.json` and the tokenizer files; the
engine reads `tokenizer.json` with its own WordPiece encoder. Torch and transformers are for
training only.

The selected weights are saved to `torch_state.pt`, with `run.json` (the content of `tagger.json`), before the
export starts. `--export-only out/bertimbau/torch_state.pt` redoes the export from them. `--init` starts from a saved `torch_state.pt` instead of the pretrained base,
for a second fine-tuning stage on other data: the label list of the saved model stays (the data may have fewer
labels, never more), and `trained_on.init` in `tagger.json` names the first stage. Hub kernels (the
`kernels` package) are off for the training model, and the export always traces a fresh CPU model built from the
config, so the graph has only standard ONNX ops.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from benchmarks.datasets import DATASETS, UD_RELEASE
from tugatagger.features import wordpiece_v1
from tugatagger.wordpiece import WordPieceTokenizer
from train.common import accuracy, macro
from train.data import add_args as data_args, build, chosen, in_domain, restricted, table, weights

BASE = "neuralmind/bert-base-portuguese-cased"
BASE_LICENCE = "MIT (neuralmind/bert-base-portuguese-cased)"
OPSET = 17
MIN_AGREEMENT = 99.9
IGNORE = -100
WARMUP = 0.1
INIT_KEYS = ("treebanks", "variant", "balance", "architecture", "init")


class Logits(nn.Module):
    """The model as an ONNX graph: (input_ids, attention_mask) -> logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def encode(examples, labels, backend, max_len, weight=1.0):
    """[(arrays, piece labels, weight)] per chunk of a sentence. Only the first piece of a word has a tag id."""
    index = {label: i for i, label in enumerate(labels)}
    items = []
    for words, tags in examples:
        done = 0
        for chunk in wordpiece_v1(words, backend, max_len):
            n = len(chunk["first"])
            y = np.full(len(chunk["input_ids"]), IGNORE, np.int64)
            y[chunk["first"]] = [index[t] if t is not None else IGNORE for t in tags[done:done + n]]
            items.append((chunk, y, weight))
            done += n
    return items


def batches(items, size, shuffle, rng, pad_id):
    """Batches of chunks of similar length: (input_ids, attention_mask, gold ids, weights)."""
    order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        rng.shuffle(chunks)
    for chunk in chunks:
        t = max(len(items[i][1]) for i in chunk)
        ids = np.full((len(chunk), t), pad_id, np.int64)
        mask = np.zeros((len(chunk), t), np.int64)
        gold = np.full((len(chunk), t), IGNORE, np.int64)
        weight = np.zeros((len(chunk), t), np.float32)
        for k, i in enumerate(chunk):
            f, y, w = items[i]
            n = len(y)
            ids[k, :n], mask[k, :n], gold[k, :n], weight[k, :n] = f["input_ids"], 1, y, w
        yield tuple(torch.from_numpy(a) for a in (ids, mask, gold, weight))


@torch.no_grad()
def predict(model, items, device, pad_id, size=16):
    """(predicted ids, gold ids) over the tagged words of `items`."""
    model.eval()
    pred, gold = [], []
    for ids, mask, y, _ in batches(items, size, False, None, pad_id):
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        keep = y != IGNORE
        pred.append(logits.argmax(-1).cpu()[keep])
        gold.append(y[keep])
    return torch.cat(pred).numpy(), torch.cat(gold).numpy()


def dev_scores(model, dev, device, pad_id):
    return {name: accuracy(*predict(model, items, device, pad_id)) for name, items in dev.items()}


def onnx_paths(session, model, items, pad_id):
    """(ONNX predictions, torch predictions) over the tagged words of `items`, one chunk per run."""
    onnx_pred = []
    for f, y, _ in items:
        feed = {"input_ids": f["input_ids"][None], "attention_mask": f["attention_mask"][None]}
        onnx_pred.append(session.run(["logits"], feed)[0][0].argmax(-1)[y != IGNORE])
    return np.concatenate(onnx_pred), predict(model, items, torch.device("cpu"), pad_id)[0]


def fresh_cpu_model(config, state):
    """A model built from `config` without Hub kernels, on the CPU, holding `state`."""
    model = AutoModelForTokenClassification.from_config(config, attn_implementation="eager")
    model.load_state_dict({k: v.cpu() for k, v in state.items()})
    return model.eval()


def save_state(model, labels, path: Path, meta):
    """`torch_state.pt` (weights and model config) and `run.json` (the content of `tagger.json`)."""
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": model.config.to_dict(), "labels": labels}, path / "torch_state.pt")
    (path / "run.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {path / 'torch_state.pt'}")


def load_init(path: Path, device):
    """(model, saved labels, summary of the first stage) from a `torch_state.pt` and the `run.json` beside it."""
    run = path.parent / "run.json"
    if not run.exists():
        sys.exit(f"--init needs {run} beside {path.name}: it names the base model of the first stage")
    saved = torch.load(path, map_location="cpu")
    model = fresh_cpu_model(AutoConfig.for_model(**saved["config"]), saved["state_dict"]).to(device)
    trained_on = json.loads(run.read_text(encoding="utf-8"))["trained_on"]
    summary = {k: trained_on[k] for k in INIT_KEYS if k in trained_on}
    summary["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return model, saved["labels"], summary


def assert_standard_ops(path: Path):
    domains = {node.domain for node in onnx.load(str(path)).graph.node}
    assert domains <= {"", "ai.onnx"}, f"non-standard ONNX op domains: {sorted(domains)}"


def export(model, path: Path):
    """ONNX with `input_ids` and `attention_mask` int64 [batch, n] and `logits` [batch, n, labels]."""
    model.eval()
    model = Logits(fresh_cpu_model(model.config, model.state_dict())).eval()
    dummy = torch.tensor([[2, 8, 9, 3]]), torch.ones(1, 4, dtype=torch.int64)
    axes = {name: {0: "batch", 1: "n"} for name in ("input_ids", "attention_mask", "logits")}
    torch.onnx.export(model, dummy, str(path / "model.onnx"), input_names=["input_ids", "attention_mask"],
                      output_names=["logits"], dynamic_axes=axes, opset_version=OPSET, dynamo=False)
    assert_standard_ops(path / "model.onnx")


def export_only(state_file: Path, out: Path, threads):
    """Export `torch_state.pt` and write `tagger.json` from the `run.json` beside it."""
    saved = torch.load(state_file, map_location="cpu")
    meta = json.loads((state_file.parent / "run.json").read_text(encoding="utf-8"))
    model = fresh_cpu_model(AutoConfig.for_model(**saved["config"]), saved["state_dict"])
    out.mkdir(parents=True, exist_ok=True)
    export(model, out)
    if out != state_file.parent:
        AutoTokenizer.from_pretrained(state_file.parent).save_pretrained(out)
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    session = ort.InferenceSession(str(out / "model.onnx"), options, providers=["CPUExecutionProvider"])
    ids = torch.randint(0, model.config.vocab_size, (2, 12))
    mask = torch.ones_like(ids)
    with torch.no_grad():
        expected = model(input_ids=ids, attention_mask=mask).logits.numpy()
    got = session.run(["logits"], {"input_ids": ids.numpy(), "attention_mask": mask.numpy()})[0]
    assert np.allclose(got, expected, atol=1e-4), "ONNX logits differ from torch"
    (out / "tagger.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="output directory (default out/bertimbau, or the directory of --export-only)")
    parser.add_argument("--base", default=BASE, help="Hugging Face repo of the pretrained BERT model")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup", type=float, default=WARMUP, help="share of the steps in which the learning rate rises")
    parser.add_argument("--init", type=Path, metavar="TORCH_STATE", help="start from a saved torch_state.pt instead of the pretrained base")
    parser.add_argument("--batch", type=int, default=16, help="chunks per batch")
    parser.add_argument("--max-len", type=int, default=256, help="most pieces of a chunk, [CLS] and [SEP] included; a longer sentence is split")
    parser.add_argument("--fp16", action="store_true", help="mixed precision on cuda")
    parser.add_argument("--time-budget", type=float, help="stop after this many seconds of training")
    parser.add_argument("--export-only", type=Path, metavar="TORCH_STATE", help="export a saved torch_state.pt without training")
    parser.add_argument("--threads", type=int, default=1, help="intra-op threads of torch and of the ONNX parity session")
    data_args(parser)
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    torch.set_num_threads(args.threads)
    if args.export_only:
        return export_only(args.export_only, args.out or args.export_only.parent, args.threads)
    args.out = args.out or Path("out/bertimbau")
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
    init = None
    if args.init:
        model, saved_labels, init = load_init(args.init, device)
        first_base = init["architecture"]["base"]
        if first_base != args.base:
            sys.exit(f"--init {args.init} was trained from {first_base}, not {args.base}: pass --base {first_base}")
        unseen = sorted(set(labels) - set(saved_labels))
        if unseen:
            sys.exit(f"--init {args.init} has no output for the labels {unseen}; its labels are {saved_labels}")
        labels = saved_labels
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    backend = WordPieceTokenizer.from_json(tokenizer.backend_tokenizer.to_str())
    pad_id = tokenizer.pad_token_id
    train = [s for name in sources for s in encode(data.train[name], labels, backend, args.max_len, wmap[name])]
    dev = {name: encode(exs, labels, backend, args.max_len) for name, exs in data.dev.items() if exs}
    test = {name: encode(exs, labels, backend, args.max_len) for name, exs in data.test.items() if exs}
    print(f"{len(train)} train chunks, {len(labels)} labels")

    if not args.init:
        model = AutoModelForTokenClassification.from_pretrained(
            args.base, num_labels=len(labels), attn_implementation="eager", use_kernels=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = args.epochs * -(-len(train) // args.batch)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup * steps), steps)
    scaler = torch.amp.GradScaler(enabled=args.fp16 and device.type == "cuda")
    best, bad, state, history = -1.0, 0, None, []
    train_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for ids, mask, y, w in batches(train, args.batch, True, rng, pad_id):
            ids, mask, y, w = ids.to(device), mask.to(device), y.to(device), w.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=scaler.is_enabled()):
                logits = model(input_ids=ids, attention_mask=mask).logits
            loss = (nn.functional.cross_entropy(logits.float().transpose(1, 2), y, ignore_index=IGNORE, reduction="none") * w).sum()
            loss = loss / (y != IGNORE).sum().clamp(min=1)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()
            if args.time_budget and time.time() - train_start > args.time_budget:
                break
        scores = dev_scores(model, dev, device, pad_id)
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
    dev_s = dev_scores(model, dev, device, pad_id)
    test_s = dev_scores(model, test, device, pad_id)
    train_seconds = round(time.time() - start, 1)
    print(f"selected: macro dev UPOS {macro(dev_s)}, {train_seconds} s")
    for name, score in test_s.items():
        print(f"test UPOS {name}: {score}{' (in-domain)' if in_domain(name, sources) else ''}")

    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(args.out)

    nc = restricted(sources)
    config = {
        "labels": labels,
        "features": {"name": "wordpiece-v1", "params": {"tokenizer": "tokenizer.json", "max_positions": args.max_len},
                     "tokenizers": version("tokenizers")},
        "trained_on": {"ud_release": UD_RELEASE, "treebanks": sources, "seed": args.seed,
                       "split": "train part of each dataset (train/data.py)", "selection": "macro dev UPOS over the datasets",
                       "variant": args.variant, "balance": args.balance, "weights": {k: round(v, 4) for k, v in wmap.items()},
                       "max_sentences": args.max_sentences, "skipped": data.skipped, "datasets": data.rows,
                       "tokens": sum(tokens.values()), "epochs_run": len(history), "dev_history": history,
                       "model": f"{args.base} fine-tuned, torch {torch.__version__}, transformers {version('transformers')}",
                       "architecture": {"base": args.base, "lr": args.lr, "batch": args.batch, "max_len": args.max_len,
                                        "fp16": args.fp16},
                       "train_seconds": train_seconds} | ({"init": init} if init else {}),
        "metrics": {"upos_dev_macro": macro(dev_s), "upos_dev": dev_s,
                    "upos_test": {name: {"accuracy": score, "in_domain": in_domain(name, sources)}
                                  for name, score in test_s.items()}},
        "data_terms": {name: DATASETS[name].license for name in sources} | {"base_model": BASE_LICENCE},
        "non_commercial_note": (f"Trained on data with non-commercial or unverified commercial terms: {', '.join(nc)}. "
                                "Check those terms before any commercial use." if nc else None),
    }
    save_state(model, labels, args.out, config)
    export(model, args.out)
    tagger_json = args.out / "tagger.json"
    tagger_json.write_text(json.dumps(config, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = args.threads, 1
    session = ort.InferenceSession(str(args.out / "model.onnx"), options, providers=["CPUExecutionProvider"])
    agreement = {}
    for name, exs in data.test.items():
        if exs:
            checked = sorted(encode(exs[:200], labels, backend, args.max_len), key=lambda item: len(item[1]))
            onnx_pred, torch_pred = onnx_paths(session, model.cpu(), checked, pad_id)
            agreement[name] = accuracy(onnx_pred, torch_pred)
    config["metrics"]["onnx_torch_agreement"] = agreement
    tagger_json.write_text(json.dumps(config, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for name, percent in agreement.items():
        assert percent >= MIN_AGREEMENT, (name, percent)
    print(f"ONNX == torch on up to 200 test sentences of {len(agreement)} datasets (at least {MIN_AGREEMENT} % of labels)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
