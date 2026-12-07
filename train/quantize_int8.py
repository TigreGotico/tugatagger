"""Quantize a model directory to int8 with onnxruntime dynamic quantization, then check it against the float model.

    python -m train.quantize_int8 MODEL_DIR OUT_DIR

The weights of MatMul, Gemm and LSTM nodes become per-channel int8 with a reduced range (7 bits), which avoids the
U8S8 saturation of x86 CPUs without VNNI. Gather nodes (embedding and hashed
tables) are the second candidate. onnxruntime quantizes a Gather table per tensor, as uint8: the script quantizes with and without them and keeps the variant with
the higher tag agreement, unless the Gather variant is much smaller and agrees on at least 99.5 % of the tags.
"""
import argparse
import json
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

from benchmarks.datasets import DATASETS, load
from tugatagger.onnx_engine import OnnxTagger

SIDECARS = ("tagger.json", "tokenizer.json", "tokenizer_config.json")
QUANTIZED = ("MatMul", "Gemm", "LSTM")  # onnxruntime has a dynamic quantizer for LSTM, none for GRU
AGREEMENT_FLOOR = 99.5  # percent: the Gather variant may win on size above this agreement
LARGE_GAIN = 0.8  # the Gather variant wins on size when its model is at most this fraction of the other


def graph_ops(model_path: Path) -> Counter:
    return Counter(n.op_type for n in onnx.load(str(model_path), load_external_data=False).graph.node)


def quantize(model_path: Path, out_path: Path, op_types: List[str]) -> None:
    quantize_dynamic(str(model_path), str(out_path), op_types_to_quantize=op_types, per_channel=True,
                     reduce_range=True, weight_type=QuantType.QInt8)


def gold_sentences(count: int) -> Dict[str, List[List[str]]]:
    """The first `count` gold sentences (syntactic words) of each cached UD test split."""
    out = {}
    for name, ds in DATASETS.items():
        if ds.reader is None and ds.split == "test" and ds.missing() == "":
            out[name] = [[form for form, _, _ in s.tokens] for s in load(ds)[:count]]
    return out


def tag_all(model_dir: Path, data: Dict[str, List[List[str]]]) -> Tuple[Dict[str, List[str]], float]:
    """(tags per dataset, words per second) of the model on the gold words."""
    tagger = OnnxTagger.load(str(model_dir))
    tags, words, seconds = {}, 0, 0.0
    for name, sentences in data.items():
        start = time.perf_counter()
        tags[name] = [t for words_ in sentences for t in tagger._tag_words(words_)]
        seconds += time.perf_counter() - start
        words += len(tags[name])
    return tags, words / seconds


def agreement(float_tags: Dict[str, List[str]], tags: Dict[str, List[str]]) -> Tuple[Dict[str, float], float]:
    """(percent of equal tags per dataset, percent over all tokens)."""
    per = {n: 100 * sum(a == b for a, b in zip(float_tags[n], tags[n])) / len(tags[n]) for n in tags}
    total = sum(len(t) for t in tags.values())
    return per, 100 * sum(a == b for n in tags for a, b in zip(float_tags[n], tags[n])) / total


def folder_size(path: Path) -> int:
    return (path / "model.onnx").stat().st_size


def choose(variants: Dict[str, dict]) -> str:
    """The key of the variant to keep: higher agreement, unless Gather gives a large size gain at >= 99.5 %."""
    if len(variants) == 1:
        return next(iter(variants))
    with_g, without = variants["gather"], variants["no-gather"]
    if with_g["agreement"] >= AGREEMENT_FLOOR and with_g["size"] <= LARGE_GAIN * without["size"]:
        return "gather"
    return "gather" if with_g["agreement"] > without["agreement"] else "no-gather"


def run(model_dir: Path, out_dir: Path, gather: str = "auto", sentences: int = 300) -> dict:
    model_dir, out_dir = Path(model_dir), Path(out_dir)
    ops = graph_ops(model_dir / "model.onnx")
    base = [op for op in QUANTIZED if op in ops]
    if "GRU" in ops:
        print("GRU nodes stay float: onnxruntime has no dynamic GRU quantizer.")
    candidates = {}
    if "Gather" in ops and gather in ("auto", "yes"):
        candidates["gather"] = base + ["Gather"]
    if base and gather in ("auto", "no"):
        candidates["no-gather"] = base
    if not candidates:
        raise SystemExit(f"Nothing to quantize in {model_dir}: ops {sorted(ops)}.")
    data = gold_sentences(sentences)
    float_tags, float_speed = tag_all(model_dir, data)
    scratch = out_dir.with_name(out_dir.name + ".tmp")
    variants = {}
    for key, op_types in candidates.items():
        path = scratch / key
        path.mkdir(parents=True, exist_ok=True)
        quantize(model_dir / "model.onnx", path / "model.onnx", op_types)
        for name in SIDECARS:
            if (model_dir / name).exists():
                shutil.copy(model_dir / name, path / name)
        tags, speed = tag_all(path, data)
        per, total = agreement(float_tags, tags)
        variants[key] = {"op_types": op_types, "size": folder_size(path), "agreement": total,
                         "per_dataset": per, "words_per_s": speed, "path": path}
        print(f"{key}: ops {op_types}, {folder_size(path) / 2**20:.1f} MB, agreement {total:.2f} %, "
              f"{speed:.0f} words/s")
    keep = choose(variants)
    best = variants[keep]
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.move(str(best["path"]), str(out_dir))
    shutil.rmtree(scratch)
    config = json.loads((out_dir / "tagger.json").read_text(encoding="utf-8"))
    config["quantize"] = "int8"
    config["quantize_ops"] = best["op_types"]
    config["reduce_range"] = True
    config["quantized_from"] = model_dir.name
    (out_dir / "tagger.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    result = {"folder": model_dir.name, "kept": keep, "float_size": folder_size(model_dir),
              "float_words_per_s": float_speed,
              "variants": {k: {f: v for f, v in d.items() if f != "path"} for k, d in variants.items()}}
    print(f"{'dataset':<14}{'agreement %':>12}")
    for name, value in best["per_dataset"].items():
        print(f"{name:<14}{value:>12.2f}")
    print(f"{'overall':<14}{best['agreement']:>12.2f}")
    print(f"kept {keep}: {folder_size(model_dir) / 2**20:.1f} MB -> {best['size'] / 2**20:.1f} MB, "
          f"{float_speed:.0f} -> {best['words_per_s']:.0f} words/s (single-threaded when "
          f"OMP_NUM_THREADS=1 TUGATAGGER_ONNX_THREADS=1)")
    return result


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir")
    parser.add_argument("out_dir")
    parser.add_argument("--gather", choices=("auto", "yes", "no"), default="auto",
                        help="auto tries both and keeps one, see the module docstring")
    parser.add_argument("--sentences", type=int, default=300, help="sentences of each test split for the check")
    parser.add_argument("--json", help="write the result to this file")
    args = parser.parse_args(argv)
    result = run(Path(args.model_dir), Path(args.out_dir), args.gather, args.sentences)
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
