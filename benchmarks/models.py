"""Measure the speed and the size of each model and write benchmarks/results/models.json.

    python -m benchmarks.models [--engine rules brill ...] [--model <dir> ...]

Speed is tokens per second on the raw text of the first 400 sentences of the UD Bosque test
split, one sentence per `TugaTagger.tag` call, on one CPU core (pin the process with `taskset`). A
run tags the 400 sentences once to warm up, then three times, and keeps the fastest pass. The
token count is the number of gold surface tokens, so every engine divides the same number by its own time.

Size is the bytes on disk of what the engine loads: the model directory for `onnx`, the
installed files of the Python packages for `rules` and `brill`. spaCy and Stanza are not installed
in the benchmark environment. Their rows hold the numbers recorded when they were benchmarked
(RECORDED), with the source in `speed_source`.

A run replaces the rows it measures and keeps the others.
"""
import argparse
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

from benchmarks.datasets import DATASETS, load_surface
from benchmarks.run import ENGINES, onnx_label

RESULT = Path(__file__).parent / "results" / "models.json"
SENTENCES = 400
PASSES = 3
FAMILIES = {"rules": "rules", "rules+tugamorph+lexicon": "rules", "brill": "brill", "spacy": "spacy", "stanza": "stanza"}
ONNX_FAMILIES = ("bertimbau", "bilstm", "nupyml", "linearsvc", "mlp", "logreg")
PACKAGES = {"rules": ("tugatagger",), "rules+tugamorph+lexicon": ("tugatagger", "tugamorph", "tugalex")}

# Recorded when the engine was benchmarked on the same 400 sentences, on a shared and busy machine, one sentence per call.
RECORDED = {
    "spacy": {"family": "spacy", "tokens_per_second": 1253, "speed_source": "PR #95, one sentence per call, shared machine",
              "size_bytes": 630966547, "size_source": "the installed pt_core_news_lg 3.8.0 directory"},
    "stanza": {"family": "stanza", "tokens_per_second": 124, "speed_source": "PR #95, one sentence per call, shared machine",
               "size_bytes": None, "size_source": "not installed in the benchmark environment"},
}


def package_bytes(names):
    """Bytes of the installed files of the named distributions."""
    return sum(f.locate().stat().st_size for name in names for f in importlib.metadata.files(name) or ()
               if f.locate().is_file() and ".dist-info" not in f.parts[0] and "__pycache__" not in f.parts)


def size_bytes(engine, model):
    if model:
        return sum(p.stat().st_size for p in Path(model).iterdir() if p.is_file())
    if engine == "brill":
        from brill_postaggers import BrillPostagger

        return (Path(sys.modules["brill_postaggers"].__file__).parent / f"{BrillPostagger.MODELS['pt']}.pkl").stat().st_size
    return package_bytes(PACKAGES[engine])


def worker(engine, model):
    """Print the speed and size of one engine as JSON."""
    kind, blocked = ENGINES[engine]
    for module in blocked:
        sys.modules[module] = None
    from tugatagger import TugaTagger

    sentences = load_surface(DATASETS["bosque"])[:SENTENCES]
    tokens = sum(len([1 for _, upos in s.tokens if upos != "_"]) for s in sentences)
    tagger = TugaTagger(engine=kind, model=model)
    texts = [s.text for s in sentences]
    for text in texts:
        tagger.tag(text)
    best = float("inf")
    for _ in range(PASSES):
        start = time.perf_counter()
        for text in texts:
            tagger.tag(text)
        best = min(best, time.perf_counter() - start)
    print(json.dumps({"tokens_per_second": round(tokens / best), "sentences": len(texts), "tokens": tokens,
                      "size_bytes": size_bytes(engine, model)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", nargs="*", default=[], choices=[e for e in FAMILIES if e not in RECORDED])
    parser.add_argument("--model", nargs="*", default=[], help="onnx model directories")
    parser.add_argument("--worker")
    parser.add_argument("--worker-model")
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker, args.worker_model)
    result = json.loads(RESULT.read_text(encoding="utf-8")) if RESULT.exists() else {"models": {}}
    runs = [(engine, None, engine) for engine in args.engine] + [("onnx", m, onnx_label(m)) for m in args.model]
    for engine, model, label in runs:
        proc = subprocess.run([sys.executable, "-m", "benchmarks.models", "--worker", engine,
                               *(["--worker-model", model] if model else [])], capture_output=True, text=True)
        if proc.returncode:
            sys.exit(f"worker {label} failed with exit code {proc.returncode}:\n{proc.stderr}")
        row = json.loads(proc.stdout.splitlines()[-1])
        family = FAMILIES[engine] if model is None else next(f for f in ONNX_FAMILIES if label.startswith(f"onnx:{f}"))
        result["models"][label] = {"family": family, "speed_source": "measured by benchmarks/models.py", **row}
        print(f"{label}: {row['tokens_per_second']} tokens/s, {row['size_bytes']} bytes")
    result["models"].update(RECORDED)
    result["method"] = (f"Tokens per second on the raw text of the first {SENTENCES} UD Bosque test sentences, one sentence per call, "
                        f"one CPU core, fastest of {PASSES} passes after one warm-up pass.")
    RESULT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(runs)} rows measured, {len(result['models'])} rows in {RESULT}")


if __name__ == "__main__":
    main()
