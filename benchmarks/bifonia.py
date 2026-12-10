"""Score every system of docs/benchmarks.md on the three bifonia sets and write one result file for each system.

    python -m benchmarks.bifonia run --system rules brill onnx:linearsvc-morph-v1-clean spacy stanza
    python -m benchmarks.bifonia report

`run` scores one system after the other, each in its own process, and writes
`benchmarks/results/bifonia/<system>.json` when the system is done. `report` makes the table
`docs/bifonia-baseline.md` and the figure `docs/img/bifonia-homograph.png` from those files.

The sets are `bifonia-synth` (its test part), `bifonia-wild` and `bifonia-gold`. For the last two the
test part and the whole set are scored from the same pass. A system that runs below SLOW tokens per
second (the speed table of `benchmarks/results/models.json`) scores a fixed sample of SAMPLE rows of
the synth test part, the same rows for each such system, drawn per (word, sense) group with a seeded generator.
The homograph score is defined in `benchmarks.run.homograph_hit`.
"""
import argparse
import importlib.metadata
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

from benchmarks.datasets import DATASETS
from benchmarks.run import ENGINES, homograph_result, score
from train.data import bifonia_sentences

RESULTS = Path(__file__).parent / "results" / "bifonia"
MODELS = Path(__file__).parent / "results" / "models.json"
MODELS_REPO = "TigreGotico/tugatagger-models"
SETS = ("bifonia-synth", "bifonia-wild", "bifonia-gold")
SLOW = 1000  # tokens per second: a slower system scores a sample of the synth test part
SAMPLE = 5000
SEED = 13
CAP = "/home/miro/AgentWorkspaces/tools/cap"
SAFE_RM = "/home/miro/AgentWorkspaces/tools/safe_rm.sh"
FLOOR = 61e9  # bytes that must stay free on /home
SCRATCH = Path.home() / "tmp" / "bifonia-models"
ENGINE_OF = {"rules": "rules+tugamorph+lexicon", "brill": "brill", "spacy": "spacy", "stanza": "stanza"}


def speed(system):
    key = "onnx:" + system[5:] if system.startswith("onnx:") else ENGINE_OF[system]
    return json.loads(MODELS.read_text(encoding="utf-8"))["models"][key]["tokens_per_second"]


def model_bytes(system):
    key = "onnx:" + system[5:] if system.startswith("onnx:") else ENGINE_OF[system]
    return json.loads(MODELS.read_text(encoding="utf-8"))["models"][key]["size_bytes"] if system.startswith("onnx:") else 0


def sample(sentences):
    """About SAMPLE sentences, each (word, sense) group in proportion to its size, chosen by a seeded generator."""
    groups = {}
    for s in sentences:
        groups.setdefault(s.group, []).append(s)
    rng = random.Random(SEED)
    out = []
    for key in sorted(groups):
        rows = groups[key]
        out += rng.sample(rows, max(1, round(SAMPLE * len(rows) / len(sentences))))
    return sorted(out, key=lambda s: s.sent_id)


def part_stats(row):
    return {"sentences": row[0], "tokens": row[1], "correct": row[2], "accuracy": round(100 * row[2] / row[1], 2),
            "unaligned_tokens": row[3], "no_upos_tokens": row[4], "homograph": homograph_result(row[9])}


def build(system):
    from tugatagger import TugaTagger

    if system.startswith("onnx:"):
        from huggingface_hub import HfApi, snapshot_download

        folder = system[5:]
        revision = HfApi().model_info(MODELS_REPO).sha
        root = snapshot_download(MODELS_REPO, allow_patterns=[f"{folder}/*"], revision=revision, local_dir=SCRATCH / system[5:])
        return TugaTagger(engine="onnx", model=str(Path(root) / folder)), revision
    kind, blocked = ENGINES[ENGINE_OF[system]]
    for module in blocked:
        sys.modules[module] = None
    return TugaTagger(engine=kind), None


def run_one(system):
    start = time.time()
    tagger, revision = build(system)
    sampled = system != "rules" and speed(system) < SLOW
    result = {"system": system, "model_revision": revision, "sampled_synth": sampled, "sets": {},
              "versions": {p: importlib.metadata.version(p) for p in ("tugatagger", "onnxruntime", "spacy", "stanza", "brill-postagger")},
              "threads": os.environ.get("TUGATAGGER_ONNX_THREADS")}
    for name in SETS:
        parts = bifonia_sentences(DATASETS[name])
        if name == "bifonia-synth":
            test = sample(parts["test"]) if sampled else parts["test"]
            result["sets"][name] = {"test": part_stats(score(tagger, test, None)["all"])}
            continue
        part_of = {s.sent_id: part for part, rows in parts.items() for s in rows}
        every = sorted((s for rows in parts.values() for s in rows), key=lambda s: s.sent_id)
        totals = score(tagger, every, part_of.get)
        result["sets"][name] = {"test": part_stats(totals["test"]), "all": part_stats(totals["all"])}
    result["seconds"] = round(time.time() - start)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{system.replace(':', '-')}.json"
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{system}: {result['seconds']} s -> {path}")


def run_queue(systems):
    env = {**os.environ, "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3", "TUGATAGGER_ONNX_THREADS": "3",
           "CUDA_VISIBLE_DEVICES": "", "CAP_CPU": "300", "CAP_MEM": "10G", "CAP_TIME": "14400"}
    done = 0
    for system in systems:
        size = model_bytes(system)
        if shutil.disk_usage("/home").free - size < FLOOR:
            print(f"{system}: skipped, less than {FLOOR / 1e9:.0f} GB would stay free")
            continue
        cmd = [CAP, "nice", "-n", "10", sys.executable, "-m", "benchmarks.bifonia", "worker", "--system", system]
        done += subprocess.run(cmd, env=env).returncode == 0
        if system.startswith("onnx:"):
            subprocess.run([SAFE_RM, "--why", "scored model copy", "--force-recent", str(SCRATCH / system[5:])], check=True)
    print(f"{len(systems)} systems in, {done} result files out")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("run", "worker", "report"))
    parser.add_argument("--system", nargs="*", default=[])
    args = parser.parse_args()
    if args.command == "worker":
        run_one(args.system[0])
    elif args.command == "run":
        run_queue(args.system)
    else:
        from benchmarks.bifonia_report import report

        report()


if __name__ == "__main__":
    main()
