"""Print the scores of benchmarks/results/*.json as a Markdown table."""
import json
import os
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "benchmarks" / "results"
engines = os.environ.get("ENGINES", "").split()

print(f"### {os.environ.get('MODEL', '')} @ {os.environ.get('REVISION', '')}\n")
print("| dataset | engine | tokens | UPOS accuracy | surface accuracy |")
print("| :--- | :--- | ---: | ---: | ---: |")
for name in os.environ.get("DATASETS", "").split():
    path = RESULTS / f"{name}.json"
    result = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for engine, row in result.get("engines", {}).items():
        if engine.split(":")[0] in engines:
            print(f"| {name} | {engine} | {result['tokens']} | {row['accuracy']} | {row.get('surface_accuracy')} |")
