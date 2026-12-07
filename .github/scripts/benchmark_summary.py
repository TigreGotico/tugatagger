"""Print the scores of benchmarks/results/*.json as a Markdown table."""
import json
import os
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "benchmarks" / "results"
revision = os.environ.get("SAFE_REVISION", "")
labels = [f"onnx:{revision}" if engine == "onnx" else engine for engine in os.environ.get("ENGINES", "").split()]

print(f"### {os.environ.get('MODEL', '')} @ {os.environ.get('REVISION', '')}\n")
print("| dataset | engine | tokens | UPOS accuracy | surface accuracy |")
print("| :--- | :--- | ---: | ---: | ---: |")
for name in os.environ.get("DATASETS", "").split():
    path = RESULTS / f"{name}.json"
    result = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for label in labels:
        row = result.get("engines", {}).get(label)
        if row:
            print(f"| {name} | {label} | {result['tokens']} | {row['accuracy']} | {row.get('surface_accuracy')} |")
        else:
            print(f"| {name} | {label} | | not scored | |")
