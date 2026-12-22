"""train/write_model_card.py: one card row per folder, with every number from tagger.json or the file size."""
import json
import os

import pytest

import tugatagger
from conftest import PUBLISHED_DEFAULT_MODELS
from train import write_model_card


FAMILY = {"bertimbau": "BERTimbau", "bilstm": "BiLSTM", "linearsvc": "LinearSVC", "nupyml": "nupyml"}


def make_folder(root, name, features, size, upos_dev_macro, tests, terms, init=None):
    folder = os.path.join(root, name)
    os.makedirs(folder)
    with open(os.path.join(folder, "model.onnx"), "wb") as f:
        f.write(b"0" * size)
    trained_on = {"treebanks": [k for k in terms if k != "base_model"]}
    if init:
        trained_on["init"] = init
    config = {"features": features, "metrics": {"upos_dev_macro": upos_dev_macro, "upos_test": tests},
              "data_terms": terms, "trained_on": trained_on}
    with open(os.path.join(folder, "tagger.json"), "w", encoding="utf-8") as f:
        json.dump(config, f)


def test_card_rows_and_terms(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCS_FIGURES_DATA_ONLY", "1")
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    monkeypatch.setattr(tugatagger, "DEFAULT_MODELS", PUBLISHED_DEFAULT_MODELS)
    default = PUBLISHED_DEFAULT_MODELS[0][0]
    make_folder(snapshot, default, {"name": "morph-v1", "params": {}, "tugamorph": "1.1.0"}, int(2.5 * 2**20), 95.5,
                {"pud": {"accuracy": 92.25, "in_domain": False}, "bosque": {"accuracy": 94.5, "in_domain": True}},
                {"bosque": "CC BY-SA 4.0", "tycho": "no commercial use"})
    make_folder(snapshot, "linearsvc-other", {"name": "window-v1", "params": {}}, 2**20, 90.0,
                {"pud": {"accuracy": 91.0, "in_domain": False}}, {"bosque": "CC BY-SA 4.0"})
    out = tmp_path / "card" / "README.md"
    monkeypatch.setattr("sys.argv", ["write_model_card", "--snapshot", str(snapshot), "--out", str(out)])
    write_model_card.main()
    card = out.read_text(encoding="utf-8")
    assert card.startswith("---\nlicense: other\n")
    assert f"| `{default}` | {FAMILY[default.split('-')[0]]} | `morph-v1` | yes | 2.5 MB | 95.50 | 92.25 | yes |" in card
    assert "| `linearsvc-other` | LinearSVC | `window-v1` | no | 1.0 MB | 90.00 | 91.00 |  |" in card
    assert "bosque 94.50" not in card
    assert "- tycho: no commercial use" in card
    assert f"- tycho: `{default}`\n" in card
    assert card.startswith("---\nlicense: other\nlicense_name: per-folder-data-terms\n")


def test_every_default_model_row_is_marked(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCS_FIGURES_DATA_ONLY", "1")
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    monkeypatch.setattr(tugatagger, "DEFAULT_MODELS", PUBLISHED_DEFAULT_MODELS)
    for folder, _ in PUBLISHED_DEFAULT_MODELS:
        make_folder(snapshot, folder, {"name": "window-v1", "params": {}}, 2**20, 90.0,
                    {"gsd": {"accuracy": 91.0, "in_domain": False}},
                    {"bosque": "CC BY-SA 4.0", "base_model": "MIT (some/base-model)"})
    out = tmp_path / "README.md"
    monkeypatch.setattr("sys.argv", ["write_model_card", "--snapshot", str(snapshot), "--out", str(out)])
    write_model_card.main()
    card = out.read_text(encoding="utf-8")
    rows = [line for line in card.splitlines() if line.startswith("| `")]
    assert len(rows) == 4 and all(line.endswith("| yes |") for line in rows)
    assert "- base_model:" not in card
    assert "- MIT (some/base-model): 4 folders" in card


def test_flagged_folders_come_from_the_terms(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCS_FIGURES_DATA_ONLY", "1")
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    terms = {"bosque": "CC BY-SA 4.0", "porttinari": "CC BY 4.0"}
    cases = {
        "nupyml-clean": terms,
        "nupyml-nc": {**terms, "cintil": "CC BY-NC-ND 4.0"},
        "nupyml-tycho": {**terms, "tycho": "Academic and pedagogic use only, no commercial use, no redistribution"},
        "nupyml-unverified": {**terms, "macmorpho": "Distributed with permission of NILC. Commercial terms unverified"},
        "nupyml-cordial": {**terms, "cordial-sin": "CC BY-NC-ND 4.0 (stated in the XML). Evaluate only, never redistribute"},
    }
    for name, data_terms in cases.items():
        make_folder(snapshot, name, {"name": "window-v1", "params": {}}, 2**20, 90.0,
                    {"gsd": {"accuracy": 91.0, "in_domain": False}}, {**data_terms, "base_model": "MIT (x)"})
    out = tmp_path / "README.md"
    monkeypatch.setattr("sys.argv", ["write_model_card", "--snapshot", str(snapshot), "--out", str(out)])
    write_model_card.main()
    card = out.read_text(encoding="utf-8")
    assert "- cintil: `nupyml-nc`\n" in card
    assert "- tycho: `nupyml-tycho`\n" in card
    assert "- macmorpho: `nupyml-unverified`\n" in card
    assert "- cordial-sin: `nupyml-cordial`\n" in card
    assert "`nupyml-clean`" not in card.split("## Data terms")[1]


def test_figure_data_comes_from_the_tagger_json(tmp_path, monkeypatch):
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    monkeypatch.setenv("DOCS_FIGURES_DATA_ONLY", "1")
    monkeypatch.setattr(write_model_card, "DEFAULT_MODELS", [("bilstm-a", "rev")])
    terms = {"bosque": "CC BY-SA 4.0"}
    both = {"pud": {"accuracy": 92.0, "in_domain": False}, "gsd": {"accuracy": 96.0, "in_domain": True},
            "cintil": {"accuracy": 90.0, "in_domain": False}}
    make_folder(snapshot, "bilstm-a", {"name": "morph-v1", "params": {}}, 4 * 2**20, 97.0, both, terms)
    make_folder(snapshot, "bilstm-a-int8", {"name": "morph-v1", "params": {}}, 2**20, 97.0, both, terms)
    make_folder(snapshot, "nupyml-b", {"name": "morph-v1", "params": {}}, 2**20, 95.0,
                {"pud": {"accuracy": 93.0, "in_domain": False}}, terms)
    out = tmp_path / "card" / "README.md"
    monkeypatch.setattr("sys.argv", ["write_model_card", "--snapshot", str(snapshot), "--out", str(out)])
    write_model_card.main()
    size = json.loads((tmp_path / "card" / "img" / "accuracy-vs-size.json").read_text(encoding="utf-8"))
    assert size["points"] == [
        {"folder": "bilstm-a", "family": "bilstm", "size_mb": 4.0, "out_of_domain_upos": 92.0, "quantised": False,
         "auto": True},
        {"folder": "bilstm-a-int8", "family": "bilstm", "size_mb": 1.0, "out_of_domain_upos": 92.0,
         "quantised": True, "auto": False},
        {"folder": "nupyml-b", "family": "nupyml", "size_mb": 1.0, "out_of_domain_upos": 93.0, "quantised": False,
         "auto": False}]
    per_dataset = json.loads((tmp_path / "card" / "img" / "per-dataset.json").read_text(encoding="utf-8"))
    assert [r["folder"] for r in per_dataset["rows"]] == ["bilstm-a", "nupyml-b"]
    assert per_dataset["rows"][0]["tests"]["gsd"] == {"accuracy": 96.0, "in_domain": True}
    assert per_dataset["datasets"] == ["gsd", "pud", "cintil"]
    assert "![" in out.read_text(encoding="utf-8") and "(img/accuracy-vs-size.png)" in out.read_text(encoding="utf-8")


def init_snapshot(tmp_path):
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    tests = {k: {"accuracy": 90.0 + i, "in_domain": k == "bosque"}
             for i, k in enumerate(["bosque", "floresta-bosque", "gsd", "petrogold", "alienista", "pud"])}
    first_stage = {"treebanks": ["gsd", "petrogold"], "init": {"treebanks": ["alienista"]}}
    make_folder(snapshot, "bertimbau-ft", {"name": "wordpiece-v1", "params": {}}, 2**20, 97.0, tests,
                {"bosque": "CC BY-SA 4.0", "base_model": "MIT (x)"}, init=first_stage)
    make_folder(snapshot, "bilstm-all", {"name": "morph-v1", "params": {}}, 2**20, 97.0,
                {"pud": {"accuracy": 92.0, "in_domain": False}},
                {"gsd": "CC BY-SA 4.0", "petrogold": "CC BY-NC-ND 4.0", "alienista": "CC BY-SA 4.0"})
    return snapshot


def test_initial_model_treebanks_are_in_domain(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCS_FIGURES_DATA_ONLY", "1")
    monkeypatch.setattr("sys.argv", ["write_model_card", "--snapshot", str(init_snapshot(tmp_path)), "--out",
                                     str(tmp_path / "card" / "README.md")])
    write_model_card.main()
    data = json.loads((tmp_path / "card" / "img" / "per-dataset.json").read_text(encoding="utf-8"))
    bert = next(r for r in data["rows"] if r["folder"] == "bertimbau-ft")
    assert {k for k, v in bert["tests"].items() if v["in_domain"]} == {
        "bosque", "floresta-bosque", "gsd", "petrogold", "alienista"}
    card = (tmp_path / "card" / "README.md").read_text(encoding="utf-8")
    assert "- petrogold: CC BY-NC-ND 4.0" in card
    assert "- petrogold: `bertimbau-ft`, `bilstm-all`" in card
    size = json.loads((tmp_path / "card" / "img" / "accuracy-vs-size.json").read_text(encoding="utf-8"))
    assert size["common_test_sets"] == ["pud"]
    assert [p["out_of_domain_upos"] for p in size["points"]] == [95.0, 92.0]


def test_unknown_initial_terms_stop_the_card(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCS_FIGURES_DATA_ONLY", "1")
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    make_folder(snapshot, "bertimbau-ft", {"name": "wordpiece-v1", "params": {}}, 2**20, 97.0,
                {"pud": {"accuracy": 92.0, "in_domain": False}}, {"bosque": "CC BY-SA 4.0"},
                init={"treebanks": ["gsd"]})
    monkeypatch.setattr("sys.argv", ["write_model_card", "--snapshot", str(snapshot), "--out",
                                     str(tmp_path / "README.md")])
    with pytest.raises(SystemExit, match="gsd"):
        write_model_card.main()


def test_figures_are_written_as_png(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    monkeypatch.delenv("DOCS_FIGURES_DATA_ONLY", raising=False)
    monkeypatch.setattr(write_model_card, "DEFAULT_MODELS", [("bilstm-a", "rev")])
    make_folder(snapshot, "bilstm-a", {"name": "morph-v1", "params": {}}, 2**20, 97.0,
                {"pud": {"accuracy": 92.0, "in_domain": False}, "gsd": {"accuracy": 96.0, "in_domain": True}},
                {"bosque": "CC BY-SA 4.0"})
    out = tmp_path / "card" / "README.md"
    monkeypatch.setattr("sys.argv", ["write_model_card", "--snapshot", str(snapshot), "--out", str(out)])
    write_model_card.main()
    for name in ("accuracy-vs-size", "per-dataset"):
        assert (tmp_path / "card" / "img" / f"{name}.png").read_bytes().startswith(b"\x89PNG")
