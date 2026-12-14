"""train/write_model_card.py: one card row per folder, with every number from tagger.json or the file size."""
import json
import os

import tugatagger
from conftest import PUBLISHED_DEFAULT_MODELS
from train import write_model_card


def make_folder(root, name, features, size, upos_dev_macro, tests, terms):
    folder = os.path.join(root, name)
    os.makedirs(folder)
    with open(os.path.join(folder, "model.onnx"), "wb") as f:
        f.write(b"0" * size)
    config = {"features": features, "metrics": {"upos_dev_macro": upos_dev_macro, "upos_test": tests},
              "data_terms": terms}
    with open(os.path.join(folder, "tagger.json"), "w", encoding="utf-8") as f:
        json.dump(config, f)


def test_card_rows_and_terms(tmp_path, monkeypatch):
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    monkeypatch.setattr(tugatagger, "DEFAULT_MODELS", PUBLISHED_DEFAULT_MODELS)
    default = PUBLISHED_DEFAULT_MODELS[0][0]
    make_folder(snapshot, default, {"name": "morph-v1", "params": {}, "tugamorph": "1.1.0"}, 2_500_000, 95.5,
                {"pud": {"accuracy": 92.25, "in_domain": False}, "bosque": {"accuracy": 94.5, "in_domain": True}},
                {"bosque": "CC BY-SA 4.0", "tycho": "no commercial use",
                 "non_commercial_note": "Check tycho before commercial use."})
    make_folder(snapshot, "other", {"name": "window-v1", "params": {}}, 1_000_000, 90.0,
                {"gsd": {"accuracy": 91.0, "in_domain": False}}, {"bosque": "CC BY-SA 4.0"})
    out = tmp_path / "card" / "README.md"
    monkeypatch.setattr("sys.argv", ["write_model_card", "--snapshot", str(snapshot), "--out", str(out)])
    write_model_card.main()
    card = out.read_text(encoding="utf-8")
    assert card.startswith("---\nlicense: cc-by-sa-4.0\nlanguage: pt\n")
    assert (f"| `{default}` | `morph-v1` | yes | 2.5 MB | 95.50 | pud 92.25 | bosque 94.50 | yes |") in card
    assert "| `other` | `window-v1` | no | 1.0 MB | 90.00 | gsd 91.00 |  |  |" in card
    assert "- tycho: no commercial use" in card
    assert f"- Check tycho before commercial use.\n  `{default}`" in card


def test_every_default_model_row_is_marked(tmp_path, monkeypatch):
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    monkeypatch.setattr(tugatagger, "DEFAULT_MODELS", PUBLISHED_DEFAULT_MODELS)
    for folder, _ in PUBLISHED_DEFAULT_MODELS:
        make_folder(snapshot, folder, {"name": "window-v1", "params": {}}, 1_000_000, 90.0,
                    {"gsd": {"accuracy": 91.0, "in_domain": False}},
                    {"bosque": "CC BY-SA 4.0", "base_model": "MIT (some/base-model)"})
    out = tmp_path / "README.md"
    monkeypatch.setattr("sys.argv", ["write_model_card", "--snapshot", str(snapshot), "--out", str(out)])
    write_model_card.main()
    card = out.read_text(encoding="utf-8")
    rows = [line for line in card.splitlines() if line.startswith("| `")]
    assert len(rows) == 3 and all(line.endswith("| yes |") for line in rows)
    assert "- base_model:" not in card
    assert "- MIT (some/base-model): 3 folders" in card
