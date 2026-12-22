"""Write space/version.json and space/data.json from the package; run it before a publish.

    .venv/bin/python space/build.py
"""
import json
from pathlib import Path

import tugatagger
from tugatagger.version import VERSION_STR

SPACE = Path(__file__).parent
DATA = Path(tugatagger.__file__).parent / "data"
MODELS_REPO = "TigreGotico/tugatagger-models"


def version_info():
    return {"tugatagger": VERSION_STR, "models_repo": MODELS_REPO, "models_revision": tugatagger._MODELS_COMMIT}


def tokenizer_data():
    """Abbreviation and contraction tables, as `tugatagger/span.py` reads them."""
    load = lambda name, key: json.loads((DATA / name).read_text(encoding="utf-8"))[key]
    return {"abbreviations": load("abbreviations.json", "abbreviations"),
            "contractions": load("contractions.json", "contractions")}


if __name__ == "__main__":
    for name, content in (("version.json", version_info()), ("data.json", tokenizer_data())):
        (SPACE / name).write_text(json.dumps(content, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
