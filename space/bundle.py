"""Write dist/index.html: the page with its CSS, scripts and data inline.

A private static Space signs only the request for index.html, so the page
must not fetch any other file of the Space.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent


def module(name: str) -> str:
    text = (HERE / name).read_text(encoding="utf-8")
    text = re.sub(r'^import \{[^}]*\} from "\./[a-z]+\.js";\n', "", text, flags=re.M)
    return re.sub(r"^export ", "", text, flags=re.M)


def main() -> None:
    html = (HERE / "index.html").read_text(encoding="utf-8")
    data = {f: json.loads((HERE / f).read_text(encoding="utf-8")) for f in ("version.json", "data.json")}
    app = module("app.js").replace(
        '["version.json", "data.json"].map((f) => fetch(f).then((r) => r.json()))',
        "[" + ", ".join(f"Promise.resolve({json.dumps(data[f], ensure_ascii=False)})" for f in ("version.json", "data.json")) + "]")
    glue = 'fetch("pytagger.py").then((r) => r.text())'
    if glue not in app:
        raise SystemExit("app.js no longer loads pytagger.py in the expected line")
    app = app.replace(glue, "Promise.resolve(" + json.dumps((HERE / "pytagger.py").read_text(encoding="utf-8")) + ")")
    if "fetch(f)" in app or 'fetch("pytagger.py")' in app:
        raise SystemExit("app.js loads a file of the Space")
    script = "\n".join(module(f) for f in ("features.js", "engine.js")) + "\n" + app
    css = (HERE / "style.css").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>\n{css}</style>")
    html = html.replace('<script type="module" src="app.js"></script>', f'<script type="module">\n{script}</script>')
    if 'src="app.js"' in html or 'href="style.css"' in html:
        raise SystemExit("index.html no longer has the expected script or stylesheet tag")
    out = HERE / "dist"
    out.mkdir(exist_ok=True)
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / "README.md").write_text((HERE / "README.md").read_text(encoding="utf-8"), encoding="utf-8")
    print(f"dist/index.html: {len(html)} characters")


if __name__ == "__main__":
    main()
