"""The bundled page fetches no file of the Space: a private static Space signs only index.html."""
import re
import subprocess
import sys
from pathlib import Path

SPACE = Path(__file__).parent.parent / "space"


def test_bundle_holds_every_script_style_and_data_file():
    subprocess.run([sys.executable, str(SPACE / "bundle.py")], check=True)
    html = (SPACE / "dist" / "index.html").read_text(encoding="utf-8")
    assert not re.search(r'(src|href)="(?!https?:)[^"#]+"', html)
    assert not re.search(r"\bimport \{", html)
    assert '"version.json"' not in html and '"data.json"' not in html
    assert "function makeTokenizer" in html and "async function loadModel" in html
    assert "Vi-o ontem no mercado da Ribeira" in html


def test_bundle_pins_pyodide_and_the_python_packages():
    html = (SPACE / "dist" / "index.html").read_text(encoding="utf-8")
    assert 'const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";' in html
    assert ('const PY_PACKAGES = ["silabificador==3.0.0a2", "tugamorph==1.4.0a1", "tugatagger==3.17.1a2"];'
            in html)
    assert 'fetch("pytagger.py")' not in html
    assert "class PyModel" in html
