"""Runs the examples of README.md and docs/*.md, and checks their relative links.

A ```python block runs in a fresh interpreter. A ```text block right after it is the output
that the run must print. A ```python no-run block needs an optional package that the test
environment does not install, so it is shown but not run.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
EXAMPLE = re.compile(r"^```python\n(.*?)^```\n(?:\s*```text\n(.*?)^```)?", re.S | re.M)
LINK = re.compile(r"\]\(([^)\s]+)\)")


def examples():
    for page in PAGES:
        text = page.read_text(encoding="utf-8")
        for number, match in enumerate(EXAMPLE.finditer(text), 1):
            code, output = match.group(1), match.group(2)
            yield pytest.param(page, code, output, id=f"{page.stem}-{number}")


@pytest.mark.parametrize("page, code, output", list(examples()))
def test_example_prints_its_output(page, code, output):
    env = dict(os.environ, PYTHONPATH=str(ROOT), HF_HUB_OFFLINE="1")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                            timeout=300, env=env)
    assert result.returncode == 0, result.stderr
    if output is not None:
        assert result.stdout.rstrip() == output.rstrip()


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_relative_links_resolve(page):
    text = EXAMPLE.sub("", page.read_text(encoding="utf-8"))
    missing = []
    for target in LINK.findall(text):
        if "://" in target or target.startswith("#"):
            continue
        if not (page.parent / target.split("#")[0]).exists():
            missing.append(target)
    assert missing == []
