---
title: tugatagger
emoji: 🏷️
colorFrom: indigo
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: apache-2.0
short_title: Portuguese UPOS tagger in the browser
---

# tugatagger in the browser

Part-of-speech tagging for European and Brazilian Portuguese. The page downloads an ONNX model of
[TigreGotico/tugatagger-models](https://huggingface.co/TigreGotico/tugatagger-models) at a pinned revision
and runs it in your browser with onnxruntime-web. The text never leaves your machine.

Models of the feature specs `morph-v1` and `chars-morph-v1` need `tugamorph`. When you pick one of them, the page
loads [Pyodide](https://pyodide.org) (Python in WebAssembly) from jsDelivr, installs numpy, and installs
`tugatagger`, `tugamorph` and `silabificador` from PyPI with micropip. The first load downloads about 10 MB, and the
browser keeps it afterwards. `pytagger.py` runs in Pyodide: it builds the model inputs with the feature code of
tugatagger and decodes the logits, with Viterbi for the nupyml models. onnxruntime-web runs the model, as for
the other models. Pyodide has no onnxruntime, so the page never installs it. The model `lex-v1` stays disabled:
`tugalex` loads datasets from Hugging Face at run time.

`PYODIDE_URL` and `PY_PACKAGES` in `app.js` pin the Pyodide version and the package versions. Pin a version of
tugatagger that is on PyPI, and a version of tugamorph that satisfies the floor of the extras in `pyproject.toml`.

The Space is static. `features.js` is a JavaScript port of the tokenizer and the feature code of
[tugatagger](https://github.com/TigreGotico/tugatagger). `test_parity.mjs` checks it against `fixture.json`,
which `make_fixture.py` writes from the Python code. The fixture also holds the Python tags of the Pyodide models
(`python_tags`). Make them with `tugamorph` and without `tugalex`, as in Pyodide: with `tugalex` installed,
tugamorph analyses some words in another way. Check the page against them in a browser, with the bundled
`dist/index.html` as the only file that the server gives.

## Publish

```bash
.venv/bin/python space/build.py          # version.json and data.json
.venv/bin/python space/make_fixture.py   # fixture.json (needs the onnx extra)
node space/test_parity.mjs               # parity of the JavaScript port
```

```bash
.venv/bin/python space/bundle.py         # dist/index.html and dist/README.md
```

Upload `space/dist/index.html` and `space/dist/README.md` to the root of the Space. `bundle.py` puts the CSS,
the scripts and the data into `index.html`, because a private static Space signs only the request for
`index.html`, and the browser cannot fetch other files of the Space. `build.py` takes the models revision
from `_MODELS_COMMIT` in `tugatagger/__init__.py`.
