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

The Space is static. `features.js` is a JavaScript port of the tokenizer and the feature code of
[tugatagger](https://github.com/TigreGotico/tugatagger). `test_parity.mjs` checks it against `fixture.json`,
which `make_fixture.py` writes from the Python code.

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
