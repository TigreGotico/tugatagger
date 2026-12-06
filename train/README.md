# Training

The scripts in this folder train the models of the `onnx` engine. The package never imports them. A model directory follows the contract in [docs/onnx.md](../docs/onnx.md).

## Install

```bash
uv venv
uv pip install --prerelease=allow -e ".[onnx,test,train]"
```

The packages of the `train` extra are for training only. They are not dependencies of `tugatagger`.

## Data

`data.py` reads the UD treebanks through `benchmarks/datasets.py`, at the pinned UD release. The default training data is the Bosque train split, and the Bosque dev split selects the model. Add `--treebank gsd porttinari petrogold` to train on more splits.

```bash
python -m train.data --treebank bosque
```

The script removes each training sentence that is also in a dataset of `benchmarks/run.py`, and prints the count for each dataset. The check compares a hash of a key: the words in lower case, with the contractions joined (`de os` gives `dos`), and only the letters and digits. A different tokenization of a sentence gives the same key. Floresta Bosque holds all of UD Bosque, so the check skips it, and its score is in-domain.

## Train the logistic-regression model

```bash
python -m train.sklearn_logreg --out out/logreg --repeat
```

The script fits one `SGDClassifier` with log loss on window-v1 features. `--grid` searches the C value of a full logistic regression on the dev split. This takes much more time and memory. `--repeat` fits the model again with the same seed and stops when the dev score changes. `--max-sentences 300` cuts each split for a smoke test of approximately one minute.

The script exports the weights to `model.onnx`, writes `tagger.json`, and stops when the ONNX labels and the scikit-learn labels differ on one token of the test split.

## Benchmark a model

```bash
python -m benchmarks.run --model out/logreg
python -m benchmarks.report
```

## Train on GitHub

The workflow `Train model (no release)` in `.github/workflows/train.yml` runs the steps above. Start it from the Actions tab, or with `gh workflow run train.yml -f treebanks=bosque -f seed=13`. It uploads the model directory and the result files as a workflow artifact. A push to a branch whose name starts with `train-run/` also starts it, with the default inputs. It publishes no package and pushes no commit.

## Data terms

| Treebank | Licence |
| :--- | :--- |
| UD Bosque | CC BY-SA 4.0 |
| UD GSD | CC BY-SA 4.0 |
| UD Porttinari | CC BY 4.0 |
| UD PetroGold | CC BY-SA 4.0 |

`tagger.json` names the licence of each treebank that a model trained on.
