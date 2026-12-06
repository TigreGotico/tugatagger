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

## Train a model

Each script takes the same options: `--out`, `--treebank`, `--dim`, `--seed`, `--grid`, `--max-sentences` and `--repeat`. The shared steps are in `common.py`.

```bash
python -m train.sklearn_logreg --out out/logreg --repeat
python -m train.sklearn_linearsvc --out out/linearsvc --repeat
python -m train.sklearn_mlp --out out/mlp --repeat
```

| Script | Model | Default `--dim` | `--grid` searches |
| :--- | :--- | :--- | :--- |
| `sklearn_logreg` | `SGDClassifier` with log loss | 262144 | C of a full logistic regression (much more time and memory) |
| `sklearn_linearsvc` | `LinearSVC` with C 0.1 | 262144 | C |
| `sklearn_mlp` | `MLPClassifier`, one hidden layer of `--hidden` units (default 256) | 65536 | the hidden size |

All scripts use the window-v1 features. `--repeat` fits the model again with the same seed and stops when the dev score changes. `--max-sentences 300` cuts each split for a smoke test.

The two linear models export one graph: gather one weight row for each id, sum the rows of the token and add the bias. For the SVM, the decision function is the logit. The MLP applies the same sum as its first layer, then adds the bias, applies ReLU and the output layer. The MLP trains one epoch at a time (at most 15, batches of 4096), stops after two epochs with no gain on dev and keeps the best epoch. `tagger.json` of the MLP names the hidden size in the feature parameters.

Each script writes `model.onnx` and `tagger.json`, and stops when the ONNX labels and the scikit-learn labels differ on one token of the test split.

## Benchmark a model

```bash
python -m benchmarks.run --model out/logreg
python -m benchmarks.report
```

## Train on GitHub

The workflow `Train model (no release)` in `.github/workflows/train.yml` runs the steps above. Start it from the Actions tab, or with `gh workflow run train.yml -f arch=mlp -f treebanks=bosque -f seed=13`. It uploads the model directory and the result files as a workflow artifact. A push to a branch named `train-run/<arch>-<seed>`, for example `train-run/mlp-13`, also starts it with that architecture and seed. Any other `train-run/` name runs `logreg` with seed 13. It publishes no package and pushes no commit.

## Data terms

| Treebank | Licence |
| :--- | :--- |
| UD Bosque | CC BY-SA 4.0 |
| UD GSD | CC BY-SA 4.0 |
| UD Porttinari | CC BY 4.0 |
| UD PetroGold | CC BY-SA 4.0 |

`tagger.json` names the licence of each treebank that a model trained on.
