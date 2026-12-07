# Training

The scripts in this folder train the models of the `onnx` engine. The package never imports them. A model directory follows the contract in [docs/onnx.md](../docs/onnx.md).

## Install

```bash
uv venv
uv pip install --prerelease=allow -e ".[onnx,test,train]"
```

The packages of the `train` extra are for training only. They are not dependencies of `tugatagger`.

## Data

`data.py` reads every tagged corpus of `benchmarks/datasets.py` that downloads with no registration. Each dataset gives a train part, a dev part and a test part:

| Dataset kind | Train | Dev | Test |
| :--- | :--- | :--- | :--- |
| UD treebank with train, dev and test files | train file | dev file | test file |
| UD treebank with train and test files (Alienista) | train file, less the dev part | every 10th train sentence, offset 5 | test file |
| UD treebank with only a test file (PUD, PPrincipe) | none | none | test file |
| Corpus that the benchmark scores on every n-th sentence (Mac-Morpho, Tycho Brahe, CORDIAL-SIN) | the other sentences | sentence index % n == n // 2 | sentence index % n == 0, the benchmark rule |
| Corpus that the benchmark scores whole | none | none | all |

Floresta Bosque holds all of UD Bosque, so it gives no training data. Its score is in-domain when Bosque trains. A gated corpus is read only when its `TUGATAGGER_BENCH_<NAME>_DIR` variable is set. Otherwise the script prints one line and skips it.

The leak guard removes from train and dev each sentence that is also in the test part of a dataset, and an assertion checks that none is left. The check compares a key: the words in lower case, with the contractions joined (`de os` gives `dos`), and only the letters and digits. A different tokenization of a sentence gives the same key. Train also loses each sentence that is in the train part of an earlier dataset or in a dev part ("Dup drops").

A non-UD corpus goes through the tagset converters of `tugatagger/tagsets`. A token with no single UPOS stays in the feature window of its neighbours, but it is not a training row ("No UPOS").

```bash
python -m train.data                       # every dataset with a train part
python -m train.data --exclude tycho       # ablation
python -m train.data --sources bosque gsd  # only these
```

The table that `python -m train.data --variant full` prints at UD r2.19, with no gated corpus:

| Dataset | Train sent. | Train tok. | Dev sent. | Dev tok. | Test sent. | Test tok. | No UPOS (train) | Leak drops | Dup drops |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | 6969 | 171289 | 1172 | 28447 | 1167 | 27604 | 0 | 30 | 19 |
| gsd | 9608 | 255050 | 1203 | 32064 | 1200 | 31477 | 0 | 5 | 4 |
| cintil | 29694 | 336772 | 3789 | 46561 | 3840 | 82298 | 0 | 438 | 639 |
| petrogold | 6986 | 197100 | 729 | 22147 | 1039 | 29623 | 0 | 46 | 146 |
| porttinari | 5854 | 117270 | 841 | 16510 | 1683 | 33580 | 0 | 14 | 26 |
| dantestocks | 3030 | 60733 | 500 | 9992 | 501 | 10061 | 0 | 3 | 8 |
| portjur | 1385 | 70864 | 200 | 9404 | 401 | 20345 | 0 | 2 | 17 |
| alienista | 352 | 9664 | 39 | 938 | 400 | 10099 | 0 | 9 | 1 |
| macmorpho | 41025 | 836982 | 5274 | 108254 | 5335 | 107063 | 120694 | 608 | 1106 |
| tycho | 89533 | 1590758 | 5116 | 87202 | 5335 | 88520 | 364548 | 4239 | 2476 |
| cordial-sin | 49734 | 476171 | 6492 | 59647 | 7179 | 60379 | 101447 | 5917 | 2466 |
| pud | 0 | 0 | 0 | 0 | 1000 | 23407 | 0 | 0 | 0 |
| pprincipe | 0 | 0 | 0 | 0 | 1527 | 16800 | 0 | 0 | 0 |
| floresta-bosque | 0 | 0 | 0 | 0 | 9367 | 175058 | 0 | 0 | 0 |

Some train sentences differ from a test sentence only in numbers, for example template lines in DANTEStocks, GSD and Mac-Morpho. The key keeps the digits, so the leak guard keeps these sentences, and they raise the in-domain scores.

"Leak drops" counts the train and dev sentences that the leak guard removed. Most CORDIAL-SIN and Tycho Brahe drops are short spoken or formulaic sentences that are also in a test part ("Pois .", "Sim senhor ."). A sentence with an empty key, for example punctuation only, is never a leak, but train keeps only one copy of it.

### Variants

`--variant clean` (the default) leaves out CORDIAL-SIN and CINTIL, the two corpora under CC BY-NC-ND. They stay test-only benchmarks, and their scores are out-of-domain for a clean model. `--variant full` trains on every source. `tagger.json` records the variant. "Clean" means without the ND corpora. It does not mean safe for commercial use: Tycho Brahe has non-commercial terms, and the commercial terms of Mac-Morpho are unverified, so a clean model also carries a non-commercial note.

### Balance

Mac-Morpho and Tycho Brahe have more tokens than all the pt-PT treebanks together. `--balance` sets a sample weight for each token of a dataset:

| `--balance` | Weight of one token of a dataset with n tokens | Mass of the dataset |
| :--- | :--- | :--- |
| `none` | 1 | n |
| `sqrt` (default) | 1 / sqrt(n) | sqrt(n) |
| `equal` | 1 / n | the same for all |

The weights are scaled so that the weighted token count equals the token count. The macro average of the dev UPOS of the datasets selects the model, and the micro average is printed too.

## Train a model

Each script takes the same options: `--features`, `--out`, `--sources`, `--exclude`, `--balance`, `--dim`, `--quantize`, `--seed`, `--grid`, `--max-sentences` and `--repeat`. The shared steps are in `common.py`.

```bash
python -m train.sklearn_logreg --repeat
python -m train.sklearn_linearsvc --repeat
python -m train.sklearn_mlp --repeat
python -m train.sklearn_mlp --features morph-v1 --repeat
```

| Script | Model | Default `--dim` | `--grid` searches |
| :--- | :--- | :--- | :--- |
| `sklearn_logreg` | `SGDClassifier` with log loss, alpha 1e-6 | 262144 | alpha 1e-7, 3e-7, 1e-6, 3e-6 (alpha is the inverse of C) |
| `sklearn_linearsvc` | `LinearSVC` with C 0.1 | 262144 | C 0.03, 0.1, 0.3, 1 |
| `sklearn_mlp` | `MLPClassifier`, one hidden layer of `--hidden` units (default 256), learning rate 0.003 | 65536 | dim 131072, hidden 256 and 512, learning rate 0.001 and 0.003 |

`--features` selects the feature spec of `tugatagger/features.py`: `window-v1` (default, 20 slots) or `morph-v1` (30 slots, needs the `tugamorph` extra). The model directory defaults to `out/<script name>-<features>`, for example `out/mlp-morph-v1`, and the engine column of `benchmarks.run` is `onnx:mlp-morph-v1`. For `morph-v1`, `tagger.json` records the installed tugamorph version under `features.tugamorph`. The script prints the featurization time of each dim, and the per-form cache of tugamorph analyses keeps it low. `--repeat` fits the model again with the same seed and stops when the dev score changes. `--max-sentences 200` cuts each part of each dataset for a smoke test.

The two linear models export one graph: gather one weight row for each id, sum the rows of the token and add the bias. For the SVM, the decision function is the logit. The MLP applies the same sum as its first layer, then adds the bias, applies ReLU and the output layer. The MLP trains one epoch at a time (at most 15, batches of 4096), stops after two epochs with no gain in macro dev UPOS and keeps the best epoch. `tagger.json` names the hidden size in the `model` text.

Each script writes `model.onnx` and `tagger.json`, and stops when the ONNX labels and the scikit-learn labels differ on one token of a test part. `tagger.json` records the sources, the counts of each dataset, the balance mode and weights, the grid, the selected model, the dev and test UPOS of each dataset, and the terms of each source.

### Model size

The weight table of `model.onnx` has one row per hash bucket, so its size is proportional to `--dim`. `--dim` takes a power of two. With `--grid`, a given `--dim` fixes the dim, and the grid searches the other hyperparameters only. Without `--dim`, the script uses its default dim, and the grid of `sklearn_mlp` uses its own dims. `tagger.json` records the dim in `dim`.

`--quantize int16` is for the two linear models. It stores the weight table as int16 with one float32 scale, `max|W| / 32767`, which cuts the table to half its float32 size. The graph gathers int16 rows, casts them to float32, sums them, multiplies the sum by the scale and adds the bias. Each logit differs from the float32 logit by at most `scale / 2` for each id of the token. `tagger.json` records `quantize` (`none` or `int16`) and `scale` (null when `quantize` is `none`). The engine loads both forms with no change: the input is int64 `features` and the output is float32 `logits`.

## Train a recurrent model

`bilstm_chars.py` trains a neural tagger with torch. It reads the same pooled data, variants and balance weights as the sklearn scripts. Each word goes through a char embedding and a char encoder (`--char-encoder rnn` is a BiLSTM or BiGRU, `cnn` is a width-3 convolution), each with a masked max pool. The word vector joins a hashed lower-case word embedding (2^17 buckets) and, with `--morph` (the default), the mean of the embeddings of the 30 `morph-v1` ids of the word. A 2-layer sentence encoder with 256 units gives the UPOS logits. `--cell lstm|gru` sets the recurrent cell of both encoders, and `--unidirectional` makes them forward-only.

`--word-dropout P` (default 0) hides the word id and the morph ids of each token with probability P, in training only. A hidden token takes id 0, so the model learns to tag it from its characters. Hashed ids fill the whole table, so id 0 is not free: its row is shared with padding and with the words that hash to 0. The exported model and the inference spec do not change.

`--crf` adds a linear-chain CRF on the logits. The loss is the CRF negative log-likelihood, with the sentence weights of `--balance`. Dev and test scores use Viterbi decoding. `model.onnx` still gives the per-token `logits`, and `tagger.json` holds `decode: "viterbi"`, `transitions`, `start` and `end`, as `crf.py` writes them. The `onnx` engine decodes the path with them. The parity check compares the ONNX logits with Viterbi against the torch Viterbi path.

Install torch for training only. The package never imports it:

```bash
uv pip install --prerelease=allow -e ".[onnx,test,train,tugamorph,train-bilstm]"
```

For a CUDA build, add `--index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu124`.

Full training on the GPU, clean variant, with morph features:

```bash
python -m train.bilstm_chars --out out/bilstm-chars-morph --device cuda --epochs 30 --patience 3 --time-budget 14400
```

Options: `--device cuda|cpu`, `--epochs`, `--patience`, `--batch` (sentences, default 32), `--gpu-memory-gb` (a hard cap on the GPU memory of the process, for a shared GPU), `--max-len` (training sentences are cut into pieces of at most this many tokens, default 128), `--lr`, `--max-sentences`, `--time-budget` (seconds), `--no-morph`, plus the data options of the other scripts. Training stops after `--patience` epochs with no gain in macro dev UPOS or at the time budget, and keeps the best epoch. The script exports `model.onnx` (opset 17, dynamic batch and token axes) and `tagger.json`, and stops when the ONNX labels differ from the torch labels on a test sentence. The spec is `chars-morph-v1`, or `chars-v1` with `--no-morph`. `chars-morph-v1` needs `tugamorph`, as `morph-v1` does. `tagger.json` records the architecture in `trained_on.architecture`. The sklearn scripts do not offer the `chars` specs.

### Pretrained word vectors

`--word-vectors PATH` starts the word embedding from a fastText or word2vec text file (`.vec`, or `.vec.gz`; the first line is "count dim"). The script reads the first `--vectors-limit` lines (default 200000; the files are sorted by frequency), hashes each word with the `chars-v1` word id, and sets each embedding row to the mean of the vectors of the words that hash to it. Rows with no word keep the random start. The script prints the number of words read and of rows set. The vector dim must equal the word embedding dim (128 by default): pass `--word-dim` with the dim of the file, for example `--word-dim 300` for the fastText `cc.pt.300.vec.gz` vectors. The vectors only start the table that the ONNX graph holds, so the ONNX contract does not change. `tagger.json` records the file name, its sha256, the limit and the rows set in `trained_on.word_vectors`, and `--word-vectors-licence` adds the licence of the vectors to `data_terms`. The fastText Common Crawl and Wikipedia vectors (https://fasttext.cc/docs/en/crawl-vectors.html) are under CC BY-SA 3.0, so pass `--word-vectors-licence "CC BY-SA 3.0"` for them and keep the attribution and share-alike terms in mind for the published model.

`--encoder transformer` replaces the recurrent sentence encoder with a small self-attention encoder, trained from scratch with no pretrained weights. The word vector goes through a linear projection to `--model-dim` (default 128). Sinusoidal position vectors, computed inside the ONNX graph from the sentence length, are added, so the model tags sentences of any length. `--layers` (default 2) post-norm attention blocks of `--heads` heads (default 4) follow, each with a feed-forward width of twice the model dim. Training masks the padding keys. The graph has the same inputs and outputs as the recurrent model, and `--crf` works with it. `--word-dim 64` shrinks the hashed tables for a small file. `tagger.json` records `encoder`, `model_dim`, `layers`, `heads` and `params` (the parameter count outside the hashed embeddings) in `architecture`, and the script prints the size of `model.onnx`.

## Fine-tune BERTimbau

`bert.py` fine-tunes `neuralmind/bert-base-portuguese-cased` (BERTimbau) for UPOS on the same pooled data, variants and balance weights. BERTimbau is under the MIT licence, and `tagger.json` records it in `data_terms.base_model`. The data terms of the sources apply to the fine-tuned model as for every other model. Only the first WordPiece piece of a word has a label. The learning rate warms up over the first 10 % of the steps and then falls linearly to 0. A sentence of more than `--max-len` pieces is split into runs of whole words.

```bash
uv pip install --prerelease=allow -e ".[onnx,test,train,train-bert,bert]"
python -m train.bert --out out/bertimbau --device cuda --fp16 --epochs 4 --patience 2 --time-budget 14400
```

Options: `--base` (the Hugging Face repo of the pretrained model), `--epochs` (default 4), `--patience`, `--lr` (default 5e-5), `--batch` (chunks, default 16), `--max-len` (pieces of a chunk, default 256), `--fp16`, `--threads`, `--time-budget` (seconds), `--max-sentences`, plus the data options of the other scripts. The script keeps the epoch with the best macro dev UPOS, exports `model.onnx` (opset 17), saves the tokenizer files in the model directory and writes `tagger.json` with the spec `wordpiece-v1`. It stops when the ONNX labels differ from the torch labels on more than 0.1 % of the words of up to 200 test sentences of each dataset. The engine needs the `bert` extra (`tokenizers`) to load the model.

## Train a CRF model

`crf.py` trains a linear-chain CRF with torch (the `train-bilstm` extra). The emissions are the hashed linear model of the sklearn scripts, from `--features` (`window-v1`, `morph-v1` or `lex-v1`). A transition matrix and start and end vectors score the label path. The loss is the negative log-likelihood of the gold path, with the forward algorithm over batches of padded sentences. Each token has its sample weight from `--balance`. A token with no UPOS is summed out of the gold path. Dev scores use Viterbi decoding, and the epoch with the best macro dev UPOS is kept.

```bash
python -m train.crf --features morph-v1 --dim 262144 --device cuda --out out/crf-morph-v1
```

Options: `--device cuda|cpu`, `--dim`, `--quantize none|int16` (the emission graph of `export_linear`), `--optimizer adam|adagrad`, `--lr`, `--epochs`, `--patience`, `--batch`, `--time-budget`, `--no-transitions` (zero transitions: a plain linear model, for a comparison) and the data options of the other scripts. `model.onnx` holds the emission graph, and `tagger.json` has `decode`, `transitions`, `start` and `end`, see [docs/onnx.md](../docs/onnx.md). The script stops when the ONNX emissions with Viterbi give a different path from torch on a test sentence.

## Train a nupyml tagger

`nupyml_taggers.py` trains a sequence tagger of [nupyml](https://github.com/TigreGotico/nupyml) (the `train-nupyml` extra) on the hashed ids of `--features` (`window-v1`, `morph-v1` or `lex-v1`) and exports it with `nupyml.export.to_onnx`. Choose the model with `--model`:

| `--model` | Model | `decode` in `tagger.json` | Grid (macro dev UPOS) |
| :--- | :--- | :--- | :--- |
| `hashed-linear` | Logistic regression of each token | none (argmax) | `l2` 0.1, 0.3, 1, 3 |
| `crf` | Linear-chain CRF, AdaGrad | `viterbi` | `l2` 1e-6 to 1e-3 |
| `perceptron` | Averaged structured perceptron | `viterbi` | 5, 10 or 20 epochs |
| `memm` | Locally normalised chain | `viterbi-local` | `l2` 0.3, 1, 3 |
| `hmm` | Bigram HMM | `viterbi` | `alpha` 0.01, 0.1, 1 |

```bash
python -m train.nupyml_taggers --model crf --features morph-v1 --grid --out out/nupyml-crf-morph-v1
```

Options: `--dim`, `--grid`, `--quantize none|int16` (not for `hmm`), `--repeat` and the data options of the other scripts. A token with no UPOS is no training row. The weights of `--balance` are sentence weights. The HMM reads slot 0 as the word id, so its graph first selects the word slot and the prefix, suffix and shape slots (and the analysis slots of `w0` in `morph-v1` and `lex-v1`) from the spec rows. `tagger.json` is written before the parity check. The script stops when the ONNX labels, with Viterbi for a chain, differ from `predict` of nupyml on more than 0.1 % of the tokens of up to 200 test sentences of each dataset.

## Quantize a model to int8

`quantize_int8.py` makes an int8 copy of a model directory with onnxruntime dynamic quantization. It needs no other package.

```bash
python -m train.quantize_int8 MODEL_DIR OUT_DIR
```

The weights of MatMul, Gemm and LSTM nodes become per-channel int8 with `reduce_range`, a 7-bit weight range. Without it, the U8S8 kernels of an x86 CPU with no VNNI saturate, and a BERTimbau model tags every token as PUNCT. onnxruntime has no dynamic quantizer for GRU, so a GRU node stays float. A Gather node (an embedding table or a hashed weight table) is the second candidate: the script quantizes the model with and without Gather and keeps the variant with the higher tag agreement. It keeps the Gather variant when that model is at most 0.8 times the size of the other and agrees on at least 99.5 % of the tags. A Gather table is stored per tensor as uint8. `--gather yes|no` fixes the choice.

The script copies `tagger.json`, `tokenizer.json` and `tokenizer_config.json`. In `tagger.json` it sets `quantize` to `int8`, lists the quantized op types in `quantize_ops`, sets `reduce_range` to true and names the float folder in `quantized_from`. The keys `decode`, `transitions`, `start` and `end` stay as they are. Then it tags the first 300 sentences of each cached UD test split with both models, and prints the tag agreement for each dataset and overall, the sizes and the words per second. For single-thread speeds, set `OMP_NUM_THREADS=1 TUGATAGGER_ONNX_THREADS=1`. `--sentences` sets the count.

## Benchmark a model

```bash
python -m benchmarks.run --model out/logreg-window-v1
python -m benchmarks.report
```

Each dataset with a train part in the model is in-domain: its benchmark JSON has `in_domain: true`, and `docs/benchmarks.md` marks the score with a star. The test parts are never in training, but they are public benchmark sets. Do not call them held-out.

## Train on GitHub

The workflow `Train model (no release)` in `.github/workflows/train.yml` runs the steps above. Start it from the Actions tab, or with `gh workflow run train.yml -f arch=mlp -f seed=13 -f balance=sqrt -f grid=true -f exclude=tycho`. It uploads the model directory and the result files as a workflow artifact. The dispatch input `arch` also takes `nupyml-<model>`, for example `nupyml-crf`. A push to a branch named `train-run/<arch>-<seed>`, for example `train-run/mlp-13`, also starts it with that architecture and seed. The suffix `-grid` searches the grid, and the suffix `-full` after it trains the full variant, for example `train-run/mlp-13-grid-full`. The suffix `-morph` after those trains the morph-v1 features, for example `train-run/mlp-13-grid-full-morph`. The dispatch input `features` does the same. The dispatch inputs `dim` (a power of two, empty for the default) and `quantize` (`none` or `int16`) set the options of the same names. A bad `dim` or `quantize` fails the run. The workflow uploads the model directory as soon as the training ends, before the benchmark, and uploads the result files in a second artifact even when the benchmark fails, so a failed benchmark never loses a trained model. With no `-morph`, the run uses window-v1. With no `-full`, the run trains the clean variant. A run with no grid repeats the fit with the same seed. A `train-run/` branch with any other name fails the run. It publishes no package and pushes no commit.

## Data terms

| Dataset | Terms |
| :--- | :--- |
| bosque | CC BY-SA 4.0 |
| gsd | CC BY-SA 4.0 |
| cintil | CC BY-NC-ND 4.0 |
| petrogold | CC BY-SA 4.0 |
| porttinari | CC BY 4.0 |
| dantestocks | CC BY 4.0 |
| portjur | CC BY-SA 4.0 |
| alienista | CC BY-SA 4.0 |
| macmorpho | Distributed with permission of NILC through the NLTK package. Commercial terms unverified |
| tycho | Academic and pedagogic use only, no commercial use, no redistribution (Tycho Brahe terms of use) |
| cordial-sin | CC BY-NC-ND 4.0 (stated in the XML of the corpus). Evaluate only, never redistribute |

The project trains on data with non-commercial terms. `tagger.json` names the terms of each source in `data_terms`. When a source has non-commercial or unverified commercial terms, `non_commercial_note` names it, and the model carries those terms.
