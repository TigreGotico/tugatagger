# Benchmarks

<!-- agent-hint
covers: UPOS accuracy of every engine on each treebank and corpus, the FEATS scores, the excluded tokens and the sources of the data
source: benchmarks/results/*.json, benchmarks/report.py
generated: yes, by python -m benchmarks.report. Edit the generator, never a number
verify: .venv/bin/python -m pytest -q tests/test_benchmarks.py::test_docs_page_matches_result_files
see: tagsets.md
-->

Each engine tags the test split of every open Universal Dependencies (UD) Portuguese treebank, and four other Portuguese corpora whose tags tugatagger converts to UPOS. The score is UPOS accuracy in percent.

![UPOS accuracy of the best engine per dataset: bosque 97.8%, bosque pt-BR 97.8%, bosque pt-PT 97.9%, gsd 94.0%, pud 92.0%, cintil 94.2%, petrogold 96.2%, porttinari 96.0%, dantestocks 85.5%, portjur 95.0%, pprincipe 95.2%, alienista 95.5%, floresta-bosque 96.3%, floresta-bosque pt-BR 96.6%, floresta-bosque pt-PT 96.1%, macmorpho 92.8%, tycho 90.5%, cordial-sin 87.8%](img/benchmarks.png)

`img/plot_benchmarks.py` makes this figure from `benchmarks/results/*.json`. The figure leaves out the baseline and ablation columns (`dummy`, `dummy+tugamorph`, `lexicon`, `rules+tugamorph`, `rules+lexicon`) to stay within the eight series colours.

## Results

| Dataset | Variety | Tokens | dummy | dummy+tugamorph | lexicon | brill | rules | rules+tugamorph+lexicon | onnx:logreg | onnx:linearsvc | onnx:mlp | rules+tugamorph | rules+lexicon | spacy | stanza |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | pt-PT+pt-BR | 27604 | 75.27 | 72.87 | 68.96 | 91.03 | 79.44 | 80.77 | 94.38* | 94.87* | 94.68* | 80.74 | 79.44 | 97.69* | 97.80* |
| bosque pt-BR | pt-BR | 10313 | 76.22 | 73.38 | 69.12 | 90.85 | 80.36 | 81.38 | 94.67* | 94.98* | 94.61* | 81.36 | 80.36 | 97.31* | 97.80* |
| bosque pt-PT | pt-PT | 17291 | 74.70 | 72.56 | 68.87 | 91.14 | 78.88 | 80.40 | 94.22* | 94.80* | 94.73* | 80.37 | 78.88 | 97.91* | 97.81* |
| gsd | pt-BR | 31477 | 75.93 | 73.12 | 67.74 | 84.84 | 80.81 | 81.69 | 91.44 | 92.36 | 90.84 | 81.71 | 80.81 | 93.15 | 93.95 |
| pud | unspecified | 23407 | 74.82 | 73.40 | 69.96 | 85.44 | 79.69 | 81.69 | 90.18 | 90.72 | 90.03 | 81.68 | 79.69 | 91.42 | 92.04 |
| cintil | pt-PT (inferred) | 82298 | 75.86 | 73.49 | 69.37 | 88.84 | 81.00 | 83.10 | 84.99 | 85.93 | 85.49 | 83.09 | 81.00 | 93.40 | 94.18 |
| petrogold | pt-BR | 29623 | 77.22 | 74.54 | 73.35 | 87.01 | 80.23 | 79.49 | 93.10 | 93.92 | 92.69 | 79.49 | 80.23 | 94.50 | 96.18 |
| porttinari | pt-BR (inferred) | 33580 | 76.28 | 74.82 | 71.21 | 87.95 | 80.44 | 82.64 | 93.26 | 94.43 | 92.54 | 82.66 | 80.44 | 95.11 | 96.03 |
| dantestocks | pt-BR | 10061 | 62.32 | 61.79 | 57.99 | 65.19 | 65.67 | 66.56 | 72.20 | 72.17 | 71.68 | 66.57 | 65.67 | 81.22 | 85.48 |
| portjur | pt-BR (inferred) | 20345 | 76.96 | 74.96 | 72.96 | 87.91 | 80.46 | 81.43 | 92.03 | 93.50 | 92.23 | 81.41 | 80.46 | 93.64 | 95.00 |
| pprincipe | pt-BR (inferred) | 16800 | 72.20 | 76.41 | 74.95 | 86.68 | 76.92 | 83.45 | 90.64 | 91.03 | 89.98 | 83.43 | 76.92 | 92.02 | 95.15 |
| alienista | pt-BR (inferred) | 10099 | 73.41 | 74.55 | 71.93 | 86.60 | 77.78 | 81.87 | 91.01 | 92.21 | 91.28 | 81.84 | 77.78 | 93.34 | 95.47 |
| floresta-bosque | pt-PT+pt-BR | 206508 | 76.67 | 77.52 | 76.10 | 93.18 | 81.23 | 85.20 | 95.20* | 95.17* | 95.32* | 85.19 | 81.23 | 95.90* | 96.31* |
| floresta-bosque pt-BR | pt-BR | 77201 | 77.61 | 78.27 | 76.88 | 94.01 | 81.90 | 85.68 | 95.88* | 95.68* | 95.89* | 85.66 | 81.90 | 96.17* | 96.64* |
| floresta-bosque pt-PT | pt-PT | 129307 | 76.11 | 77.07 | 75.64 | 92.68 | 80.83 | 84.91 | 94.79* | 94.87* | 94.98* | 84.90 | 80.83 | 95.73* | 96.11* |
| macmorpho | pt-BR | 121657 | 75.96 | 74.87 | 70.40 | 84.78 | 79.97 | 82.44 | 90.03 | 90.81 | 88.82 | 82.43 | 79.97 | 91.83 | 92.77 |
| tycho | historical, mixed | 93641 | 69.62 | 71.60 | 68.40 | 81.21 | 73.17 | 77.62 | 85.65 | 86.87 | 86.29 | 77.62 | 73.17 | 87.71 | 90.52 |
| cordial-sin | pt-PT dialects | 66032 | 71.92 | 76.00 | 75.50 | 80.49 | 77.52 | 82.76 | 85.79 | 86.25 | 83.75 | 82.76 | 77.52 | 86.75 | 87.85 |

The columns are the engines. `dummy` and `rules` run with the optional packages `tugamorph` and `tugalex` blocked. `dummy+tugamorph` and `rules+tugamorph` run with `tugamorph` installed and `tugalex` blocked. `rules+lexicon` runs with `tugalex` installed and `tugamorph` blocked. `lexicon`, `brill` and `rules+tugamorph+lexicon` run with both packages installed. `spacy` is the spaCy model `pt_core_news_lg` and `stanza` is the Stanza `pt` pipeline. Both are optional comparison engines that tugatagger does not depend on, and their pretrained models ship outside this repository. A column shows only after a benchmark run measures it. A treebank with sentence-level varieties has one extra row for each variety. Each `onnx:<name>` column is the model in the directory `<name>`, trained by `train/sklearn_<name>.py`: `logreg` is a logistic regression, `linearsvc` a linear SVM and `mlp` a multilayer perceptron. The result file names the training datasets of each model. A star marks an in-domain score: the model trained on the train part of that dataset, or the dataset holds a training treebank. An in-domain score is on a public test part that the model never saw, but it is not a held-out score.

## Method

- Gold: the syntactic words of a UD treebank, with multiword tokens split. The input to each engine is the gold words joined by one space, so a contraction such as "do" is the two words "de o". Every engine is scored on the same gold tokens.
- Other corpora: the native tags (Mac-Morpho, Tycho Brahe, CORDIAL-SIN, Floresta) convert to UPOS through `tugatagger.tagsets`. A tag that the tagset documentation does not cover has no UPOS, and its token is excluded from the score. The result file lists the excluded count. Where the documentation leaves the class open (for example a participle can be a verb or an adjective), any listed UPOS counts as correct. Mac-Morpho, Tycho Brahe and CORDIAL-SIN have no split, so the runner scores a fixed sample of every n-th sentence, named in the split column.
- onnx:*: the training and dev data exclude every sentence that is also in the test part of a dataset, except in Floresta Bosque, which holds all of UD Bosque. `train/data.py` checks this by sentence key. Some train sentences differ from a test sentence only in numbers (template lines in DANTEStocks, GSD and Mac-Morpho), and these raise the in-domain scores.
- spacy, stanza: the pretrained models of the two libraries are not trained by this repository. `pt_core_news_lg` lists "UD Portuguese Bosque v2.8" (and WikiNER, for entities only) in the `sources` of its `meta.json`. The default Stanza `pt` pipeline uses the `bosque` models for the tokenizer, the multiword tokens and the tagger (`default_processors` for `pt` in Stanza `resources.json`: `tokenize: bosque_nocharlm`, `mwt: bosque`, `pos: bosque_charlm`). Bosque is therefore in-domain for both engines, and so is Floresta Bosque, which holds all of UD Bosque. The model card names the treebank and release (v2.8 for spaCy), not the split, so the Bosque test part may overlap with the training data of an engine. No other treebank is in-domain for either engine. Stanza has other packages (`gsd`, `cintil`, `petrogold`, `dantestocks`, `porttinari`) that the benchmark does not use. Stanza gives a multiword token ("do") one token with the tag of its first word, as the `rules` and `onnx` engines do.
- brill: its Portuguese model is `pt_bosque-ud-brill`. Its Bosque scores are in-domain, and the overlap of its training split with the Bosque test split is not checked.
- Alignment: the gold tokens and the engine tokens lie over the same text without spaces. A gold token takes the tag of the engine token that starts at the same character. If that engine token ends elsewhere, the token counts as wrong and is listed under `unaligned_tokens` in the result file. `unaligned_tokens` counts the scored gold tokens that no engine token covers exactly. CINTIL marks the pieces of a multiword token (`de_` + `o`, `encontrá#` + `-la`). The loader removes the marks, so the gold words are those of the other treebanks.
- Raw text: a UD treebank is also scored on the `# text` line of each sentence, which the engine tokenises itself. A gold token is a surface token ("do", "Vi-o"). A multiword token has the UPOS of its first syntactic word, which is the tag that the `rules` and `onnx` engines give to a contraction or to a verb with an enclitic. The result file holds this as `surface_accuracy`, `surface_tokens` and `surface_unaligned_tokens` for each engine. The score shows a mismatch between the tokens of training and the tokens of the engine, which the syntactic-word input hides.
- Abbreviations: `tugatagger/data/abbreviations.json` comes from the same test splits that the benchmark scores. The tokenizer score on those splits is therefore in-sample.
- Data: each treebank downloads on demand from its UD release tag into a cache directory, and never enters this repository. Set `TUGATAGGER_BENCH_CACHE` to move the cache. CORDIAL-SIN (CC BY-NC-ND) also downloads to the cache, for evaluation only. The corpora behind a registration or click-through licence read from the directory in `TUGATAGGER_BENCH_<NAME>_DIR`, for example `TUGATAGGER_BENCH_CINTIL_DEFINITIONS_DIR`.
- CINTIL corpora: `cintil-definitions`, `cintil-upos` and `cintil-corpus` are for evaluation only. The runner scores one sentence in 3 (`cintil-definitions`) or in 10 (`cintil-upos`, `cintil-corpus`), which gives about 100 000 tokens each. `cintil-upos` holds a contraction ("ao") as one token with the tag of its first word. A check by sentence text (sentences of 15 characters or more) found that 63% of the `cintil-upos` sample and 10% of the `cintil-corpus` sample also occur in a split of the UD CINTIL treebank, and none of the `cintil-definitions` sample does. A model that trained on UD CINTIL has seen those sentences.
- Run: `python -m benchmarks.run` writes the result files, and `python -m benchmarks.report` writes this page. A run replaces the columns it measures and keeps the other columns of the file, so `--engine spacy` updates one column. An engine that no run measured since it was added has no `surface_accuracy`.
- Tagger version: tugatagger 3.1.2a1.

## FEATS

The engines that read UD features are `rules+tugamorph+lexicon`, `rules+tugamorph`. They take the verb features (Mood, Tense, VerbForm, Person, Number) and the participle Gender and Number from tugamorph, through the table `tugatagger/tagsets/tugamorph_ud.json`. The other engines give no FEATS, so their cells hold "n/a" and not 0. `rules` runs with tugamorph blocked and reads none either.

![Accuracy on each of the six features per dataset, and the exact match on the six features: bosque 14.4%, gsd 7.3%, pud 0.0%, cintil 16.9%, petrogold 15.7%, porttinari 19.7%, dantestocks 15.7%, portjur 13.1%, pprincipe 23.5%, alienista 20.0%, floresta-bosque 19.4%, tycho 11.0%, cordial-sin 36.6%](img/benchmarks-feats.png)

`img/plot_benchmarks.py` makes this figure from `benchmarks/results/*.json`. The data is in `img/benchmarks-feats.json`.

Three scores, each in percent, over the scored tokens of the gold:

- FEATS exact match: the predicted features equal all gold features, on tokens where the gold has any feature. The engine reads six features only, so a token with a gold feature outside them (PronType, Definite, Degree) never matches.
- Exact match on the six features: the same test with both sides cut to Mood, Tense, VerbForm, Person, Number and Gender, on tokens where the gold has any of them.
- AllTags: the UPOS is correct and the predicted features equal the gold features, on every scored token. A token with no features on both sides counts as correct.

| FEATS exact match | dummy | dummy+tugamorph | lexicon | brill | rules | rules+tugamorph+lexicon | onnx:logreg | onnx:linearsvc | onnx:mlp | rules+tugamorph | rules+lexicon | spacy | stanza |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | n/a | n/a | n/a | n/a | n/a | 12.46 | n/a | n/a | n/a | 12.38 | n/a | n/a | n/a |
| gsd | n/a | n/a | n/a | n/a | n/a | 5.22 | n/a | n/a | n/a | 5.17 | n/a | n/a | n/a |
| pud | n/a | n/a | n/a | n/a | n/a | 0.04 | n/a | n/a | n/a | 0.04 | n/a | n/a | n/a |
| cintil | n/a | n/a | n/a | n/a | n/a | 16.23 | n/a | n/a | n/a | 16.16 | n/a | n/a | n/a |
| petrogold | n/a | n/a | n/a | n/a | n/a | 11.93 | n/a | n/a | n/a | 11.93 | n/a | n/a | n/a |
| porttinari | n/a | n/a | n/a | n/a | n/a | 17.03 | n/a | n/a | n/a | 16.96 | n/a | n/a | n/a |
| dantestocks | n/a | n/a | n/a | n/a | n/a | 12.75 | n/a | n/a | n/a | 12.71 | n/a | n/a | n/a |
| portjur | n/a | n/a | n/a | n/a | n/a | 9.28 | n/a | n/a | n/a | 9.21 | n/a | n/a | n/a |
| pprincipe | n/a | n/a | n/a | n/a | n/a | 22.15 | n/a | n/a | n/a | 22.08 | n/a | n/a | n/a |
| alienista | n/a | n/a | n/a | n/a | n/a | 18.63 | n/a | n/a | n/a | 18.53 | n/a | n/a | n/a |
| floresta-bosque | n/a | n/a | n/a | n/a | n/a | 8.70 | n/a | n/a | n/a | 8.70 | n/a | n/a | n/a |
| tycho | n/a | n/a | n/a | n/a | n/a | 11.01 | n/a | n/a | n/a | 11.01 | n/a | n/a | n/a |
| cordial-sin | n/a | n/a | n/a | n/a | n/a | 36.66 | n/a | n/a | n/a | 36.65 | n/a | n/a | n/a |

| Exact match on the six features | dummy | dummy+tugamorph | lexicon | brill | rules | rules+tugamorph+lexicon | onnx:logreg | onnx:linearsvc | onnx:mlp | rules+tugamorph | rules+lexicon | spacy | stanza |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | n/a | n/a | n/a | n/a | n/a | 14.51 | n/a | n/a | n/a | 14.41 | n/a | n/a | n/a |
| gsd | n/a | n/a | n/a | n/a | n/a | 7.35 | n/a | n/a | n/a | 7.28 | n/a | n/a | n/a |
| pud | n/a | n/a | n/a | n/a | n/a | 0.04 | n/a | n/a | n/a | 0.04 | n/a | n/a | n/a |
| cintil | n/a | n/a | n/a | n/a | n/a | 17.02 | n/a | n/a | n/a | 16.94 | n/a | n/a | n/a |
| petrogold | n/a | n/a | n/a | n/a | n/a | 15.67 | n/a | n/a | n/a | 15.66 | n/a | n/a | n/a |
| porttinari | n/a | n/a | n/a | n/a | n/a | 19.76 | n/a | n/a | n/a | 19.68 | n/a | n/a | n/a |
| dantestocks | n/a | n/a | n/a | n/a | n/a | 15.76 | n/a | n/a | n/a | 15.70 | n/a | n/a | n/a |
| portjur | n/a | n/a | n/a | n/a | n/a | 13.15 | n/a | n/a | n/a | 13.08 | n/a | n/a | n/a |
| pprincipe | n/a | n/a | n/a | n/a | n/a | 23.58 | n/a | n/a | n/a | 23.50 | n/a | n/a | n/a |
| alienista | n/a | n/a | n/a | n/a | n/a | 20.10 | n/a | n/a | n/a | 20.00 | n/a | n/a | n/a |
| floresta-bosque | n/a | n/a | n/a | n/a | n/a | 19.38 | n/a | n/a | n/a | 19.38 | n/a | n/a | n/a |
| tycho | n/a | n/a | n/a | n/a | n/a | 11.01 | n/a | n/a | n/a | 11.01 | n/a | n/a | n/a |
| cordial-sin | n/a | n/a | n/a | n/a | n/a | 36.66 | n/a | n/a | n/a | 36.65 | n/a | n/a | n/a |

| AllTags (UPOS and FEATS) | dummy | dummy+tugamorph | lexicon | brill | rules | rules+tugamorph+lexicon | onnx:logreg | onnx:linearsvc | onnx:mlp | rules+tugamorph | rules+lexicon | spacy | stanza |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | n/a | n/a | n/a | n/a | n/a | 37.83 | n/a | n/a | n/a | 37.77 | n/a | n/a | n/a |
| gsd | n/a | n/a | n/a | n/a | n/a | 56.85 | n/a | n/a | n/a | 56.87 | n/a | n/a | n/a |
| pud | n/a | n/a | n/a | n/a | n/a | 32.23 | n/a | n/a | n/a | 32.23 | n/a | n/a | n/a |
| cintil | n/a | n/a | n/a | n/a | n/a | 46.07 | n/a | n/a | n/a | 46.05 | n/a | n/a | n/a |
| petrogold | n/a | n/a | n/a | n/a | n/a | 36.55 | n/a | n/a | n/a | 36.54 | n/a | n/a | n/a |
| porttinari | n/a | n/a | n/a | n/a | n/a | 46.50 | n/a | n/a | n/a | 46.50 | n/a | n/a | n/a |
| dantestocks | n/a | n/a | n/a | n/a | n/a | 40.42 | n/a | n/a | n/a | 40.43 | n/a | n/a | n/a |
| portjur | n/a | n/a | n/a | n/a | n/a | 40.31 | n/a | n/a | n/a | 40.29 | n/a | n/a | n/a |
| pprincipe | n/a | n/a | n/a | n/a | n/a | 49.10 | n/a | n/a | n/a | 49.05 | n/a | n/a | n/a |
| alienista | n/a | n/a | n/a | n/a | n/a | 46.22 | n/a | n/a | n/a | 46.17 | n/a | n/a | n/a |
| floresta-bosque | n/a | n/a | n/a | n/a | n/a | 61.65 | n/a | n/a | n/a | 61.67 | n/a | n/a | n/a |
| tycho | n/a | n/a | n/a | n/a | n/a | 59.14 | n/a | n/a | n/a | 59.18 | n/a | n/a | n/a |
| cordial-sin | n/a | n/a | n/a | n/a | n/a | 69.58 | n/a | n/a | n/a | 69.58 | n/a | n/a | n/a |

The next table gives the accuracy on each feature separately. A feature is scored on the tokens where the gold has it, and the engine counts as wrong when it predicts another value or none. The cell shows the accuracy and, in brackets, the number of gold tokens. The engine reads Number and Gender on verbs and participles only, so a nominal token with a gold Number or Gender counts as wrong.

| Dataset | Engine | Mood | Tense | VerbForm | Person | Number | Gender |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | rules+tugamorph+lexicon | 77.04 (1960) | 74.99 (1859) | 81.38 (3207) | 66.32 (2307) | 14.79 (16145) | 5.01 (13256) |
| bosque | rules+tugamorph | 76.17 (1960) | 74.99 (1859) | 80.82 (3207) | 65.58 (2307) | 14.62 (16145) | 5.01 (13256) |
| gsd | rules+tugamorph+lexicon | 82.33 (300) | 80.22 (273) | 85.74 (554) | 70.98 (348) | 6.74 (5831) | 2.15 (5265) |
| gsd | rules+tugamorph | 81.00 (300) | 80.22 (273) | 85.02 (554) | 69.83 (348) | 6.62 (5831) | 2.15 (5265) |
| pud | rules+tugamorph+lexicon | 86.86 (1765) | 74.71 (1704) | 77.78 (9) | 64.32 (2416) | 16.81 (13912) | 5.08 (12281) |
| pud | rules+tugamorph | 86.06 (1765) | 74.71 (1704) | 77.78 (9) | 63.70 (2416) | 16.63 (13912) | 5.08 (12281) |
| cintil | rules+tugamorph+lexicon | 80.04 (6122) | 77.80 (5951) | 82.87 (9713) | 68.03 (7333) | 17.00 (41986) | 5.42 (34780) |
| cintil | rules+tugamorph | 79.50 (6122) | 77.80 (5951) | 82.52 (9713) | 67.57 (7333) | 16.85 (41986) | 5.42 (34780) |
| petrogold | rules+tugamorph+lexicon | 76.34 (1644) | 74.95 (1569) | 85.53 (3511) | 74.28 (1746) | 18.49 (17450) | 11.84 (15613) |
| petrogold | rules+tugamorph | 76.28 (1644) | 74.95 (1569) | 85.39 (3511) | 74.00 (1746) | 18.45 (17450) | 11.84 (15613) |
| porttinari | rules+tugamorph+lexicon | 78.38 (2900) | 76.12 (2827) | 82.69 (4524) | 60.61 (3775) | 18.61 (16911) | 5.73 (12909) |
| porttinari | rules+tugamorph | 77.86 (2900) | 76.12 (2827) | 82.29 (4524) | 60.13 (3775) | 18.46 (16911) | 5.73 (12909) |
| dantestocks | rules+tugamorph+lexicon | 52.87 (715) | 60.03 (593) | 65.51 (1006) | 49.06 (799) | 15.84 (3579) | 4.81 (2659) |
| dantestocks | rules+tugamorph | 52.59 (715) | 60.03 (593) | 65.31 (1006) | 48.81 (799) | 15.70 (3579) | 4.81 (2659) |
| portjur | rules+tugamorph+lexicon | 72.26 (804) | 71.63 (779) | 81.79 (1900) | 49.51 (1218) | 13.07 (10798) | 7.77 (9019) |
| portjur | rules+tugamorph | 71.27 (804) | 71.63 (779) | 81.37 (1900) | 48.85 (1218) | 12.80 (10798) | 7.77 (9019) |
| pprincipe | rules+tugamorph+lexicon | 79.89 (2253) | 78.74 (2178) | 82.84 (2925) | 49.40 (3518) | 23.40 (8842) | 3.76 (5688) |
| pprincipe | rules+tugamorph | 79.49 (2253) | 78.70 (2178) | 82.53 (2925) | 49.18 (3518) | 23.29 (8842) | 3.76 (5688) |
| alienista | rules+tugamorph+lexicon | 82.03 (996) | 77.78 (972) | 84.31 (1428) | 57.88 (1441) | 19.46 (5319) | 4.21 (3942) |
| alienista | rules+tugamorph | 81.43 (996) | 77.78 (972) | 83.68 (1428) | 57.25 (1441) | 19.21 (5319) | 4.21 (3942) |
| floresta-bosque | rules+tugamorph+lexicon | n/a | n/a | 78.66 (26537) | n/a | n/a | n/a |
| floresta-bosque | rules+tugamorph | n/a | n/a | 78.20 (26537) | n/a | n/a | n/a |
| tycho | rules+tugamorph+lexicon | 66.82 (10357) | 56.41 (10194) | 74.98 (15641) | n/a | 6.53 (8747) | 6.47 (6535) |
| tycho | rules+tugamorph | 66.81 (10357) | 56.40 (10194) | 74.66 (15641) | n/a | 6.53 (8747) | 6.47 (6535) |
| cordial-sin | rules+tugamorph+lexicon | 82.17 (9799) | 56.25 (9709) | 81.69 (12771) | 79.67 (9897) | 59.71 (13928) | 3.97 (3828) |
| cordial-sin | rules+tugamorph | 82.16 (9799) | 56.24 (9709) | 81.61 (12771) | 79.60 (9897) | 59.64 (13928) | 3.97 (3828) |

The same features on gold verbs and auxiliaries only (gold UPOS VERB or AUX). A verb with a gold feature counts as wrong when the engine predicts another value or none. This is the fair test for an engine that reads verb features only.

| Dataset | Engine | Mood | Tense | VerbForm | Person | Number | Gender |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | rules+tugamorph+lexicon | 77.04 (1960) | 74.99 (1859) | 81.38 (3207) | 76.58 (1998) | 78.55 (2452) | 83.04 (448) |
| bosque | rules+tugamorph | 76.17 (1960) | 74.99 (1859) | 80.82 (3207) | 75.73 (1998) | 77.81 (2452) | 83.04 (448) |
| gsd | rules+tugamorph+lexicon | 82.33 (300) | 80.22 (273) | 85.74 (554) | 80.19 (308) | 82.37 (397) | 86.52 (89) |
| gsd | rules+tugamorph | 81.00 (300) | 80.22 (273) | 85.02 (554) | 78.90 (308) | 81.36 (397) | 86.52 (89) |
| pud | rules+tugamorph+lexicon | 86.86 (1765) | 74.71 (1704) | 77.78 (9) | 87.01 (1786) | 86.86 (2154) | 83.70 (368) |
| pud | rules+tugamorph | 86.06 (1765) | 74.71 (1704) | 77.78 (9) | 86.17 (1786) | 86.12 (2154) | 83.70 (368) |
| cintil | rules+tugamorph+lexicon | 80.04 (6122) | 77.80 (5951) | 82.87 (9713) | 77.94 (6401) | 79.78 (7830) | 84.37 (1427) |
| cintil | rules+tugamorph | 79.50 (6122) | 77.80 (5951) | 82.52 (9713) | 77.41 (6401) | 79.35 (7830) | 84.37 (1427) |
| petrogold | rules+tugamorph+lexicon | 76.34 (1644) | 74.95 (1569) | 85.53 (3511) | 77.53 (1673) | 83.90 (2813) | 91.75 (1140) |
| petrogold | rules+tugamorph | 76.28 (1644) | 74.95 (1569) | 85.39 (3511) | 77.23 (1673) | 83.72 (2813) | 91.75 (1140) |
| porttinari | rules+tugamorph+lexicon | 78.38 (2900) | 76.12 (2827) | 82.54 (4336) | 77.90 (2937) | 79.16 (3359) | 80.33 (422) |
| porttinari | rules+tugamorph | 77.86 (2900) | 76.12 (2827) | 82.13 (4336) | 77.29 (2937) | 78.62 (3359) | 80.33 (422) |
| dantestocks | rules+tugamorph+lexicon | 52.87 (715) | 60.03 (593) | 65.30 (1000) | 54.44 (720) | 58.91 (791) | 77.46 (71) |
| dantestocks | rules+tugamorph | 52.59 (715) | 60.03 (593) | 65.10 (1000) | 54.17 (720) | 58.66 (791) | 77.46 (71) |
| portjur | rules+tugamorph+lexicon | 72.26 (804) | 71.63 (779) | 81.67 (1784) | 72.74 (829) | 78.13 (1372) | 83.98 (543) |
| portjur | rules+tugamorph | 71.27 (804) | 71.63 (779) | 81.22 (1784) | 71.77 (829) | 77.55 (1372) | 83.98 (543) |
| pprincipe | rules+tugamorph+lexicon | 79.89 (2253) | 78.74 (2178) | 83.08 (2825) | 76.87 (2261) | 81.15 (2355) | 81.91 (94) |
| pprincipe | rules+tugamorph | 79.49 (2253) | 78.70 (2178) | 82.76 (2825) | 76.51 (2261) | 80.81 (2355) | 81.91 (94) |
| alienista | rules+tugamorph+lexicon | 82.03 (996) | 77.78 (972) | 84.98 (1358) | 83.65 (997) | 83.32 (1073) | 78.95 (76) |
| alienista | rules+tugamorph | 81.43 (996) | 77.78 (972) | 84.32 (1358) | 82.75 (997) | 82.48 (1073) | 78.95 (76) |
| floresta-bosque | rules+tugamorph+lexicon | n/a | n/a | 78.66 (26537) | n/a | n/a | n/a |
| floresta-bosque | rules+tugamorph | n/a | n/a | 78.20 (26537) | n/a | n/a | n/a |
| tycho | rules+tugamorph+lexicon | 66.82 (10357) | 56.41 (10194) | 74.98 (15641) | n/a | 78.82 (458) | 76.55 (516) |
| tycho | rules+tugamorph | 66.81 (10357) | 56.40 (10194) | 74.66 (15641) | n/a | 78.82 (458) | 76.55 (516) |
| cordial-sin | rules+tugamorph+lexicon | 82.17 (9799) | 56.25 (9709) | 81.69 (12771) | 79.67 (9897) | 82.49 (10015) | 65.26 (213) |
| cordial-sin | rules+tugamorph | 82.16 (9799) | 56.24 (9709) | 81.61 (12771) | 79.60 (9897) | 82.40 (10015) | 65.26 (213) |

False positives: the values that the engine predicts and the gold does not give, counted per feature over all scored tokens. A value counts when the gold token has another value or none of that feature. The counts come from the `values` block of each result file.

| Dataset | Engine | Mood | Tense | VerbForm | Person | Number | Gender |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | rules+tugamorph+lexicon | 315 | 353 | 776 | 295 | 159 | 58 |
| bosque | rules+tugamorph | 304 | 353 | 766 | 284 | 159 | 58 |
| gsd | rules+tugamorph+lexicon | 1841 | 1793 | 3361 | 1841 | 2568 | 760 |
| gsd | rules+tugamorph | 1817 | 1793 | 3337 | 1817 | 2547 | 760 |
| pud | rules+tugamorph+lexicon | 277 | 449 | 3180 | 256 | 145 | 50 |
| pud | rules+tugamorph | 266 | 449 | 3155 | 246 | 145 | 50 |
| cintil | rules+tugamorph+lexicon | 928 | 952 | 2252 | 842 | 836 | 256 |
| cintil | rules+tugamorph | 892 | 952 | 2217 | 807 | 828 | 256 |
| petrogold | rules+tugamorph+lexicon | 187 | 247 | 1147 | 145 | 75 | 10 |
| petrogold | rules+tugamorph | 182 | 247 | 1146 | 144 | 75 | 10 |
| porttinari | rules+tugamorph+lexicon | 368 | 385 | 858 | 352 | 290 | 57 |
| porttinari | rules+tugamorph | 346 | 385 | 839 | 333 | 279 | 57 |
| dantestocks | rules+tugamorph+lexicon | 107 | 113 | 239 | 94 | 51 | 4 |
| dantestocks | rules+tugamorph | 101 | 113 | 233 | 88 | 48 | 4 |
| portjur | rules+tugamorph+lexicon | 308 | 279 | 630 | 284 | 213 | 36 |
| portjur | rules+tugamorph | 287 | 279 | 609 | 263 | 213 | 36 |
| pprincipe | rules+tugamorph+lexicon | 76 | 114 | 187 | 149 | 36 | 4 |
| pprincipe | rules+tugamorph | 74 | 114 | 185 | 146 | 35 | 4 |
| alienista | rules+tugamorph+lexicon | 94 | 127 | 178 | 86 | 52 | 1 |
| alienista | rules+tugamorph | 87 | 127 | 174 | 82 | 52 | 1 |
| floresta-bosque | rules+tugamorph+lexicon | 13821 | 13256 | 4581 | 13823 | 19304 | 5481 |
| floresta-bosque | rules+tugamorph | 13614 | 13256 | 4497 | 13616 | 19097 | 5481 |
| tycho | rules+tugamorph+lexicon | 1791 | 2684 | 2811 | 8758 | 10221 | 1611 |
| tycho | rules+tugamorph | 1662 | 2684 | 2732 | 8628 | 10091 | 1611 |
| cordial-sin | rules+tugamorph+lexicon | 459 | 3026 | 903 | 627 | 974 | 626 |
| cordial-sin | rules+tugamorph | 444 | 3026 | 896 | 618 | 967 | 626 |

A treebank can give FEATS to some tokens only. This table counts what the gold itself gives, before any engine runs. A dataset with 0 tokens with FEATS has no FEATS score.

| Dataset | Tokens | With FEATS | Verbs and auxiliaries | With FEATS | Mood | Tense | VerbForm | Person | Number | Gender |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | 27604 | 17738 | 3216 | 3214 (99.9%) | 1960 | 1859 | 3207 | 2307 | 16145 | 13256 |
| gsd | 31477 | 7025 | 3466 | 555 (16.0%) | 300 | 273 | 554 | 348 | 5831 | 5265 |
| pud | 23407 | 14389 | 2839 | 2156 (75.9%) | 1765 | 1704 | 9 | 2416 | 13912 | 12281 |
| cintil | 82298 | 46160 | 9841 | 9835 (99.9%) | 6122 | 5951 | 9713 | 7333 | 41986 | 34780 |
| petrogold | 29623 | 19506 | 3512 | 3511 (100.0%) | 1644 | 1569 | 3511 | 1746 | 17450 | 15613 |
| porttinari | 33580 | 19362 | 4336 | 4336 (100.0%) | 2900 | 2827 | 4524 | 3775 | 16911 | 12909 |
| dantestocks | 10061 | 4572 | 1000 | 1000 (100.0%) | 715 | 593 | 1006 | 799 | 3579 | 2659 |
| portjur | 20345 | 12103 | 1784 | 1784 (100.0%) | 804 | 779 | 1900 | 1218 | 10798 | 9019 |
| pprincipe | 16800 | 10008 | 2825 | 2825 (100.0%) | 2253 | 2178 | 2925 | 3518 | 8842 | 5688 |
| alienista | 10099 | 5997 | 1358 | 1358 (100.0%) | 996 | 972 | 1428 | 1441 | 5319 | 3942 |
| floresta-bosque | 206508 | 59113 | 26537 | 26537 (100.0%) | 0 | 0 | 26537 | 0 | 0 | 0 |
| macmorpho | 121657 | 0 | 14082 | 0 (0.0%) | 0 | 0 | 0 | 0 | 0 | 0 |
| tycho | 93641 | 28649 | 15642 | 15641 (100.0%) | 10357 | 10194 | 15641 | 0 | 8747 | 6535 |
| cordial-sin | 66032 | 19670 | 12771 | 12771 (100.0%) | 9799 | 9709 | 12771 | 9897 | 13928 | 3828 |

UD values that the gold has and the engine never predicts on any dataset:

- rules+tugamorph+lexicon: Mood=Imp (430 gold tokens), Tense=Pqp (277 gold tokens).
- rules+tugamorph: Mood=Imp (430 gold tokens), Tense=Pqp (277 gold tokens).

## Excluded and lenient tokens

- floresta-bosque: 9406 of 215914 sampled tokens (4.4%) have no UPOS and are excluded: multiword 8581, n-adj 632, ec 179, pp 8, prp- 3, np 1, vp 1, x 1. 31450 scored tokens (15.2%) have a form-dependent tag, where any listed UPOS counts as correct: v-fin 15877, v-inf 5067, pron-det 4913, v-pcp 4730, v-ger 863.
- macmorpho: 680 of 122337 sampled tokens (0.6%) have no UPOS and are excluded: PDEN 680. 14594 scored tokens (12.0%) have a form-dependent tag, where any listed UPOS counts as correct: V 9747, PCP 2299, PROADJ 2078, tags that join words (+ or !) 230, PRO-KS 204, ADV-KS 36.
- tycho: 15803 of 109444 sampled tokens (14.4%) have no UPOS and are excluded: tags that join words (+ or !) 5982, PONFP 5335, CONJS 970, SE 920, Q 746, Q-P 382, Q-F-P 221, FP 210 and others. 5121 scored tokens (5.5%) have a form-dependent tag, where any listed UPOS counts as correct: SR-P 1043, VB-AN 703, SR-D 438, VB-AN-F 367, TR-P 322, VB-AN-P 308, ET-P 238, HV-P 237 and others.
- cordial-sin: 7440 of 73472 sampled tokens (10.1%) have no UPOS and are excluded: tags that join words (+ or !) 4150, FP 878, Q 648, Q-NEG 145, Q-F 144, -- 139, Q-P 123, OUTRO 107 and others. 5653 scored tokens (8.6%) have a form-dependent tag, where any listed UPOS counts as correct: SR-P-3S 1779, SR-D-3S 857, VB-AN 388, HV-P-3S 267, TR-P-3S 259, ET-P-3S 251, HV-D-3S 177, VB-AN-F 165 and others.

## Sources

| Dataset | Source | Release | Split | License | Evidence for the variety |
| :--- | :--- | :--- | :--- | :--- | :--- |
| bosque | UD_Portuguese-Bosque | r2.19 | test | CC BY-SA 4.0 | README: 'contains both European (CETEMPúblico) and Brazilian (CETENFolha) variants'. Sent_id prefix CP is European, CF is Brazilian |
| gsd | UD_Portuguese-GSD | r2.19 | test | CC BY-SA 4.0 | README: 'The Brazilian Portuguese UD is converted from the Google Universal Dependency Treebanks' |
| pud | UD_Portuguese-PUD | r2.19 | test | CC BY-SA 3.0 | README names no variety. It is the 1000-sentence parallel PUD set |
| cintil | UD_Portuguese-CINTIL | r2.19 | test | CC BY-NC-ND 4.0 | README names no variety. It credits PORTULAN CLARIN and Portuguese FCT projects and describes 'mostly newspaper text' |
| petrogold | UD_Portuguese-PetroGold | r2.19 | test | CC BY-SA 4.0 | README: 'academic texts from the oil & gas domain in Brazilian Portuguese' |
| porttinari | UD_Portuguese-Porttinari | r2.19 | test | CC BY 4.0 | The README cites Porttinari as 'a large multi-genre treebank for brazilian portuguese' and names no variety itself |
| dantestocks | UD_Portuguese-DANTEStocks | r2.19 | test | CC BY 4.0 | README: 'a collection of Brazilian Portuguese tweets on the stock market domain' |
| portjur | UD_Portuguese-PortJur | r2.19 | test | CC BY-SA 4.0 | Legal portion of Porttinari. The README cites Porttinari as 'a large multi-genre treebank for brazilian portuguese' and names no variety itself |
| pprincipe | UD_Portuguese-PPrincipe | r2.19 | test | CC BY-SA 4.0 | Literary portion of Porttinari. The README cites Porttinari as 'a large multi-genre treebank for brazilian portuguese' and names no variety itself |
| alienista | UD_Portuguese-Alienista | r2.19 | test | CC BY-SA 4.0 | Literary portion of Porttinari (O Alienista). The README cites Porttinari as 'a large multi-genre treebank for brazilian portuguese' and names no variety itself |
| floresta-bosque | floresta-bosque | Bosque_CP_8.0.ad.txt.gz; Bosque_CF_8.0.ad.txt.gz | all (Bosque 8.0 has no split) | No license stated: free download, formal licensing needs the consent of the text owners, the PALAVRAS owner and the Floresta team | Linguateca page: CP is Público (Portugal) and CF is Folha (Brazil). Sent_id prefix CP or CF gives the variety |
| macmorpho | macmorpho | mac_morpho.zip | every 10th sentence of the NLTK files (no split in the package) | Distributed with permission of NILC through the NLTK package. Commercial terms unverified | NLTK package and Hugging Face card: Brazilian Portuguese newspaper texts (Folha de S. Paulo, 1994) |
| tycho | tycho | pos.zip | every 20th sentence of pos.zip (no split in the corpus) | Academic and pedagogic use only, no commercial use, no redistribution (Tycho Brahe terms of use) | Tycho Brahe catalog: authors born in Brazil, Portugal and Africa, 1380 to 1978 |
| cordial-sin | cordial-sin | annotation_corpus.zip | every 10th sentence of annotation_corpus.txt (no split in the corpus) | CC BY-NC-ND 4.0 (stated in the XML of the corpus). Evaluate only, never redistribute | CORDIAL-SIN is the Syntax-oriented Corpus of Portuguese Dialects: spoken dialectal European Portuguese from 42 locations |

## All datasets and their access

Every Portuguese POS corpus in the survey has an entry. A dataset is "scored" when its data downloads on demand. It is "reader ready, data not available" when the reader exists, and the data sits behind a registration or a click-through licence: the benchmark never downloads it and never submits a form. Set the named environment variable to the directory of the corpus to score it. It is "reader unverified" when the reader exists and the saved notes give no sample of the file layout, so the layout is assumed and not checked on real data. It is "format undocumented" when the saved notes lack the file layout or the tagset and no reader exists. The data never enters this repository.

| Dataset | Variety | License | Status | Access | Gap in the format notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| bosque | pt-PT+pt-BR | CC BY-SA 4.0 | scored | Downloads on demand | n/a |
| gsd | pt-BR | CC BY-SA 4.0 | scored | Downloads on demand | n/a |
| pud | unspecified | CC BY-SA 3.0 | scored | Downloads on demand | n/a |
| cintil | pt-PT (inferred) | CC BY-NC-ND 4.0 | scored | Downloads on demand | n/a |
| petrogold | pt-BR | CC BY-SA 4.0 | scored | Downloads on demand | n/a |
| porttinari | pt-BR (inferred) | CC BY 4.0 | scored | Downloads on demand | n/a |
| dantestocks | pt-BR | CC BY 4.0 | scored | Downloads on demand | n/a |
| portjur | pt-BR (inferred) | CC BY-SA 4.0 | scored | Downloads on demand | n/a |
| pprincipe | pt-BR (inferred) | CC BY-SA 4.0 | scored | Downloads on demand | n/a |
| alienista | pt-BR (inferred) | CC BY-SA 4.0 | scored | Downloads on demand | n/a |
| floresta-bosque | pt-PT+pt-BR | No license stated: free download, formal licensing needs the consent of the text owners, the PALAVRAS owner and the Floresta team | scored | Downloads on demand | n/a |
| macmorpho | pt-BR | Distributed with permission of NILC through the NLTK package. Commercial terms unverified | scored | Downloads on demand | n/a |
| tycho | historical, mixed | Academic and pedagogic use only, no commercial use, no redistribution (Tycho Brahe terms of use) | scored | Downloads on demand | n/a |
| cordial-sin | pt-PT dialects | CC BY-NC-ND 4.0 (stated in the XML of the corpus). Evaluate only, never redistribute | scored | Downloads on demand | n/a |
| cintil-definitions | pt-PT | CC BY 3.0 | reader ready, data not available | PORTULAN CLARIN, CC BY click-through licence, no account: https://portulanclarin.net/repository/download/2f2a00e4b92f11e1a404080027e73ea2eccd095ad8b0407989b2adb143ab6095/ . The variable names the folder of LX-Definitions (the XML files sit below `resource/`) | The ctag set is the CINTIL set of the concordancer tables. No standalone tagset document is saved. The tags PP (492 tokens) and EADR (8) and the separator token `_` (7,828) have no UPOS |
| cintil-upos | pt-PT | CC BY-NC-ND | reader ready, data not available | PORTULAN CLARIN, CC BY-NC-ND click-through licence, no account: https://portulanclarin.net/repository/download/3aeee0ba7d2511ec93d302420a87011b71d1cce08e0e4689a3ce96b6fda67312/ . The variable names the folder that holds `cintil-upos-contracted.tsv` | Contracted file only. A contraction has the tag of its first word. Tag INT (124 tokens) and 12 mesoclisis forms have no UPOS |
| cintil-corpus | pt-PT | ELRA end-user licence, academic non-commercial use | reader ready, data not available | PORTULAN CLARIN, ELRA end-user click-through licence, no account: https://portulanclarin.net/repository/download/fe32ebf2485511e2a2aa782bcb074135aa0fdcd287ac45e7b67de9c36d8d2890/ . The variable names the folder that holds the two `.col` files (`archive/`) | Tags that the CINTIL table does not cover (FRAG, PL, EL, EMP, Simp, Pimp, NP, UNIT and others) have no UPOS. Mesoclisis forms and the separator token `_` have no UPOS. Tokens of tag NONL are dropped |
| cetempublico | pt-PT | Free to registered users, research use only (Leia-me) | reader unverified | Registration form at https://www.linguateca.pt/cetempublico/informacoes.html. The plain text has no POS: the reader needs the PALAVRAS vertical (AC/DC) version | No raw vertical sample is saved: the column order word, lemma, pos follows the CWB attribute list of the AC/DC page |
| cetenfolha | pt-BR | Free text by FTP, licence text not found | reader unverified | FTP at cetempublico.linguateca.pt with the credentials on the CETENFolha page of Linguateca. The plain text has no POS: the reader needs a PALAVRAS vertical version | No annotated vertical documentation for CETENFolha is saved: the layout of CETEMPúblico is assumed |
| c-oral-rom | pt-PT | Academic non-commercial use | format undocumented | PORTULAN CLARIN, click-through licence, no account (C-ORAL-ROM_EXM): https://portulanclarin.net/repository/download/362a2020cf5711e1a404080027e73ea28eaaf998e9aa47739841451ea4e16f51/ | No sample lines or file names, and no tagset document (Mendes, Amaro and Nascimento 2004 is not saved) |
| colonia | historical, mixed | Not verified | reader unverified | The host corporavm.uni-koeln.de did not answer. The AC/DC copy at https://www.linguateca.pt/acesso/corpus.php?corpus=COLONIA is PALAVRAS-tagged, not TreeTagger | No file samples or host: three columns token, tag, lemma follow the paper. One file layout is assumed |

## Add a dataset

Add one `Dataset` entry to `benchmarks/datasets.py`. For a UD treebank the entry names the repository, the file prefix, the license and the evidence for the variety. For another corpus the entry also names a reader function that returns sentences, and the tagset that converts its tags. For a corpus that needs a licence, give the access route in `access`. The name of the environment variable follows from the dataset name. Write a unit test on a small synthetic sample in the documented format.

---

[← Advanced](advanced.md) · [Home](index.md) · [Tagset converters →](tagsets.md)
