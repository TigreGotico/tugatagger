# Benchmarks

<!-- agent-hint
covers: the model comparison (accuracy, speed, size), UPOS accuracy of every engine on each treebank and corpus, the FEATS scores, the excluded tokens and the sources of the data
source: benchmarks/results/*.json, benchmarks/report.py
generated: yes, by python -m benchmarks.report. Edit the generator, never a number
verify: .venv/bin/python -m pytest -q tests/test_benchmarks.py::test_docs_page_matches_result_files
see: tagsets.md
-->

Each engine tags the test split of every open Universal Dependencies (UD) Portuguese treebank, and four other Portuguese corpora whose tags tugatagger converts to UPOS. The score is UPOS accuracy in percent.

![UPOS accuracy of the best engine per dataset: bosque 97.8%, bosque pt-BR 97.8%, bosque pt-PT 97.9%, gsd 94.0%, pud 92.0%, cintil 94.2%, petrogold 96.2%, porttinari 96.0%, dantestocks 85.5%, portjur 95.0%, pprincipe 95.2%, alienista 95.5%, floresta-bosque 96.3%, floresta-bosque pt-BR 96.6%, floresta-bosque pt-PT 96.1%, macmorpho 92.8%, tycho 90.5%, cordial-sin 87.8%](img/benchmarks.png)

`img/plot_benchmarks.py` makes this figure from `benchmarks/results/*.json`. The figure leaves out the baseline and ablation columns (`dummy`, `dummy+tugamorph`, `lexicon`, `rules+tugamorph`, `rules+lexicon`) and the model columns of the Models section, to stay within the eight series colours.

## Models

This section compares every model with a row in `benchmarks/results/models.json`. The models are the ONNX folders of the Hugging Face repository `TigreGotico/tugatagger-models`, the `rules` and `brill` engines, and the optional comparison engines `spacy` and `stanza`. `rules` is the `rules+tugamorph+lexicon` column, the best of the four rules variants. The families are `linearsvc` (a linear SVM on hashed features), `nupyml` (the perceptron, MEMM, hashed linear and HMM taggers of the nupyml library), `bilstm` (a bidirectional LSTM) and `bertimbau` (a fine-tuned BERTimbau base encoder). A tiny transformer has no published model, so it has no row.

The ONNX scores come from the benchmark workflow `.github/workflows/benchmark.yml`, which runs on a GitHub-hosted runner and scores one model folder on the 14 public datasets. The speed and size come from the same run (`benchmarks/models.py`).

### Best of each family

The table shows the best ranked model of each family. A model is ranked when it trained on none of four datasets: `pud`, `pprincipe`, `cintil` and `cordial-sin`. These are the fair datasets. The macro column is the unweighted mean of the four scores, and the best model of a family is the one with the highest macro. A star marks an in-domain score, where the model trained on the train part of the dataset. The raw-text columns score the engine on the `# text` line of the sentence, with its own tokenizer, and exist for the UD treebanks and CINTIL only, and the table shows two of them. The Tokens/s column is the speed on the raw text of the first 400 Bosque test sentences, one sentence per call, on one CPU core. The Size column is the bytes on disk of what the engine loads.

| Model | Family | pud | pprincipe | cintil | cordial-sin | Macro of the four | bosque | bosque raw text | pud raw text | Tokens/s | Size |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rules | rules | 81.70 | 83.45 | 83.12 | 82.80 | 82.77 | 80.96 | 80.32 | 80.39 | 4,658 | 1.3 MB |
| brill | Brill | 85.47 | 86.66 | 88.93 | 80.69 | 85.44 | 91.26* | 90.50* | 84.04 | 55,819 | 0.3 MB |
| linearsvc-morph-v1-clean | linear SVM | 92.27 | 95.29 | 94.63 | 89.90 | 93.02 | 94.19* | 93.54* | 91.06 | 55,185 | 17.8 MB |
| nupyml-perceptron-morph-v1-clean | nupyml | 92.43 | 95.45 | 94.50 | 89.96 | 93.09 | 94.57* | 93.96* | 91.29 | 45,390 | 17.8 MB |
| bilstm-morph-v1-clean | BiLSTM | 92.66 | 96.89 | 94.34 | 89.50 | 93.35 | 95.40* | 94.76* | 91.59 | 9,176 | 146.1 MB |
| bertimbau-base-ud-equal | BERTimbau | 93.21 | 98.23 | 94.52 | 89.49 | 93.86 | 97.34* | 97.01* | 92.28 | 319 | 434.3 MB |
| spacy | spaCy | 91.42 | 92.02 | 93.40 | 86.75 | 90.90 | 97.69* | 97.94* | 90.45 | 6,739 | 631.0 MB |
| stanza | Stanza | 92.04 | 95.15 | 94.18 | 87.85 | 92.31 | 97.80* | 97.55* | 91.01 | 125 | 202.2 MB |

The size of `stanza` comes from run 47897817459 and its speed from run 47883296600.

![Accuracy of the best model of each family on the four fair datasets, in the order of the macro score: bertimbau-base-ud-equal 93.9%, bilstm-morph-v1-clean 93.3%, nupyml-perceptron-morph-v1-clean 93.1%, linearsvc-morph-v1-clean 93.0%, stanza 92.3%, spacy 90.9%, brill 85.4%, rules 82.8%](img/models-fair.png)

`img/plot_models_fair.py` makes this figure from `benchmarks/results/*.json`. The data is in `img/models-fair.json`.

![UPOS accuracy of the best model of each family on 14 datasets, with the highest score on each: bosque stanza 97.8%, gsd bertimbau-base-ud-equal 96.2%, pud bertimbau-base-ud-equal 93.2%, cintil linearsvc-morph-v1-clean 94.6%, petrogold bertimbau-base-ud-equal 98.7%, porttinari bertimbau-base-ud-equal 98.4%, dantestocks bertimbau-base-ud-equal 97.8%, portjur bertimbau-base-ud-equal 99.2%, pprincipe bertimbau-base-ud-equal 98.2%, alienista bertimbau-base-ud-equal 98.7%, floresta-bosque bilstm-morph-v1-clean 96.8%, macmorpho bilstm-morph-v1-clean 96.0%, tycho bilstm-morph-v1-clean 97.0%, cordial-sin nupyml-perceptron-morph-v1-clean 90.0%](img/models-datasets.png)

`img/plot_models_datasets.py` makes this figure from `benchmarks/results/*.json`. A hatched bar is an in-domain score: the model trained on the train part of that dataset, or the dataset holds a training treebank. The data is in `img/models-datasets.json`.

### Every model

The next table lists every model. A model that trained on one of the fair datasets is not ranked, and its macro cell is "n/a". The `full` models and the `pt-pt` model of BERTimbau are in this group. The figure shows the macro of the fair datasets for a ranked model, and the macro of all 14 datasets for the others, in hatched bars.

| Model | Family | Ranked | bosque | gsd | pud | cintil | petrogold | porttinari | dantestocks | portjur | pprincipe | alienista | floresta-bosque | macmorpho | tycho | cordial-sin | Macro of the four | Tokens/s | Size |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rules | rules | yes | 80.96 | 81.74 | 81.70 | 83.12 | 79.74 | 82.84 | 77.28 | 81.72 | 83.45 | 81.88 | 85.32 | 82.80 | 77.62 | 82.80 | 82.77 | 4,658 | 1.3 MB |
| brill | Brill | yes | 91.26* | 84.84 | 85.47 | 88.93 | 87.12 | 88.11 | 67.24 | 87.96 | 86.66 | 86.59 | 93.62* | 85.14 | 81.29 | 80.69 | 85.44 | 55,819 | 0.3 MB |
| linearsvc-lex-v1-full-int16 | linear SVM | no | 94.33* | 94.50* | 92.32 | 95.52* | 96.85* | 96.47* | 95.90* | 97.57* | 95.38 | 95.16* | 96.53* | 94.14* | 95.35* | 92.01* | n/a | 84,721 | 8.9 MB |
| linearsvc-morph-v1-clean | linear SVM | yes | 94.19* | 94.68* | 92.27 | 94.63 | 96.81* | 96.53* | 96.10* | 97.56* | 95.29 | 95.26* | 96.42* | 94.19* | 95.20* | 89.90 | 93.02 | 55,185 | 17.8 MB |
| linearsvc-morph-v1-clean-2e16-int16 | linear SVM | yes | 94.02* | 94.49* | 92.09 | 94.53 | 96.48* | 96.31* | 95.84* | 97.32* | 95.02 | 95.06* | 96.22* | 93.95* | 94.87* | 89.71 | 92.84 | 64,344 | 2.2 MB |
| linearsvc-window-v1-clean-2e16-int16 | linear SVM | yes | 93.83* | 94.35* | 91.96 | 94.36 | 96.44* | 96.23* | 95.60* | 97.15* | 94.97 | 94.62* | 96.04* | 93.75* | 94.59* | 89.43 | 92.68 | 115,260 | 2.2 MB |
| linearsvc-window-v1-full-int16 | linear SVM | no | 94.05* | 94.38* | 92.18 | 95.33* | 96.69* | 96.31* | 95.85* | 97.32* | 95.04 | 94.69* | 96.36* | 93.87* | 94.99* | 91.87* | n/a | 56,723 | 8.9 MB |
| nupyml-hashed-linear-morph-v1-clean | nupyml | yes | 93.20* | 93.70* | 91.67 | 93.73 | 95.94* | 95.41* | 94.06* | 96.15* | 94.30 | 94.18* | 95.01* | 93.09* | 92.88* | 89.10 | 92.20 | 43,607 | 17.8 MB |
| nupyml-hmm-morph-v1-clean | nupyml | yes | 90.58* | 90.22* | 91.43 | 90.99 | 93.53* | 93.52* | 91.49* | 93.25* | 92.98 | 92.53* | 94.35* | 90.95* | 91.10* | 86.62 | 90.51 | 64,577 | 35.9 MB |
| nupyml-memm-morph-v1-clean | nupyml | yes | 93.45* | 93.77* | 91.88 | 93.82 | 96.10* | 95.62* | 94.05* | 96.26* | 94.55 | 94.30* | 95.17* | 93.25* | 92.81* | 89.07 | 92.33 | 30,540 | 17.8 MB |
| nupyml-perceptron-morph-v1-clean | nupyml | yes | 94.57* | 94.72* | 92.43 | 94.50 | 97.07* | 96.71* | 96.13* | 97.74* | 95.45 | 95.78* | 96.55* | 94.52* | 95.39* | 89.96 | 93.09 | 45,390 | 17.8 MB |
| bilstm-morph-v1-clean | BiLSTM | yes | 95.40* | 94.44* | 92.66 | 94.34 | 97.56* | 97.05* | 96.70* | 97.99* | 96.89 | 97.22* | 96.81* | 96.02* | 97.04* | 89.50 | 93.35 | 9,176 | 146.1 MB |
| bilstm-morph-v1-ud | BiLSTM | yes | 95.90* | 95.22* | 93.05 | 94.51 | 97.96* | 97.58* | 97.02* | 98.16* | 95.05 | 96.73* | 96.58* | 93.16 | 90.17 | 88.74 | 92.84 | 10,262 | 146.1 MB |
| bilstm-morph-v1-ud-wd | BiLSTM | yes | 95.91* | 95.52* | 93.07 | 94.64 | 97.95* | 97.81* | 97.07* | 98.11* | 95.62 | 97.14* | 96.76* | 93.33 | 90.50 | 89.00 | 93.08 | 6,652 | 146.1 MB |
| bertimbau-base-bosque | BERTimbau | yes | 98.29* | 93.69 | 92.43 | 94.31 | 96.61 | 96.04 | 88.80 | 95.04 | 95.54 | 95.99 | 96.60* | 93.11 | 90.84 | 88.32 | 92.65 | 310 | 434.3 MB |
| bertimbau-base-full | BERTimbau | no | 96.21* | 95.77* | 92.93 | 96.05* | 98.62* | 97.29* | 97.60* | 99.15* | 96.59 | 97.50* | 96.75* | 97.04* | 97.36* | 93.21* | n/a | 416 | 867.8 MB |
| bertimbau-base-pt-br | BERTimbau | yes | 94.07 | 95.77* | 92.69 | 93.38 | 98.61* | 97.32* | 97.76* | 99.14* | 96.68 | 97.93* | 96.54 | 97.35* | 91.98 | 89.06 | 92.95 | 365 | 867.7 MB |
| bertimbau-base-pt-pt | BERTimbau | no | 97.28* | 93.52 | 92.19 | 96.42* | 96.48 | 95.59 | 87.69 | 95.08 | 95.10 | 95.66 | 96.51* | 92.71 | 92.11 | 93.24* | n/a | 299 | 867.7 MB |
| bertimbau-base-ud | BERTimbau | yes | 97.36* | 96.43* | 93.20 | 94.51 | 98.68* | 98.24* | 97.85* | 99.04* | 98.05 | 98.49* | 96.60* | 93.61 | 92.64 | 89.35 | 93.78 | 618 | 434.3 MB |
| bertimbau-base-ud-bosque | BERTimbau | yes | 97.96* | 95.11* | 92.84 | 94.45 | 98.59* | 97.46* | 97.81* | 98.88* | 97.20 | 97.97* | 96.56* | 93.33 | 91.86 | 88.69 | 93.30 | 369 | 434.3 MB |
| bertimbau-base-ud-equal | BERTimbau | yes | 97.34* | 96.22* | 93.21 | 94.52 | 98.66* | 98.41* | 97.81* | 99.15* | 98.23 | 98.68* | 96.61* | 93.77 | 92.68 | 89.49 | 93.86 | 319 | 434.3 MB |
| spacy | spaCy | yes | 97.69* | 93.15 | 91.42 | 93.40 | 94.50 | 95.11 | 81.22 | 93.64 | 92.02 | 93.34 | 95.90* | 91.83 | 87.71 | 86.75 | 90.90 | 6,739 | 631.0 MB |
| stanza | Stanza | yes | 97.80* | 93.95 | 92.04 | 94.18 | 96.19 | 96.03 | 85.48 | 94.99 | 95.15 | 95.47 | 96.31* | 92.77 | 90.52 | 87.85 | 92.31 | 125 | 202.2 MB |

![Macro UPOS accuracy of 23 models: the best ranked model is bertimbau-base-ud-equal at 93.9% on the fair sets and the lowest is rules at 82.8%](img/models-all.png)

`img/plot_models_all.py` makes this figure from `benchmarks/results/*.json`. The data is in `img/models-all.json`.

### Speed and size

The speed of every row changes with the machine, so use it to rank the rows and not as an absolute value. All rows were measured on the same type of runner, with `OMP_NUM_THREADS=1`, `TUGATAGGER_ONNX_THREADS=1` and `taskset -c 0`.

![Accuracy against speed: linearsvc-window-v1-clean-2e16-int16 is the fastest at 115,260 tokens per second, stanza is the slowest at 125, and the best ranked model bertimbau-base-ud-equal runs at 319](img/models-speed.png)

`img/plot_models_speed.py` makes this figure from `benchmarks/results/models.json`. The data is in `img/models-speed.json`.

![Accuracy against size on disk: brill is the smallest at 0.3 MB, bertimbau-base-full is the largest at 868 MB, and the best ranked model bertimbau-base-ud-equal takes 434 MB](img/models-size.png)

`img/plot_models_size.py` makes this figure from `benchmarks/results/models.json`. The data is in `img/models-size.json`.

### Gold words and raw text

The gold score tags the gold words, joined by one space. The raw-text score tags the `# text` line and uses the tokenizer of the engine, so the gap between the two is the cost of the tokenizer. The table shows the raw-text score. The last column is the mean of the gold score minus the raw-text score, in points, over the datasets of the table.

| Model | bosque | gsd | pud | cintil | petrogold | porttinari | dantestocks | portjur | pprincipe | alienista | Mean loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rules | 80.32 | 80.89 | 80.39 | 82.78 | 79.70 | 82.29 | 73.19 | 81.57 | 83.67 | 83.20 | 0.64 |
| brill | 90.50* | 83.66 | 84.04 | 88.15 | 86.26 | 86.99 | 62.29 | 86.61 | 86.20 | 86.07 | 1.34 |
| linearsvc-lex-v1-full-int16 | 93.74* | 93.98* | 91.10 | 95.12* | 96.68* | 95.92* | 91.33* | 97.13* | 95.24 | 95.24* | 0.85 |
| linearsvc-morph-v1-clean | 93.54* | 94.15* | 91.06 | 94.16 | 96.51* | 95.92* | 91.49* | 97.10* | 95.10 | 95.25* | 0.90 |
| linearsvc-morph-v1-clean-2e16-int16 | 93.37* | 93.94* | 90.87 | 94.06 | 96.15* | 95.68* | 91.21* | 96.84* | 94.84 | 95.01* | 0.92 |
| linearsvc-window-v1-clean-2e16-int16 | 93.15* | 93.78* | 90.74 | 93.85 | 96.11* | 95.60* | 91.02* | 96.65* | 94.77 | 94.57* | 0.93 |
| linearsvc-window-v1-full-int16 | 93.41* | 93.83* | 90.93 | 94.89* | 96.48* | 95.72* | 91.26* | 96.85* | 94.85 | 94.78* | 0.88 |
| nupyml-hashed-linear-morph-v1-clean | 92.53* | 93.11* | 90.46 | 93.20 | 95.61* | 94.75* | 89.47* | 95.62* | 94.07 | 94.12* | 0.94 |
| nupyml-hmm-morph-v1-clean | 89.72* | 89.38* | 90.18 | 90.24 | 93.36* | 92.82* | 86.83* | 92.52* | 92.75 | 92.49* | 1.02 |
| nupyml-memm-morph-v1-clean | 92.80* | 93.18* | 90.71 | 93.33 | 95.92* | 94.97* | 89.46* | 95.78* | 94.35 | 94.24* | 0.91 |
| nupyml-perceptron-morph-v1-clean | 93.96* | 94.20* | 91.29 | 94.05 | 96.81* | 96.11* | 91.45* | 97.27* | 95.26 | 95.77* | 0.89 |
| bilstm-morph-v1-clean | 94.76* | 93.86* | 91.59 | 93.87 | 97.12* | 96.41* | 92.08* | 97.44* | 96.68 | 97.07* | 0.94 |
| bilstm-morph-v1-ud | 95.30* | 94.68* | 91.99 | 94.06 | 97.54* | 97.01* | 92.45* | 97.79* | 94.76 | 96.53* | 0.91 |
| bilstm-morph-v1-ud-wd | 95.31* | 95.01* | 91.98 | 94.19 | 97.54* | 97.23* | 92.48* | 97.59* | 95.33 | 96.98* | 0.92 |
| bertimbau-base-bosque | 98.01* | 93.17 | 91.55 | 93.99 | 96.15 | 95.54 | 84.22 | 94.52 | 95.30 | 95.79 | 0.85 |
| bertimbau-base-full | 95.73* | 95.40* | 91.91 | 95.77* | 98.33* | 96.75* | 93.11* | 98.97* | 96.42 | 97.34* | 0.80 |
| bertimbau-base-pt-br | 93.46 | 95.39* | 91.71 | 92.93 | 98.22* | 96.81* | 93.28* | 98.89* | 96.49 | 97.80* | 0.84 |
| bertimbau-base-pt-pt | 96.96* | 92.97 | 91.22 | 96.19* | 96.08 | 95.08 | 83.47 | 94.55 | 94.87 | 95.47 | 0.82 |
| bertimbau-base-ud | 97.03* | 96.16* | 92.25 | 94.21 | 98.42* | 97.86* | 93.43* | 98.86* | 97.94 | 98.46* | 0.72 |
| bertimbau-base-ud-bosque | 97.68* | 94.72* | 91.85 | 94.13 | 98.35* | 97.05* | 93.43* | 98.72* | 97.05 | 97.84* | 0.75 |
| bertimbau-base-ud-equal | 97.01* | 95.90* | 92.28 | 94.21 | 98.43* | 98.04* | 93.42* | 99.00* | 98.11 | 98.60* | 0.72 |
| spacy | 97.94* | 92.72 | 90.45 | 93.33 | 95.01 | 94.61 | 64.99 | 93.43 | 92.07 | 93.58 | 1.74 |
| stanza | 97.55* | 93.40 | 91.01 | 93.85 | 95.70 | 95.54 | 78.68 | 94.56 | 94.57 | 95.11 | 1.13 |

![Gold-word and raw-text accuracy on 10 UD datasets: the mean loss on raw text is smallest for rules at 0.64 points and largest for spacy at 1.74 points](img/models-raw.png)

`img/plot_models_raw.py` makes this figure from `benchmarks/results/*.json`. A filled dot is the score on gold words, an empty dot the score on raw text. The data is in `img/models-raw.json`.

### Portuguese varieties

Sentences of Bosque and Floresta Bosque carry a variety (pt-PT or pt-BR) in their identifiers.

| Model | bosque pt-PT | bosque pt-BR | floresta-bosque pt-PT | floresta-bosque pt-BR |
| :--- | ---: | ---: | ---: | ---: |
| rules | 80.45 | 81.80 | 85.01 | 85.84 |
| brill | 91.25* | 91.27* | 93.19* | 94.33* |
| linearsvc-lex-v1-full-int16 | 94.03* | 94.84* | 96.47* | 96.63* |
| linearsvc-morph-v1-clean | 93.90* | 94.68* | 96.32* | 96.58* |
| linearsvc-morph-v1-clean-2e16-int16 | 93.76* | 94.45* | 96.12* | 96.40* |
| linearsvc-window-v1-clean-2e16-int16 | 93.44* | 94.47* | 95.90* | 96.28* |
| linearsvc-window-v1-full-int16 | 93.74* | 94.56* | 96.28* | 96.48* |
| nupyml-hashed-linear-morph-v1-clean | 92.74* | 93.98* | 94.90* | 95.19* |
| nupyml-hmm-morph-v1-clean | 89.94* | 91.65* | 94.03* | 94.88* |
| nupyml-memm-morph-v1-clean | 93.01* | 94.20* | 95.06* | 95.35* |
| nupyml-perceptron-morph-v1-clean | 94.29* | 95.04* | 96.42* | 96.77* |
| bilstm-morph-v1-clean | 95.52* | 95.18* | 96.67* | 97.06* |
| bilstm-morph-v1-ud | 95.72* | 96.19* | 96.39* | 96.91* |
| bilstm-morph-v1-ud-wd | 95.73* | 96.20* | 96.70* | 96.86* |
| bertimbau-base-bosque | 98.32* | 98.23* | 96.38* | 96.97* |
| bertimbau-base-full | 96.84* | 95.16* | 96.44* | 97.28* |
| bertimbau-base-pt-br | 94.05 | 94.09 | 96.45 | 96.68 |
| bertimbau-base-pt-pt | 97.12* | 97.54* | 96.30* | 96.86* |
| bertimbau-base-ud | 97.74* | 96.73* | 96.35* | 97.01* |
| bertimbau-base-ud-bosque | 98.03* | 97.84* | 96.35* | 96.92* |
| bertimbau-base-ud-equal | 97.72* | 96.71* | 96.35* | 97.05* |
| spacy | 97.91* | 97.31* | 95.73* | 96.17* |
| stanza | 97.81* | 97.80* | 96.11* | 96.64* |

![Accuracy on pt-PT and pt-BR sentences of bosque and floresta-bosque: rules 80.5% pt-PT and 81.8% pt-BR on bosque, bertimbau-base-ud-equal 97.7% pt-PT and 96.7% pt-BR on bosque, stanza 97.8% pt-PT and 97.8% pt-BR on bosque](img/models-variety.png)

`img/plot_models_variety.py` makes this figure from the `by_variety` blocks of the result files. The data is in `img/models-variety.json`.

### Per tag

![Recall of each UPOS tag on pud, pprincipe and cintil for 8 models: the tag with the lowest best recall is INTJ at 36.8%](img/models-per-tag.png)

`img/plot_models_per_tag.py` makes this figure from the `per_tag` blocks of the result files. The label of each tag holds its number of gold tokens. The figure pools `pud`, `pprincipe` and `cintil`, whose gold has one tag per token, so every engine counts the same tokens for each tag. `cordial-sin` is left out because some of its tokens accept several tags. The data is in `img/models-per-tag.json`.

![Recall of each UPOS tag for bertimbau-base-ud-equal and Stanza: the model is ahead on 10 of 14 tags](img/models-vs-stanza.png)

`img/plot_models_vs_stanza.py` makes this figure from the `per_tag` blocks of the result files. The data is in `img/models-vs-stanza.json`.

### In-domain and out-of-domain

![Macro accuracy on the fair sets and on the datasets each model trained on: the largest gap is brill at 7.0 points and the smallest is linearsvc-morph-v1-clean at 2.7 points](img/models-domain.png)

`img/plot_models_domain.py` makes this figure from `benchmarks/results/*.json`. The light bar is the mean over the datasets that carry a star for the model, which are public test parts the model never saw but whose train parts it saw. The data is in `img/models-domain.json`.

## Results

| Dataset | Variety | Tokens | dummy | dummy+tugamorph | lexicon | brill | rules | rules+tugamorph+lexicon | onnx:logreg | onnx:linearsvc | onnx:mlp | rules+tugamorph | rules+lexicon | spacy | stanza |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | pt-PT+pt-BR | 27604 | 75.27 | 72.87 | 68.96 | 91.26 | 79.44 | 80.96 | 94.38* | 94.87* | 94.68* | 80.74 | 79.44 | 97.69* | 97.80* |
| bosque pt-BR | pt-BR | 10313 | 76.22 | 73.38 | 69.12 | 91.27 | 80.36 | 81.80 | 94.67* | 94.98* | 94.61* | 81.36 | 80.36 | 97.31* | 97.80* |
| bosque pt-PT | pt-PT | 17291 | 74.70 | 72.56 | 68.87 | 91.25 | 78.88 | 80.45 | 94.22* | 94.80* | 94.73* | 80.37 | 78.88 | 97.91* | 97.81* |
| gsd | pt-BR | 31477 | 75.93 | 73.12 | 67.74 | 84.84 | 80.81 | 81.74 | 91.44 | 92.36 | 90.84 | 81.71 | 80.81 | 93.15 | 93.95 |
| pud | unspecified | 23407 | 74.82 | 73.40 | 69.96 | 85.47 | 79.69 | 81.70 | 90.18 | 90.72 | 90.03 | 81.68 | 79.69 | 91.42 | 92.04 |
| cintil | pt-PT (inferred) | 82298 | 75.86 | 73.49 | 69.37 | 88.93 | 81.00 | 83.12 | 84.99 | 85.93 | 85.49 | 83.09 | 81.00 | 93.40 | 94.18 |
| petrogold | pt-BR | 29623 | 77.22 | 74.54 | 73.35 | 87.12 | 80.23 | 79.74 | 93.10 | 93.92 | 92.69 | 79.49 | 80.23 | 94.50 | 96.19 |
| porttinari | pt-BR (inferred) | 33580 | 76.28 | 74.82 | 71.21 | 88.11 | 80.44 | 82.84 | 93.26 | 94.43 | 92.54 | 82.66 | 80.44 | 95.11 | 96.03 |
| dantestocks | pt-BR | 10061 | 62.32 | 61.79 | 57.99 | 67.24 | 65.67 | 77.28 | 72.20 | 72.17 | 71.68 | 66.57 | 65.67 | 81.22 | 85.48 |
| portjur | pt-BR (inferred) | 20345 | 76.96 | 74.96 | 72.96 | 87.96 | 80.46 | 81.72 | 92.03 | 93.50 | 92.23 | 81.41 | 80.46 | 93.64 | 94.99 |
| pprincipe | pt-BR (inferred) | 16800 | 72.20 | 76.41 | 74.95 | 86.66 | 76.92 | 83.45 | 90.64 | 91.03 | 89.98 | 83.43 | 76.92 | 92.02 | 95.15 |
| alienista | pt-BR (inferred) | 10099 | 73.41 | 74.55 | 71.93 | 86.59 | 77.78 | 81.88 | 91.01 | 92.21 | 91.28 | 81.84 | 77.78 | 93.34 | 95.47 |
| floresta-bosque | pt-PT+pt-BR | 206508 | 76.67 | 77.52 | 76.10 | 93.62 | 81.23 | 85.32 | 95.20* | 95.17* | 95.32* | 85.19 | 81.23 | 95.90* | 96.31* |
| floresta-bosque pt-BR | pt-BR | 77201 | 77.61 | 78.27 | 76.88 | 94.33 | 81.90 | 85.84 | 95.88* | 95.68* | 95.89* | 85.66 | 81.90 | 96.17* | 96.64* |
| floresta-bosque pt-PT | pt-PT | 129307 | 76.11 | 77.07 | 75.64 | 93.19 | 80.83 | 85.01 | 94.79* | 94.87* | 94.98* | 84.90 | 80.83 | 95.73* | 96.11* |
| macmorpho | pt-BR | 121657 | 75.96 | 74.87 | 70.40 | 85.14 | 79.97 | 82.80 | 90.03 | 90.81 | 88.82 | 82.43 | 79.97 | 91.83 | 92.77 |
| tycho | historical, mixed | 93641 | 69.62 | 71.60 | 68.40 | 81.29 | 73.17 | 77.62 | 85.65 | 86.87 | 86.29 | 77.62 | 73.17 | 87.71 | 90.52 |
| cordial-sin | pt-PT dialects | 66032 | 71.92 | 76.00 | 75.50 | 80.69 | 77.52 | 82.80 | 85.79 | 86.25 | 83.75 | 82.76 | 77.52 | 86.75 | 87.85 |

The columns are the engines. `dummy` and `rules` run with the optional packages `tugamorph` and `tugalex` blocked. `dummy+tugamorph` and `rules+tugamorph` run with `tugamorph` installed and `tugalex` blocked. `rules+lexicon` runs with `tugalex` installed and `tugamorph` blocked. `lexicon`, `brill` and `rules+tugamorph+lexicon` run with both packages installed. `spacy` is the spaCy model `pt_core_news_lg` and `stanza` is the Stanza `pt` pipeline. Both are optional comparison engines that tugatagger does not depend on, and their pretrained models ship outside this repository. A column shows only after a benchmark run measures it. A treebank with sentence-level varieties has one extra row for each variety. Each `onnx:<name>` column is the model in the directory `<name>`: `logreg` is a logistic regression, `linearsvc` a linear SVM and `mlp` a multilayer perceptron, trained by `train/sklearn_<name>.py`. The other ONNX models have a column in the result files and a row in the Models section, and the table leaves them out. The result file names the training datasets of each model. A star marks an in-domain score: the model trained on the train part of that dataset, or the dataset holds a training treebank. An in-domain score is on a public test part that the model never saw, but it is not a held-out score.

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
- Run: the benchmark workflow `.github/workflows/benchmark.yml` scores one folder of `TigreGotico/tugatagger-models` on the datasets and uploads the result files and the speed and size rows. `python -m benchmarks.run` writes the result files, and `python -m benchmarks.report` writes this page. A run replaces the columns it measures and keeps the other columns of the file, so `--engine spacy` updates one column. An engine that no run measured since it was added has no `surface_accuracy`.
- Tagger version: tugatagger 3.1.2a1.

## FEATS

The engines that read UD features are `rules+tugamorph+lexicon`, `rules+tugamorph`. They take the verb features (Mood, Tense, VerbForm, Person, Number) and the participle Gender and Number from tugamorph, through the table `tugatagger/tagsets/tugamorph_ud.json`. The other engines give no FEATS, so their cells hold "n/a" and not 0. `rules` runs with tugamorph blocked and reads none either.

![Accuracy on each of the six features per dataset, and the exact match on the six features: bosque 14.4%, gsd 7.3%, pud 0.0%, cintil 16.9%, petrogold 15.7%, porttinari 19.7%, dantestocks 15.7%, portjur 13.1%, pprincipe 23.5%, alienista 20.0%, floresta-bosque 19.4%, tycho 11.0%, cordial-sin 36.6%](img/benchmarks-feats.png)

`img/plot_benchmarks.py` makes this figure from `benchmarks/results/*.json`. The data is in `img/benchmarks-feats.json`.

Three scores, each in percent, over the scored tokens of the gold:

- FEATS exact match: the predicted features equal all gold features, on tokens where the gold has any feature. The engine reads six features only, so a token with a gold feature outside them (PronType, Definite, Degree) never matches.
- Exact match on the six features: the same test with both sides cut to Mood, Tense, VerbForm, Person, Number and Gender, on tokens where the gold has any of them.
- AllTags: the UPOS is correct and the predicted features equal the gold features, on every scored token. A token with no features on both sides counts as correct.

| FEATS exact match | dummy | dummy+tugamorph | lexicon | brill | rules | rules+tugamorph+lexicon | onnx:logreg | onnx:linearsvc | onnx:mlp | rules+tugamorph | rules+lexicon | spacy | stanza | onnx:bertimbau-base-bosque | onnx:bertimbau-base-ud-equal | onnx:bertimbau-base-ud-bosque | onnx:bertimbau-base-pt-pt | onnx:bertimbau-base-pt-br | onnx:bertimbau-base-full | onnx:bilstm-morph-v1-clean | onnx:bilstm-morph-v1-ud | onnx:bilstm-morph-v1-ud-wd | onnx:linearsvc-morph-v1-clean | onnx:linearsvc-morph-v1-clean-2e16-int16 | onnx:linearsvc-window-v1-clean-2e16-int16 | onnx:linearsvc-lex-v1-full-int16 | onnx:linearsvc-window-v1-full-int16 | onnx:nupyml-perceptron-morph-v1-clean | onnx:nupyml-memm-morph-v1-clean | onnx:nupyml-hashed-linear-morph-v1-clean | onnx:nupyml-hmm-morph-v1-clean | onnx:bertimbau-base-ud |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | n/a | n/a | n/a | n/a | n/a | 12.46 | n/a | n/a | n/a | 12.38 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| gsd | n/a | n/a | n/a | n/a | n/a | 5.22 | n/a | n/a | n/a | 5.17 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| pud | n/a | n/a | n/a | n/a | n/a | 0.04 | n/a | n/a | n/a | 0.04 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| cintil | n/a | n/a | n/a | n/a | n/a | 16.23 | n/a | n/a | n/a | 16.16 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| petrogold | n/a | n/a | n/a | n/a | n/a | 11.93 | n/a | n/a | n/a | 11.93 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| porttinari | n/a | n/a | n/a | n/a | n/a | 17.03 | n/a | n/a | n/a | 16.96 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| dantestocks | n/a | n/a | n/a | n/a | n/a | 12.75 | n/a | n/a | n/a | 12.71 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| portjur | n/a | n/a | n/a | n/a | n/a | 9.28 | n/a | n/a | n/a | 9.21 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| pprincipe | n/a | n/a | n/a | n/a | n/a | 22.15 | n/a | n/a | n/a | 22.08 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| alienista | n/a | n/a | n/a | n/a | n/a | 18.63 | n/a | n/a | n/a | 18.53 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| floresta-bosque | n/a | n/a | n/a | n/a | n/a | 8.70 | n/a | n/a | n/a | 8.70 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| tycho | n/a | n/a | n/a | n/a | n/a | 11.01 | n/a | n/a | n/a | 11.01 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| cordial-sin | n/a | n/a | n/a | n/a | n/a | 36.66 | n/a | n/a | n/a | 36.65 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

| Exact match on the six features | dummy | dummy+tugamorph | lexicon | brill | rules | rules+tugamorph+lexicon | onnx:logreg | onnx:linearsvc | onnx:mlp | rules+tugamorph | rules+lexicon | spacy | stanza | onnx:bertimbau-base-bosque | onnx:bertimbau-base-ud-equal | onnx:bertimbau-base-ud-bosque | onnx:bertimbau-base-pt-pt | onnx:bertimbau-base-pt-br | onnx:bertimbau-base-full | onnx:bilstm-morph-v1-clean | onnx:bilstm-morph-v1-ud | onnx:bilstm-morph-v1-ud-wd | onnx:linearsvc-morph-v1-clean | onnx:linearsvc-morph-v1-clean-2e16-int16 | onnx:linearsvc-window-v1-clean-2e16-int16 | onnx:linearsvc-lex-v1-full-int16 | onnx:linearsvc-window-v1-full-int16 | onnx:nupyml-perceptron-morph-v1-clean | onnx:nupyml-memm-morph-v1-clean | onnx:nupyml-hashed-linear-morph-v1-clean | onnx:nupyml-hmm-morph-v1-clean | onnx:bertimbau-base-ud |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | n/a | n/a | n/a | n/a | n/a | 14.51 | n/a | n/a | n/a | 14.41 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| gsd | n/a | n/a | n/a | n/a | n/a | 7.35 | n/a | n/a | n/a | 7.28 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| pud | n/a | n/a | n/a | n/a | n/a | 0.04 | n/a | n/a | n/a | 0.04 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| cintil | n/a | n/a | n/a | n/a | n/a | 17.02 | n/a | n/a | n/a | 16.94 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| petrogold | n/a | n/a | n/a | n/a | n/a | 15.67 | n/a | n/a | n/a | 15.66 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| porttinari | n/a | n/a | n/a | n/a | n/a | 19.76 | n/a | n/a | n/a | 19.68 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| dantestocks | n/a | n/a | n/a | n/a | n/a | 15.76 | n/a | n/a | n/a | 15.70 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| portjur | n/a | n/a | n/a | n/a | n/a | 13.15 | n/a | n/a | n/a | 13.08 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| pprincipe | n/a | n/a | n/a | n/a | n/a | 23.58 | n/a | n/a | n/a | 23.50 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| alienista | n/a | n/a | n/a | n/a | n/a | 20.10 | n/a | n/a | n/a | 20.00 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| floresta-bosque | n/a | n/a | n/a | n/a | n/a | 19.38 | n/a | n/a | n/a | 19.38 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| tycho | n/a | n/a | n/a | n/a | n/a | 11.01 | n/a | n/a | n/a | 11.01 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| cordial-sin | n/a | n/a | n/a | n/a | n/a | 36.66 | n/a | n/a | n/a | 36.65 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

| AllTags (UPOS and FEATS) | dummy | dummy+tugamorph | lexicon | brill | rules | rules+tugamorph+lexicon | onnx:logreg | onnx:linearsvc | onnx:mlp | rules+tugamorph | rules+lexicon | spacy | stanza | onnx:bertimbau-base-bosque | onnx:bertimbau-base-ud-equal | onnx:bertimbau-base-ud-bosque | onnx:bertimbau-base-pt-pt | onnx:bertimbau-base-pt-br | onnx:bertimbau-base-full | onnx:bilstm-morph-v1-clean | onnx:bilstm-morph-v1-ud | onnx:bilstm-morph-v1-ud-wd | onnx:linearsvc-morph-v1-clean | onnx:linearsvc-morph-v1-clean-2e16-int16 | onnx:linearsvc-window-v1-clean-2e16-int16 | onnx:linearsvc-lex-v1-full-int16 | onnx:linearsvc-window-v1-full-int16 | onnx:nupyml-perceptron-morph-v1-clean | onnx:nupyml-memm-morph-v1-clean | onnx:nupyml-hashed-linear-morph-v1-clean | onnx:nupyml-hmm-morph-v1-clean | onnx:bertimbau-base-ud |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | n/a | n/a | n/a | n/a | n/a | 37.92 | n/a | n/a | n/a | 37.77 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| gsd | n/a | n/a | n/a | n/a | n/a | 56.89 | n/a | n/a | n/a | 56.87 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| pud | n/a | n/a | n/a | n/a | n/a | 32.23 | n/a | n/a | n/a | 32.23 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| cintil | n/a | n/a | n/a | n/a | n/a | 46.08 | n/a | n/a | n/a | 46.05 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| petrogold | n/a | n/a | n/a | n/a | n/a | 36.58 | n/a | n/a | n/a | 36.54 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| porttinari | n/a | n/a | n/a | n/a | n/a | 46.65 | n/a | n/a | n/a | 46.50 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| dantestocks | n/a | n/a | n/a | n/a | n/a | 50.60 | n/a | n/a | n/a | 40.43 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| portjur | n/a | n/a | n/a | n/a | n/a | 40.38 | n/a | n/a | n/a | 40.29 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| pprincipe | n/a | n/a | n/a | n/a | n/a | 49.10 | n/a | n/a | n/a | 49.05 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| alienista | n/a | n/a | n/a | n/a | n/a | 46.22 | n/a | n/a | n/a | 46.17 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| floresta-bosque | n/a | n/a | n/a | n/a | n/a | 61.77 | n/a | n/a | n/a | 61.67 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| tycho | n/a | n/a | n/a | n/a | n/a | 59.14 | n/a | n/a | n/a | 59.18 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| cordial-sin | n/a | n/a | n/a | n/a | n/a | 69.62 | n/a | n/a | n/a | 69.58 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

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
| petrogold | rules+tugamorph+lexicon | 76.34 (1644) | 74.95 (1569) | 85.53 (3511) | 74.28 (1746) | 18.50 (17450) | 11.85 (15613) |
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
| petrogold | rules+tugamorph+lexicon | 187 | 247 | 1149 | 145 | 75 | 11 |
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
| floresta-bosque | rules+tugamorph+lexicon | 13822 | 13257 | 4582 | 13824 | 19305 | 5481 |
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

[← Advanced](advanced.md) · [Home](index.md) · [Homograph benchmark →](bifonia.md)
