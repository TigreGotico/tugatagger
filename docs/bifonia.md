# Homograph benchmark
<!-- agent-hint
covers: the homograph score of 23 taggers on the three bifonia sets, the split of the sets and the accuracy of their tags
source: benchmarks/results/bifonia/*.json, benchmarks/results/bifonia-*.json, benchmarks/results/label-batch-gold.json, benchmarks/bifonia.py
generated: no. The figure and the linked table come from python -m benchmarks.bifonia report
verify: .venv/bin/python -m pytest -q tests/test_bifonia.py
see: benchmarks.md
-->

Some Portuguese words have one spelling and two pronunciations. The noun *jogo* ("game") is /ˈʒoɡu/, and the verb form *jogo* ("I play") is /ˈʒɔɡu/. A text-to-speech system can use the part-of-speech (POS) tag to choose between them. This page shows how often a tagger gives the correct tag to such a word.

The test data is the `upos` configuration of the three [bifonia](https://github.com/TigreGotico/bifonia) datasets. `BIFONIA_FILES` in `benchmarks/datasets.py` names the revision of each dataset, and the row counts below are for these revisions.

| Set | Sentences | Test rows with the homograph as a token |
| :--- | :--- | ---: |
| [bifonia-synth](https://huggingface.co/datasets/TigreGotico/bifonia-pt-homographs) | Written by language models. European Portuguese | 30,043 (sample: 4,842) |
| [bifonia-wild](https://huggingface.co/datasets/TigreGotico/bifonia-pt-homographs-wild) | Wikipedia and CommonCrawl. European and Brazilian Portuguese | 1,333 |
| [bifonia-gold](https://huggingface.co/datasets/TigreGotico/bifonia-pt-homographs-gold) | Wikipedia, subtitles and web text. Mostly European Portuguese | 445 |

## Results

![Homograph score of 23 taggers: on synthetic sentences from 93.0% for bertimbau-base-bosque to 53.0% for brill, on real sentences above 90% for every tagger](img/bifonia-homograph.png)

The homograph score is the percentage of rows where the tagger gives the homograph the part of speech that the dataset gives. `NOUN` and `PROPN` count as one tag, and `VERB` and `AUX` count as one tag.

| Set | Best tagger | Lowest score | `NOUN` for every row |
| :--- | :--- | :--- | ---: |
| bifonia-synth, sample | `onnx:bertimbau-base-bosque`, 92.98 | `brill`, 52.95 | 50.85 |
| bifonia-wild, test part | `onnx:linearsvc-lex-v1-full-int16`, 98.72 | `brill`, 94.60 | 88.00 |
| bifonia-gold, test part | `onnx:bertimbau-base-pt-pt`, 98.65 | `onnx:bilstm-morph-v1-clean`, 90.56 | 93.71 |

Use bifonia-synth to rank the taggers. In the two sets of real text, the homograph is a noun in most rows, so the last column is already high and the taggers are close together. In bifonia-gold, one row is 0.22 points.

In bifonia-synth, most errors of each tagger are in rows where the homograph is the first word. These are 1,549 of the 4,842 sample rows, and almost all of these words are verbs (*Jogo sempre...*). The best score on these rows is 83.34, and `rules` gets 0.32 because it tags the words as nouns. On the other rows, the scores go from 75.71 to 97.51.

[The full table](../benchmarks/results/bifonia/table.md) gives the UPOS accuracy and the homograph score of every tagger on every set.

## Method

- Every tagger scores the same sample of 5,004 sentences of the bifonia-synth test part. The 15 taggers that run at 1,000 tokens per second or more also score all 30,961 sentences.
- Bifonia-wild and bifonia-gold have no split of their own. The benchmark takes about 20% of the sentences as the test part, and at least one sentence for each word and sense. `bifonia_split` in `train/data.py` has the rule.
- No sentence of the test parts is in the train or dev part of the 11 training datasets of `train/data.py`. The check ignores case, punctuation and spaces. It does not find sentences that are almost equal.
- The part of speech of a row is a label of the dataset, and some labels are wrong. In 40 of the 1,333 bifonia-wild rows and 14 of the 445 bifonia-gold rows, the model that wrote the tags did not agree with the label (field `flag`). These rows are in the score.
- The `rules` tagger and the ONNX models with `morph` or `lex` in their names read tugamorph. The scores come from tugamorph 1.2.0a4, and another version can change some tags.
- A correct tag does not always give the pronunciation. *Sede* is a noun as "thirst" (/ˈsedɨ/) and as "headquarters" (/ˈsɛdɨ/).

## Accuracy of the tags

Claude Opus 5.5 wrote the UPOS tags of the three datasets, and no person checked them. The same model and the same tagging guide also tagged 400 test sentences of four Universal Dependencies (UD) treebanks, whose tags are known:

| Treebank | Tokens | Equal to the treebank |
| :--- | ---: | ---: |
| Bosque | 2,179 | 94.81% |
| GSD | 2,297 | 94.12% |
| PUD | 2,051 | 94.25% |
| Porttinari | 1,847 | 98.32% |
| All | 8,374 | 95.26% |

A token here is a surface token: *do* is one token with the tag `ADP+DET`. `benchmarks/results/label-batch-gold.json` holds each tag of this run and the count of each type of difference. The UPOS accuracy in the full table compares a tagger with these tags, so a small difference between two taggers can come from errors in the tags.

Two facts limit this measurement:

- The tagging guide was improved between runs on the same 400 sentences, and some of its examples are phrases of these sentences. The result on other sentences can be lower.
- For the datasets, the model also received the homograph, its meaning and its part of speech. For the treebanks, it received only the sentence.

## Run it

Run these commands from a clone of the repository with the `onnx`, `lexicon`, `tugamorph` and `brill` extras:

```bash
python -m benchmarks.bifonia run --system rules onnx:linearsvc-morph-v1-clean
python -m benchmarks.bifonia report
python -m train.label_batch check --input benchmarks/results/label-batch-gold.json
```

`run` replaces the result file of each tagger that you name. `report` makes the table and the figure from all the result files, and it needs `matplotlib`. `check` scores the committed tags of the treebank run again.

---

[← Benchmarks](benchmarks.md) · [Home](index.md) · [Tagset converters →](tagsets.md)
