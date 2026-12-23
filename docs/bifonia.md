# Homograph benchmark
<!-- agent-hint
covers: the homograph score of 23 taggers on the three bifonia sets, the split of the sets and the accuracy of their tags
source: benchmarks/results/bifonia/*.json, benchmarks/results/bifonia-*.json, benchmarks/results/label-batch-gold.json, benchmarks/bifonia.py
generated: no. The figure and the linked table come from python -m benchmarks.bifonia report
verify: .venv/bin/python -m pytest -q tests/test_bifonia.py
see: benchmarks.md
-->

A homograph here is a word with one spelling and two pronunciations. In European Portuguese, the noun *jogo* ("game") is /ˈʒoɡu/, and the verb form *jogo* ("I play") is /ˈʒɔɡu/. A text-to-speech system can use the part of speech to choose between them. This page shows how often a tagger gives the correct part of speech to such a word.

The part of speech is not sufficient for every word. *Sede* is a noun as "thirst" (/ˈsedɨ/) and as "headquarters" (/ˈsɛdɨ/), and *corte* is a noun as "court" and as "cut". The [bifonia](https://github.com/TigreGotico/bifonia) library chooses the pronunciation from the sentence.

The test data is the `upos` configuration of the three bifonia datasets. UPOS is the part-of-speech tag set of Universal Dependencies (UD). `BIFONIA_FILES` in `benchmarks/datasets.py` names the revision of each dataset, and the row counts below are for these revisions.

| Set | Sentences | Test rows with the homograph as a token |
| :--- | :--- | ---: |
| [bifonia-synth](https://huggingface.co/datasets/TigreGotico/bifonia-pt-homographs) | Written by language models. European Portuguese | 30,043 (sample: 4,842) |
| [bifonia-wild](https://huggingface.co/datasets/TigreGotico/bifonia-pt-homographs-wild) | Wikipedia and CommonCrawl. European and Brazilian Portuguese | 1,333 |
| [bifonia-gold](https://huggingface.co/datasets/TigreGotico/bifonia-pt-homographs-gold) | Wikipedia, subtitles and web text. Mostly European Portuguese | 445 |

## Results

![Homograph score of 23 taggers: on synthetic sentences from 93.0% for bertimbau-base-bosque to 53.0% for brill, on real sentences above 90% for every tagger. The full table gives every value](img/bifonia-homograph.png)

The homograph score is the percentage of rows where the tagger gives the homograph the part of speech that the dataset gives. `NOUN` and `PROPN` (proper noun) count as one tag, and `VERB` and `AUX` (auxiliary) count as one tag. Some rows accept two tags, for example adjective or noun.

Language models wrote or checked the part of speech of the rows, and no person verified each one. "Gold" is only the name of a set.

| Set | Best tagger | Lowest score | Score of `NOUN` for every row |
| :--- | :--- | :--- | ---: |
| bifonia-synth, sample | `onnx:bertimbau-base-bosque`, 92.98 | `brill`, 52.95 | 50.85 |
| bifonia-wild, test part | `onnx:linearsvc-lex-v1-full-int16`, 98.72 | `brill`, 94.60 | 88.00 |
| bifonia-gold, test part | `onnx:bertimbau-base-pt-pt`, 98.65 | `onnx:bilstm-morph-v1-clean`, 90.56 | 93.71 |

Bifonia-synth is the best test of the difference between nouns and verbs, because it has about the same number of each. In the two sets of real text, the homograph is a noun in most rows, so the taggers are close together. In bifonia-gold, one row is 0.22 points, and two taggers score less than `NOUN` for every row.

The order of the taggers on bifonia-synth is not their order on real text. The best tagger on bifonia-wild is number 19 on bifonia-synth. The first word is the homograph in 32% of the rows of the bifonia-synth sample, and in about 1% of the rows of the other two sets.

The six best taggers on bifonia-synth are BERTimbau models (`bertimbau` in the name), but these models are large and slow. `bertimbau-base-bosque` has 434 MB and tags 310 tokens per second on one CPU core. `linearsvc-lex-v1-full-int16` has 9 MB and tags 84,721. [Benchmarks](benchmarks.md) compares the speed, the size and the general accuracy of the taggers, and [ONNX models](onnx.md) shows how to load one.

In bifonia-synth, most errors of each tagger are in rows where the homograph is the first word. These are 1,549 of the 4,842 sample rows, and almost all of these words are verbs (*Jogo sempre...*). The best score on these rows is 83.34, and `rules` gets 0.32 because it tags the words as nouns. On the other rows, the scores go from 75.71 to 97.51.

[The full table](../benchmarks/results/bifonia/table.md) gives the UPOS accuracy and the homograph score of every tagger on every set. The number of rows is in brackets. The part `test` is the test part, `sample` is the sample of bifonia-synth, and `all` is the whole set.

## Method

- Every tagger scores the same sample of 5,004 sentences of the bifonia-synth test part. The 15 taggers that run at 1,000 tokens per second or more also score all 30,961 sentences.
- Bifonia-wild and bifonia-gold have no split of their own. The benchmark takes about 20% of the sentences as the test part, and at least one sentence for each word and sense. `bifonia_split` in `train/data.py` has the rule.
- No sentence of the test parts is in the train or dev part of the 11 training datasets of `train/data.py`. The check ignores case, punctuation and spaces. It does not find sentences that are almost equal.
- Some parts of speech in the datasets are wrong or debatable. In 19 of the 1,333 bifonia-wild rows and 3 of the 445 bifonia-gold rows, the UPOS tag of the dataset itself does not agree with the part of speech of the row. Most of these are participles in a passive (*foi solto*), where the row has adjective and UD has verb. A tagger that agrees with every UPOS tag scores 98.57 on bifonia-wild and 99.33 on bifonia-gold.
- The `rules` tagger and the ONNX models with `morph` or `lex` in their names read tugamorph. The scores come from tugamorph 1.2.0a4, and another version can change some tags.

## Accuracy of the UPOS tags

This section is about the tags behind the UPOS accuracy, not about the homograph score. Claude Opus 5.5 wrote the UPOS tags of the three datasets, and no person checked them. The same model and the same tagging guide also tagged 400 test sentences of four UD treebanks, whose tags are known:

| Treebank | Tokens | Equal to the treebank |
| :--- | ---: | ---: |
| Bosque | 2,179 | 94.81% |
| GSD | 2,297 | 94.12% |
| PUD | 2,051 | 94.25% |
| Porttinari | 1,847 | 98.32% |
| All | 8,374 | 95.26% |

A token here is a surface token: *do* is one token with the tag `ADP+DET`. `benchmarks/results/label-batch-gold.json` holds each tag of this run and the count of each type of difference. The UPOS accuracy in the full table compares a tagger with these tags, so a small difference between two taggers can come from errors in the tags.

Three facts limit this measurement:

- The tagging guide was improved between runs on the same 400 sentences, and some of its examples are phrases of these sentences. The result on other sentences can be lower.
- The treebanks are public, so the model can know some of their tags from its training.
- For the datasets, the model also received the homograph, its meaning and its part of speech. For the treebanks, it received only the sentence.

## Run it

Run these commands from a clone of the repository:

```bash
uv pip install --prerelease=allow -e ".[onnx,lexicon,tugamorph,brill]" matplotlib
python -m benchmarks.bifonia run --system rules onnx:linearsvc-morph-v1-clean
python -m benchmarks.bifonia report
python -m train.label_batch check --input benchmarks/results/label-batch-gold.json
```

`run` replaces the result file of each tagger that you name. `report` makes the table and the figure from all the result files. `check` scores the committed tags of the treebank run again. The first run downloads the datasets to `~/.cache/tugatagger/bench`, and `run` downloads each ONNX model.

An ONNX model must be a folder of the Hugging Face repository `TigreGotico/tugatagger-models`. It also needs a row in `benchmarks/results/models.json`, which `python -m benchmarks.models --model <folder>` writes.

---

[← Benchmarks](benchmarks.md) · [Home](index.md) · [Tagset converters →](tagsets.md)
