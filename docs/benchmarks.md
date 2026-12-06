# Benchmarks

<!-- agent-hint
covers: UPOS accuracy of every engine on each treebank and corpus, the FEATS scores, the excluded tokens and the sources of the data
source: benchmarks/results/*.json, benchmarks/report.py
generated: yes, by python -m benchmarks.report. Edit the generator, never a number
verify: .venv/bin/python -m pytest -q tests/test_benchmarks.py::test_docs_page_matches_result_files
see: tagsets.md
-->

Each engine tags the test split of every open Universal Dependencies (UD) Portuguese treebank, and four other Portuguese corpora whose tags tugatagger converts to UPOS. The score is UPOS accuracy in percent.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/benchmarks-dark.svg">
  <img alt="UPOS accuracy of the best engine per dataset: bosque 91.2%, bosque pt-BR 91.0%, bosque pt-PT 91.2%, gsd 81.4%, pud 81.6%, cintil 79.2%, petrogold 87.0%, porttinari 82.5%, dantestocks 66.0%, portjur 81.6%, pprincipe 84.2%, alienista 81.7%, floresta-bosque 92.8%, floresta-bosque pt-BR 94.1%, floresta-bosque pt-PT 92.1%, macmorpho 82.4%, tycho 79.8%, cordial-sin 82.0%" src="img/benchmarks.svg">
</picture>

`img/plot_benchmarks.py` makes this figure from `benchmarks/results/*.json`.

## Results

| Dataset | Variety | Tokens | dummy | dummy+tugamorph | lexicon | brill | rules | rules+extras |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | pt-PT+pt-BR | 27604 | 75.27 | 72.77 | 68.86 | 91.15 | 79.09 | 80.37 |
| bosque pt-BR | pt-BR | 10313 | 76.22 | 73.26 | 68.99 | 90.98 | 80.15 | 81.09 |
| bosque pt-PT | pt-PT | 17291 | 74.70 | 72.48 | 68.79 | 91.24 | 78.46 | 79.94 |
| gsd | pt-BR | 31477 | 75.93 | 73.05 | 67.67 | 71.64 | 80.57 | 81.43 |
| pud | unspecified | 23407 | 74.82 | 73.34 | 69.90 | 79.69 | 79.67 | 81.63 |
| cintil | pt-PT (inferred) | 82298 | 69.83 | 67.38 | 63.26 | 79.16 | 75.00 | 77.05 |
| petrogold | pt-BR | 29623 | 77.22 | 74.50 | 73.30 | 87.03 | 80.23 | 79.47 |
| porttinari | pt-BR (inferred) | 33580 | 76.28 | 74.65 | 71.03 | 77.16 | 80.44 | 82.54 |
| dantestocks | pt-BR | 10061 | 62.32 | 61.74 | 57.94 | 66.03 | 63.49 | 64.35 |
| portjur | pt-BR (inferred) | 20345 | 76.96 | 75.07 | 73.08 | 79.13 | 80.46 | 81.56 |
| pprincipe | pt-BR (inferred) | 16800 | 72.20 | 76.14 | 74.69 | 84.18 | 76.92 | 83.31 |
| alienista | pt-BR (inferred) | 10099 | 73.41 | 74.35 | 71.73 | 81.19 | 77.78 | 81.70 |
| floresta-bosque | pt-PT+pt-BR | 206508 | 76.67 | 77.37 | 75.94 | 92.83 | 80.93 | 84.79 |
| floresta-bosque pt-BR | pt-BR | 77201 | 77.61 | 78.11 | 76.72 | 94.10 | 81.77 | 85.46 |
| floresta-bosque pt-PT | pt-PT | 129307 | 76.11 | 76.92 | 75.48 | 92.07 | 80.43 | 84.39 |
| macmorpho | pt-BR | 121657 | 75.96 | 74.79 | 70.31 | 65.34 | 79.97 | 82.39 |
| tycho | historical, mixed | 93641 | 69.62 | 71.21 | 68.05 | 79.77 | 73.17 | 77.36 |
| cordial-sin | pt-PT dialects | 66032 | 71.92 | 75.28 | 74.78 | 74.97 | 77.52 | 82.05 |

The columns are the engines. `dummy` and `rules` run with the optional packages `tugamorph` and `tugalex` blocked. `dummy+tugamorph` runs with `tugamorph` installed and `tugalex` blocked. `lexicon`, `brill` and `rules+extras` run with both packages installed. A treebank with sentence-level varieties has one extra row for each variety. `onnx` is the logistic-regression model of `train/sklearn_logreg.py`, and the result file names its training treebanks. A star marks an in-domain `onnx` score: the model trained on the train split of that treebank, or the dataset holds that treebank.

## Method

- Gold: the syntactic words of a UD treebank, with multiword tokens split. The input to each engine is the gold words joined by one space, so a contraction such as "do" is the two words "de o". Every engine is scored on the same gold tokens.
- Other corpora: the native tags (Mac-Morpho, Tycho Brahe, CORDIAL-SIN, Floresta) convert to UPOS through `tugatagger.tagsets`. A tag that the tagset documentation does not cover has no UPOS, and its token is excluded from the score. The result file lists the excluded count. Where the documentation leaves the class open (for example a participle can be a verb or an adjective), any listed UPOS counts as correct. Mac-Morpho, Tycho Brahe and CORDIAL-SIN have no split, so the runner scores a fixed sample of every n-th sentence, named in the split column.
- onnx: the training data excludes every sentence that is also in a scored dataset, except in Floresta Bosque, which holds all of UD Bosque. `train/data.py` checks this by sentence hash.
- brill: its Portuguese model is `pt_bosque-ud-brill`. Its Bosque scores are in-domain, and the overlap of its training split with the Bosque test split is not checked.
- Alignment: the gold tokens and the engine tokens lie over the same text without spaces. A gold token takes the tag of the engine token that starts at the same character. If that engine token ends elsewhere, the token counts as wrong and is listed under `unaligned_tokens` in the result file. `unaligned_tokens` counts the scored gold tokens that no engine token covers exactly. On CINTIL most of them are the first word of a contraction, which the corpus writes with a final underscore (`de_`, `em_`): the tokenizer gives the underscore its own token.
- Abbreviations: `tugatagger/data/abbreviations.json` comes from the same test splits that the benchmark scores. The tokenizer score on those splits is therefore in-sample.
- Data: each treebank downloads on demand from its UD release tag into a cache directory, and never enters this repository. Set `TUGATAGGER_BENCH_CACHE` to move the cache. CORDIAL-SIN (CC BY-NC-ND) also downloads to the cache, for evaluation only. The corpora behind a registration or click-through licence read from the directory in `TUGATAGGER_BENCH_<NAME>_DIR`, for example `TUGATAGGER_BENCH_CINTIL_DEFINITIONS_DIR`.
- Run: `python -m benchmarks.run` writes the result files, and `python -m benchmarks.report` writes this page. Result files are always regenerated for all engines together.
- Tagger version: tugatagger 0.6.4a1.

## FEATS

The engines that read UD features are `rules+extras`. They take the verb features (Mood, Tense, VerbForm, Person, Number) and the participle Gender and Number from tugamorph, through the table `tugatagger/tagsets/tugamorph_ud.json`. The other engines give no FEATS, so their cells hold "n/a" and not 0. `rules` runs with tugamorph blocked and reads none either.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/benchmarks-feats-dark.svg">
  <img alt="Accuracy on each of the six features per dataset, and the exact match on the six features: bosque 12.4%, gsd 6.2%, pud 0.0%, cintil 14.5%, petrogold 14.1%, porttinari 16.9%, dantestocks 14.3%, portjur 11.5%, pprincipe 18.8%, alienista 14.1%, floresta-bosque 15.5%, tycho 9.9%, cordial-sin 32.6%" src="img/benchmarks-feats.svg">
</picture>

`img/plot_benchmarks.py` makes this figure from `benchmarks/results/*.json`. The data is in `img/benchmarks-feats.json`.

Three scores, each in percent, over the scored tokens of the gold:

- FEATS exact match: the predicted features equal all gold features, on tokens where the gold has any feature. The engine reads six features only, so a token with a gold feature outside them (PronType, Definite, Degree) never matches.
- Exact match on the six features: the same test with both sides cut to Mood, Tense, VerbForm, Person, Number and Gender, on tokens where the gold has any of them.
- AllTags: the UPOS is correct and the predicted features equal the gold features, on every scored token. A token with no features on both sides counts as correct.

| FEATS exact match | dummy | dummy+tugamorph | lexicon | brill | rules | rules+extras |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | n/a | n/a | n/a | n/a | n/a | 10.55 |
| gsd | n/a | n/a | n/a | n/a | n/a | 4.28 |
| pud | n/a | n/a | n/a | n/a | n/a | 0.04 |
| cintil | n/a | n/a | n/a | n/a | n/a | 13.82 |
| petrogold | n/a | n/a | n/a | n/a | n/a | 10.59 |
| porttinari | n/a | n/a | n/a | n/a | n/a | 14.43 |
| dantestocks | n/a | n/a | n/a | n/a | n/a | 11.53 |
| portjur | n/a | n/a | n/a | n/a | n/a | 7.92 |
| pprincipe | n/a | n/a | n/a | n/a | n/a | 17.65 |
| alienista | n/a | n/a | n/a | n/a | n/a | 12.96 |
| floresta-bosque | n/a | n/a | n/a | n/a | n/a | 6.95 |
| tycho | n/a | n/a | n/a | n/a | n/a | 9.92 |
| cordial-sin | n/a | n/a | n/a | n/a | n/a | 32.65 |

| Exact match on the six features | dummy | dummy+tugamorph | lexicon | brill | rules | rules+extras |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | n/a | n/a | n/a | n/a | n/a | 12.44 |
| gsd | n/a | n/a | n/a | n/a | n/a | 6.23 |
| pud | n/a | n/a | n/a | n/a | n/a | 0.04 |
| cintil | n/a | n/a | n/a | n/a | n/a | 14.49 |
| petrogold | n/a | n/a | n/a | n/a | n/a | 14.13 |
| porttinari | n/a | n/a | n/a | n/a | n/a | 16.94 |
| dantestocks | n/a | n/a | n/a | n/a | n/a | 14.27 |
| portjur | n/a | n/a | n/a | n/a | n/a | 11.52 |
| pprincipe | n/a | n/a | n/a | n/a | n/a | 18.83 |
| alienista | n/a | n/a | n/a | n/a | n/a | 14.14 |
| floresta-bosque | n/a | n/a | n/a | n/a | n/a | 15.49 |
| tycho | n/a | n/a | n/a | n/a | n/a | 9.92 |
| cordial-sin | n/a | n/a | n/a | n/a | n/a | 32.65 |

| AllTags (UPOS and FEATS) | dummy | dummy+tugamorph | lexicon | brill | rules | rules+extras |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | n/a | n/a | n/a | n/a | n/a | 36.47 |
| gsd | n/a | n/a | n/a | n/a | n/a | 56.69 |
| pud | n/a | n/a | n/a | n/a | n/a | 32.52 |
| cintil | n/a | n/a | n/a | n/a | n/a | 38.89 |
| petrogold | n/a | n/a | n/a | n/a | n/a | 35.78 |
| porttinari | n/a | n/a | n/a | n/a | n/a | 45.29 |
| dantestocks | n/a | n/a | n/a | n/a | n/a | 37.78 |
| portjur | n/a | n/a | n/a | n/a | n/a | 39.74 |
| pprincipe | n/a | n/a | n/a | n/a | n/a | 46.62 |
| alienista | n/a | n/a | n/a | n/a | n/a | 43.36 |
| floresta-bosque | n/a | n/a | n/a | n/a | n/a | 60.85 |
| tycho | n/a | n/a | n/a | n/a | n/a | 58.79 |
| cordial-sin | n/a | n/a | n/a | n/a | n/a | 68.34 |

The next table gives the accuracy on each feature separately. A feature is scored on the tokens where the gold has it, and the engine counts as wrong when it predicts another value or none. The cell shows the accuracy and, in brackets, the number of gold tokens. The engine reads Number and Gender on verbs and participles only, so a nominal token with a gold Number or Gender counts as wrong.

| Dataset | Engine | Mood | Tense | VerbForm | Person | Number | Gender |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | rules+extras | 73.83 (1960) | 71.38 (1859) | 75.90 (3207) | 56.91 (2307) | 14.21 (16145) | 4.93 (13256) |
| gsd | rules+extras | 78.33 (300) | 76.19 (273) | 77.62 (554) | 61.78 (348) | 6.45 (5831) | 2.05 (5265) |
| pud | rules+extras | 82.55 (1765) | 73.06 (1704) | 77.78 (9) | 54.72 (2416) | 16.16 (13912) | 5.01 (12281) |
| cintil | rules+extras | 76.10 (6122) | 74.14 (5951) | 77.29 (9713) | 56.96 (7333) | 16.10 (41986) | 5.24 (34780) |
| petrogold | rules+extras | 72.99 (1644) | 72.15 (1569) | 79.41 (3511) | 69.01 (1746) | 18.09 (17450) | 11.75 (15613) |
| porttinari | rules+extras | 73.97 (2900) | 71.95 (2827) | 77.41 (4524) | 50.33 (3775) | 17.53 (16911) | 5.59 (12909) |
| dantestocks | rules+extras | 49.65 (715) | 56.66 (593) | 61.63 (1006) | 43.18 (799) | 14.53 (3579) | 4.63 (2659) |
| portjur | rules+extras | 67.79 (804) | 66.88 (779) | 76.53 (1900) | 41.05 (1218) | 12.09 (10798) | 7.44 (9019) |
| pprincipe | rules+extras | 76.25 (2253) | 75.21 (2178) | 79.42 (2925) | 37.86 (3518) | 21.81 (8842) | 3.67 (5688) |
| alienista | rules+extras | 76.81 (996) | 71.40 (972) | 78.64 (1428) | 34.56 (1441) | 18.01 (5319) | 4.16 (3942) |
| floresta-bosque | rules+extras | n/a | n/a | 73.15 (26537) | n/a | n/a | n/a |
| tycho | rules+extras | 61.89 (10357) | 53.26 (10194) | 69.30 (15641) | n/a | 6.48 (8747) | 6.43 (6535) |
| cordial-sin | rules+extras | 75.02 (9799) | 53.45 (9709) | 74.42 (12771) | 58.80 (9897) | 54.31 (13928) | 3.97 (3828) |

The same features on gold verbs and auxiliaries only (gold UPOS VERB or AUX). A verb with a gold feature counts as wrong when the engine predicts another value or none. This is the fair test for an engine that reads verb features only.

| Dataset | Engine | Mood | Tense | VerbForm | Person | Number | Gender |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | rules+extras | 73.83 (1960) | 71.38 (1859) | 75.90 (3207) | 65.72 (1998) | 75.16 (2452) | 82.37 (448) |
| gsd | rules+extras | 78.33 (300) | 76.19 (273) | 77.62 (554) | 69.81 (308) | 78.84 (397) | 83.15 (89) |
| pud | rules+extras | 82.55 (1765) | 73.06 (1704) | 77.78 (9) | 74.02 (1786) | 82.87 (2154) | 82.07 (368) |
| cintil | rules+extras | 76.10 (6122) | 74.14 (5951) | 77.29 (9713) | 65.26 (6401) | 75.22 (7830) | 81.22 (1427) |
| petrogold | rules+extras | 72.99 (1644) | 72.15 (1569) | 79.41 (3511) | 72.03 (1673) | 81.51 (2813) | 90.70 (1140) |
| porttinari | rules+extras | 73.97 (2900) | 71.95 (2827) | 77.10 (4336) | 64.69 (2937) | 74.04 (3359) | 78.20 (422) |
| dantestocks | rules+extras | 49.65 (715) | 56.66 (593) | 61.40 (1000) | 47.92 (720) | 53.10 (791) | 70.42 (71) |
| portjur | rules+extras | 67.79 (804) | 66.88 (779) | 76.07 (1784) | 60.31 (829) | 70.85 (1372) | 79.01 (543) |
| pprincipe | rules+extras | 76.25 (2253) | 75.21 (2178) | 79.54 (2825) | 58.91 (2261) | 75.16 (2355) | 76.60 (94) |
| alienista | rules+extras | 76.81 (996) | 71.40 (972) | 79.01 (1358) | 49.95 (997) | 76.14 (1073) | 76.32 (76) |
| floresta-bosque | rules+extras | n/a | n/a | 73.15 (26537) | n/a | n/a | n/a |
| tycho | rules+extras | 61.89 (10357) | 53.26 (10194) | 69.30 (15641) | n/a | 78.38 (458) | 75.97 (516) |
| cordial-sin | rules+extras | 75.02 (9799) | 53.45 (9709) | 74.42 (12771) | 58.80 (9897) | 74.98 (10015) | 65.26 (213) |

False positives: the values that the engine predicts and the gold does not give, counted per feature over all scored tokens. A value counts when the gold token has another value or none of that feature. The counts come from the `values` block of each result file.

| Dataset | Engine | Mood | Tense | VerbForm | Person | Number | Gender |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| bosque | rules+extras | 355 | 401 | 778 | 425 | 153 | 56 |
| gsd | rules+extras | 1816 | 1768 | 3219 | 1755 | 2451 | 749 |
| pud | rules+extras | 307 | 434 | 3028 | 403 | 142 | 50 |
| cintil | rules+extras | 1080 | 1104 | 2264 | 1314 | 811 | 254 |
| petrogold | rules+extras | 228 | 277 | 1160 | 181 | 74 | 10 |
| porttinari | rules+extras | 435 | 441 | 868 | 571 | 285 | 57 |
| dantestocks | rules+extras | 130 | 133 | 248 | 99 | 51 | 4 |
| portjur | rules+extras | 369 | 341 | 656 | 288 | 188 | 34 |
| pprincipe | rules+extras | 131 | 158 | 193 | 419 | 36 | 4 |
| alienista | rules+extras | 116 | 158 | 181 | 346 | 51 | 1 |
| floresta-bosque | rules+extras | 13567 | 13009 | 4631 | 12998 | 18359 | 5361 |
| tycho | rules+extras | 2081 | 2782 | 2843 | 7864 | 9287 | 1570 |
| cordial-sin | rules+extras | 626 | 2738 | 922 | 1932 | 953 | 614 |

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

- rules+extras: Mood=Imp (430 gold tokens).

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
| cintil-definitions | pt-PT | CC BY 3.0 | reader ready, data not available | PORTULAN CLARIN, CC BY click-through licence, no account: https://portulanclarin.net/repository/download/2f2a00e4b92f11e1a404080027e73ea2eccd095ad8b0407989b2adb143ab6095/ | The ctag set is the CINTIL set of the concordancer tables. No standalone tagset document is saved |
| cintil-upos | pt-PT | CC BY-NC-ND | reader unverified | PORTULAN CLARIN, CC BY-NC-ND click-through licence, no account: https://portulanclarin.net/repository/download/3aeee0ba7d2511ec93d302420a87011b71d1cce08e0e4689a3ce96b6fda67312/ | The page has no format document or sample. The reader assumes CoNLL-U |
| cintil-corpus | pt-PT | ELRA end-user licence, academic non-commercial use | reader unverified | PORTULAN CLARIN, ELRA end-user click-through licence, no account: https://portulanclarin.net/repository/download/fe32ebf2485511e2a2aa782bcb074135aa0fdcd287ac45e7b67de9c36d8d2890/ | The notes give four columns and no sample: the tab separator and the '#' between POS and inflection are assumed |
| cetempublico | pt-PT | Free to registered users, research use only (Leia-me) | reader unverified | Registration form at https://www.linguateca.pt/cetempublico/informacoes.html. The plain text has no POS: the reader needs the PALAVRAS vertical (AC/DC) version | No raw vertical sample is saved: the column order word, lemma, pos follows the CWB attribute list of the AC/DC page |
| cetenfolha | pt-BR | Free text by FTP, licence text not found | reader unverified | FTP at cetempublico.linguateca.pt with the credentials on the CETENFolha page of Linguateca. The plain text has no POS: the reader needs a PALAVRAS vertical version | No annotated vertical documentation for CETENFolha is saved: the layout of CETEMPúblico is assumed |
| c-oral-rom | pt-PT | Academic non-commercial use | format undocumented | PORTULAN CLARIN, click-through licence, no account (C-ORAL-ROM_EXM): https://portulanclarin.net/repository/download/362a2020cf5711e1a404080027e73ea28eaaf998e9aa47739841451ea4e16f51/ | No sample lines or file names, and no tagset document (Mendes, Amaro and Nascimento 2004 is not saved) |
| colonia | historical, mixed | Not verified | reader unverified | The host corporavm.uni-koeln.de did not answer. The AC/DC copy at https://www.linguateca.pt/acesso/corpus.php?corpus=COLONIA is PALAVRAS-tagged, not TreeTagger | No file samples or host: three columns token, tag, lemma follow the paper. One file layout is assumed |

## Add a dataset

Add one `Dataset` entry to `benchmarks/datasets.py`. For a UD treebank the entry names the repository, the file prefix, the license and the evidence for the variety. For another corpus the entry also names a reader function that returns sentences, and the tagset that converts its tags. For a corpus that needs a licence, give the access route in `access`. The name of the environment variable follows from the dataset name. Write a unit test on a small synthetic sample in the documented format.

---

[← Advanced](advanced.md) · [Home](index.md) · [Tagset converters →](tagsets.md)
