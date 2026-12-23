# Tagset converters
<!-- agent-hint
covers: the conversion of eight Portuguese native tagsets to and from UD, the tagset files and the verb FEATS table
source: tugatagger/tagsets/__init__.py:to_ud, tugatagger/tagsets/__init__.py:from_ud, tugatagger/tagsets/__init__.py:TAGSETS, tugatagger/tagsets/tugamorph_ud.json
generated: no
verify: .venv/bin/python -m pytest -q tests/test_docs.py -k tagsets
see: benchmarks.md
-->

`tugatagger.tagsets` converts a native tag to a UD part of speech (UPOS) and UD features (FEATS). Where the tagset can express the UD value, it converts back.

```python
from tugatagger.tagsets import from_ud, to_ud

print(to_ud("eagles", "VMIP3S0"))
print(from_ud("eagles", "NOUN", {"Gender": "Masc", "Number": "Sing"}))
print(to_ud("tycho", "D-F-P"))
print(to_ud("cintil", "CJ"))
print(to_ud("tycho", "Q"))
```

```text
('VERB', {'VerbForm': 'Fin', 'Mood': 'Ind', 'Tense': 'Pres', 'Person': '3', 'Number': 'Sing'})
NCMS000
('DET', {'Gender': 'Fem', 'Number': 'Plur'})
(['CCONJ', 'SCONJ'], {})
None
```

`to_ud` returns `None` for a tag that the documentation of the tagset does not cover. It returns a list of UPOS values when the documentation leaves the class open. The first value of the list is the default.

## Tagsets

| Name | Tagset | Gives | Documentation |
| :--- | :--- | :--- | :--- |
| `eagles` | EAGLES positional tags of the FreeLing Portuguese tagset | UPOS and FEATS | FreeLing manual, tagset pt |
| `cintil` | CINTIL | UPOS | CINTIL-UD paper, Table 3 |
| `visl_floresta` | Floresta Sintá(c)tica word classes | UPOS, VerbForm and PronType | VISL Floresta symbol set |
| `macmorpho` | Mac-Morpho | UPOS | Fonseca et al. 2015, Table 1 |
| `tycho` | Tycho Brahe | UPOS and FEATS | Tycho Brahe tag manual |
| `cordial_sin` | CORDIAL-SIN, based on Tycho Brahe | UPOS and FEATS | CORDIAL-SIN POS annotation manual |
| `acdc_palavras` | AC/DC pos attribute (PALAVRAS word classes) | UPOS | AC/DC annotation page |
| `colonia` | TreeTagger tags of the Colonia corpus | UPOS | Zampieri and Becker 2013, Table 3 |

Each row of a tagset file names the documentation page or table that supports it. A tag that the documentation does not cover is listed under `gaps` in the file, with the reason. A file with `extends` takes the rows and suffix tables of its base file. `cordial_sin` extends `tycho`, because the CORDIAL-SIN manual follows the Tycho Brahe system, and it lists its own differences in its rows and gaps. The `lossy` list of each file names what cannot return to the native tagset.

## From tugamorph to FEATS

`tugatagger/tagsets/tugamorph_ud.json` maps the verbal analysis of tugamorph (`tense_mood`, `person` and `number`) to UD FEATS. `verb_feats()` applies this table, and the `rules` engine fills `Span.feats` with its result. Each row of the table cites its UD feature page.

```python
from tugatagger.tagsets import verb_feats

print(verb_feats("participle", None, "fpl"))
```

```text
{'VerbForm': 'Part', 'Gender': 'Fem', 'Number': 'Plur'}
```

## Add a tagset

1. Save the documentation of the tagset in the papers library.
2. Write `tugatagger/tagsets/<name>.json` with `rows`, each row with its `source`, and with `gaps` and `lossy`.
3. Add the name to `TAGSETS` in `tugatagger/tagsets/__init__.py`.
4. Add tests with example tags that the documentation prints.

---
[← Homograph benchmark](bifonia.md) · [Home](index.md)
