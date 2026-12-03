# Tagset converters

<!-- agent-hint: `tugatagger.tagsets` converts tags of eight Portuguese tagsets to and from UD. Each tagset is one JSON file in `tugatagger/tagsets/` that cites its documentation. verify: `python -m pytest tests/test_tagsets.py` -->

`tugatagger.tagsets` converts a native tag to a UD part of speech (UPOS) and UD features (FEATS), and converts back where the tagset can express the UD value.

```python
from tugatagger.tagsets import to_ud, from_ud

to_ud("eagles", "VMIP3S0")
# ('VERB', {'VerbForm': 'Fin', 'Mood': 'Ind', 'Tense': 'Pres', 'Person': '3', 'Number': 'Sing'})
from_ud("eagles", "NOUN", {"Gender": "Masc", "Number": "Sing"})
# 'NCMS000'
to_ud("tycho", "D-F-P")
# ('DET', {'Gender': 'Fem', 'Number': 'Plur'})
to_ud("cintil", "CJ")
# (['CCONJ', 'SCONJ'], {})
to_ud("tycho", "Q")
# None
```

`to_ud` returns `None` for a tag that the documentation of the tagset does not cover. It returns a list of UPOS values when the documentation leaves the class open. The first value is the default.

## Tagsets

| Name | Tagset | Gives | Documentation |
| :--- | :--- | :--- | :--- |
| `eagles` | EAGLES positional tags of the FreeLing Portuguese tagset | UPOS and FEATS | FreeLing manual, tagset pt |
| `cintil` | CINTIL | UPOS | CINTIL-UD paper, Table 3 |
| `visl_floresta` | Floresta Sintá(c)tica word classes | UPOS and VerbForm, PronType | VISL Floresta symbol set |
| `macmorpho` | Mac-Morpho | UPOS | Fonseca et al. 2015, Table 1 |
| `tycho` | Tycho Brahe | UPOS and FEATS | Tycho Brahe tag manual |
| `cordial_sin` | CORDIAL-SIN, based on Tycho Brahe | UPOS and FEATS | CORDIAL-SIN POS annotation manual |
| `acdc_palavras` | AC/DC pos attribute (PALAVRAS word classes) | UPOS | AC/DC annotation page |
| `colonia` | TreeTagger tags of the Colonia corpus | UPOS | Zampieri and Becker 2013, Table 3 |

Each row of a JSON file names the documentation page or table that supports it. A tag that the documentation does not cover is listed under `gaps` in the file, with the reason. A file with `extends` takes the rows and suffix tables of its base file: `cordial_sin` extends `tycho`, because the manual states that it follows the Tycho Brahe system, and lists the differences in its own rows and gaps. The `lossy` list of each file names what cannot return to the native tagset.

## From tugamorph to FEATS

`tugatagger/tagsets/tugamorph_ud.json` maps the verbal analysis of tugamorph (`tense_mood`, `person`, `number`) to UD FEATS. `verb_feats(tense_mood, person, number)` applies it, and the `rules` engine fills `Span.feats` with it. Each row cites its UD feature page.

```python
from tugatagger.tagsets import verb_feats

verb_feats("participle", None, "fpl")
# {'VerbForm': 'Part', 'Gender': 'Fem', 'Number': 'Plur'}
```

## Add a tagset

1. Save the documentation of the tagset in the papers library.
2. Write `tugatagger/tagsets/<name>.json` with `rows`, each with its `source`, and with `gaps` and `lossy`.
3. Add the name to `TAGSETS` in `tugatagger/tagsets/__init__.py`.
4. Add tests with example tags that the documentation prints.

---

[← Benchmarks](benchmarks.md) · [Home](index.md)
