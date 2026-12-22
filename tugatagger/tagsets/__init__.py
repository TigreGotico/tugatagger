"""Convert tags of Portuguese tagsets to and from UD (UPOS and FEATS).

Each tagset is a JSON file in this directory that cites its documentation.

    to_ud("eagles", "VMIP3S0")  ->  ("VERB", {"VerbForm": "Fin", "Mood": "Ind", ...})
    from_ud("eagles", "NOUN", {"Gender": "Masc", "Number": "Sing"})  ->  "NCMS000"

`to_ud` returns `(upos, feats)`. `upos` is a string, or a list of accepted values
when the documentation leaves the class open (the first value is the default).
It returns `None` for a tag that the documentation does not cover.
"""
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

__all__ = ["TAGSETS", "load", "to_ud", "from_ud", "upos_set", "verb_feats"]

TAGSETS = ("eagles", "cintil", "visl_floresta", "macmorpho", "tycho", "cordial_sin", "acdc_palavras", "colonia")
TYCHO_LIKE = ("tycho", "cordial_sin")
Upos = Union[str, List[str]]
_HAS_TEXT = re.compile(r"\w")


@lru_cache(maxsize=None)
def load(tagset: str) -> dict:
    """The tagset file. A file with `extends` adds its rows and suffix tables to those of the base file."""
    spec = json.loads((Path(__file__).parent / f"{tagset}.json").read_text(encoding="utf-8"))
    if "extends" in spec:
        base = load(spec["extends"])
        own = {row["tag"] for row in spec["rows"]}
        spec["rows"] = [r for r in base["rows"] if r["tag"] not in own] + spec["rows"]
        spec["suffix_feats"] = {g: {**base["suffix_feats"][g], **spec["suffix_feats"].get(g, {})} for g in base["suffix_feats"]} | {
            g: t for g, t in spec["suffix_feats"].items() if g not in base["suffix_feats"]}
    return spec


def upos_set(upos: Upos) -> List[str]:
    return [upos] if isinstance(upos, str) else upos


@lru_cache(maxsize=None)
def _rows(tagset: str) -> Dict[str, dict]:
    return {r["tag"]: r for r in load(tagset)["rows"]}


def _eagles_to_ud(tag: str) -> Optional[Tuple[Upos, Dict[str, str]]]:
    spec = load("eagles")
    if tag in spec["punctuation"]["tags"]:
        return "PUNCT", {}
    category = spec["categories"].get(tag[:1])
    if category is None or len(tag) != spec["length"][tag[0]]:
        return None
    upos, feats = category.get("upos"), dict(category.get("feats", {}))
    for position, char in zip(category["positions"], tag[1:]):
        if char == "0":
            continue
        value = position["values"].get(char)
        if value is None:
            return None
        upos = value.get("upos", upos)
        feats.update(value["feats"])
    return upos, feats


def _flat_base(tagset: str, tag: str) -> Optional[str]:
    """The key of `tag` in the rows, or None when the documentation does not cover it."""
    spec = load(tagset)
    if tagset == "macmorpho":
        return tag.split("|")[0]
    if tagset == "cintil":
        m = re.match(spec["strip"]["pattern"], tag)
        return m.group(1) if m else tag
    if tagset in TYCHO_LIKE:
        if "+" in tag or "!" in tag:
            return None
        base = tag.split("-")[0]
        cluster = spec.get("cluster")
        return re.sub(cluster, r"\1", base) if cluster else base
    if tagset == "acdc_palavras":
        return None if "+" in tag else tag.split("_")[0]
    return tag


def _tycho_feats(tagset: str, row: dict, tag: str) -> Dict[str, str]:
    group = row.get("group")
    if group is None:
        return {}
    table = load(tagset)["suffix_feats"]
    parts = tag.split("-")[1:]
    feats: Dict[str, str] = dict(table["verb"][""]) if group == "verb" and not parts else {}
    nominal = group == "nominal"
    for part in parts:
        feats.update(table["nominal" if nominal else "verb"].get(part, {}))
        if group == "verb" and not nominal:
            feats.update(table.get("person", {}).get(part, {}))
        nominal = nominal or part == "AN"  # after the passive participle, F and P are gender and number
    return feats


def _is_punctuation(tagset: str, tag: str, form: Optional[str]) -> bool:
    if tagset == "macmorpho":
        return form is not None and tag == form and not _HAS_TEXT.search(form)
    if tagset in ("tycho", "visl_floresta"):
        return not _HAS_TEXT.search(tag)
    if tagset == "cordial_sin":
        return tag in load(tagset)["punctuation"]["tags"]
    if tagset == "acdc_palavras":
        return form is not None and not _HAS_TEXT.search(form)
    return False


def to_ud(tagset: str, tag: str, form: Optional[str] = None) -> Optional[Tuple[Upos, Dict[str, str]]]:
    """`form` is the token text. Mac-Morpho needs it, because its punctuation tag is the token."""
    if tagset == "eagles":
        return _eagles_to_ud(tag)
    if _is_punctuation(tagset, tag, form):
        return "PUNCT", {}
    base = _flat_base(tagset, tag)
    row = _rows(tagset).get(base) if base is not None else None
    if row is None:
        return None
    feats = dict(row.get("feats", {}))
    upos = row["upos"]
    if tagset in TYCHO_LIKE:
        feats.update(_tycho_feats(tagset, row, tag))
        if "AN" in tag.split("-")[1:]:
            upos = ["VERB", "ADJ"]  # tycho/pos2016.html: passive participles are also read as adjectives
    return upos, feats


def from_ud(tagset: str, upos: str, feats: Optional[Dict[str, str]] = None) -> Optional[str]:
    """The tag of `tagset` whose UD value fits (`upos`, `feats`) best, or None."""
    feats = feats or {}
    if tagset == "eagles":
        return _eagles_from_ud(upos, feats)
    best, best_score = None, -1
    for row in load(tagset)["rows"]:
        if upos_set(row["upos"])[0] != upos or not row.get("feats", {}).items() <= feats.items():
            continue
        score = len(row.get("feats", {}))
        if score > best_score:
            best, best_score = row, score
    if best is None:
        return None
    if tagset in TYCHO_LIKE:
        return _tycho_from_ud(tagset, best, feats)
    return best["tag"]


def _tycho_from_ud(tagset: str, row: dict, feats: Dict[str, str]) -> str:
    group = row.get("group")
    if group is None:
        return row["tag"]
    table = load(tagset)["suffix_feats"][group]
    if group == "verb":
        for suffix, want in table.items():
            if suffix and want.items() <= feats.items() and feats.get("VerbForm") != "Inf":
                return f"{row['tag']}-{suffix}"
        return row["tag"]
    tag = row["tag"]
    for suffix in ("F", "P"):
        if table[suffix].items() <= feats.items():
            tag += f"-{suffix}"
    return tag


def _eagles_from_ud(upos: str, feats: Dict[str, str]) -> Optional[str]:
    spec = load("eagles")
    for letter, category in spec["categories"].items():
        type_values = category["positions"][0]["values"] if category["positions"] else {}
        accepted = {category.get("upos")} | {v["upos"] for v in type_values.values() if "upos" in v}
        if upos not in accepted:
            continue
        chars = []
        for position in category["positions"]:
            best, score = "0", -1
            for char, value in position["values"].items():
                fits = value["feats"].items() <= feats.items() and value.get("upos", upos) == upos
                if fits and len(value["feats"]) > score:
                    best, score = char, len(value["feats"])
            chars.append(best)
        return (letter + "".join(chars)).ljust(spec["length"][letter], "0")
    return None


@lru_cache(maxsize=None)
def _verb_tables() -> dict:
    spec = load("tugamorph_ud")
    return {key: {row[key]: row["feats"] for row in spec[key]}
            for key in ("tense_mood", "person", "number")}


def verb_feats(tense_mood: Optional[str], person: Optional[int], number: Optional[str]) -> Dict[str, str]:
    """UD FEATS of a tugamorph verbal analysis. A value with no row (such as tense_mood "none") adds nothing."""
    tables = _verb_tables()
    return {**tables["tense_mood"].get(tense_mood, {}), **tables["person"].get(person, {}),
            **tables["number"].get(number, {})}
