"""Gold loaders. Each dataset is one `Dataset` entry; `load()` returns its sentences.

Universal Dependencies treebanks are downloaded on demand from the pinned release tag
into the cache directory (`TUGATAGGER_BENCH_CACHE`, default `~/.cache/tugatagger/bench`)
and are never committed.
"""
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

UD_RELEASE = "r2.19"
UD_RAW = "https://raw.githubusercontent.com/UniversalDependencies/{repo}/{tag}/{name}"

# One gold token: form, UPOS, UD FEATS as a dict.
Token = Tuple[str, str, Dict[str, str]]


@dataclass(frozen=True)
class Sentence:
    sent_id: str
    tokens: List[Token]


@dataclass(frozen=True)
class Dataset:
    name: str
    repo: str
    prefix: str  # file name stem, e.g. "pt_bosque-ud"
    license: str
    license_phrase: str  # license URL fragment that must occur in LICENSE.txt
    variety: str
    variety_evidence: str
    split: str = "test"
    variety_of: Optional[Callable[[str], str]] = None  # sent_id -> variety

    @property
    def treebank(self) -> str:
        return self.repo


def cache_dir() -> Path:
    default = Path.home() / ".cache" / "tugatagger" / "bench"
    return Path(os.environ.get("TUGATAGGER_BENCH_CACHE", default))


def _fetch(ds: Dataset, name: str) -> Path:
    path = cache_dir() / UD_RELEASE / ds.repo / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = UD_RAW.format(repo=ds.repo, tag=UD_RELEASE, name=name)
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        path.write_bytes(data)
    return path


def parse_conllu(lines) -> List[Sentence]:
    """Parse CoNLL-U into sentences of syntactic words.

    Multiword token ranges ("3-4 do") and empty nodes ("5.1") are skipped, so the
    gold holds the syntactic words ("de", "o"), never the surface contraction.
    """
    sentences, sent_id, tokens = [], "", []
    for line in lines:
        line = line.rstrip("\n")
        if line.startswith("# sent_id"):
            sent_id = line.split("=", 1)[1].strip()
        elif line.startswith("#"):
            continue
        elif not line:
            if tokens:
                sentences.append(Sentence(sent_id, tokens))
            sent_id, tokens = "", []
        else:
            cols = line.split("\t")
            if not cols[0].isdigit():
                continue
            feats = {} if cols[5] == "_" else dict(f.split("=", 1) for f in cols[5].split("|"))
            tokens.append((cols[1], cols[3], feats))
    if tokens:
        sentences.append(Sentence(sent_id, tokens))
    return sentences


def load(ds: Dataset) -> List[Sentence]:
    license_text = _fetch(ds, "LICENSE.txt").read_text(encoding="utf-8").lower()
    if ds.license_phrase not in license_text:
        raise ValueError(f"{ds.name}: LICENSE.txt does not match {ds.license}")
    _fetch(ds, "README.md")
    path = _fetch(ds, f"{ds.prefix}-{ds.split}.conllu")
    with open(path, encoding="utf-8") as handle:
        return parse_conllu(handle)


def _bosque_variety(sent_id: str) -> str:
    # CETEMPúblico ("CP") is European, CETENFolha ("CF") is Brazilian (Bosque README).
    return {"CP": "pt-PT", "CF": "pt-BR"}[sent_id[:2]]


_BR_PORTTINARI = ("The README cites Porttinari as 'a large multi-genre treebank for "
                  "brazilian portuguese' and names no variety itself")

DATASETS: Dict[str, Dataset] = {d.name: d for d in [
    Dataset("bosque", "UD_Portuguese-Bosque", "pt_bosque-ud", "CC BY-SA 4.0",
            "licenses/by-sa/4.0", "pt-PT+pt-BR",
            "README: 'contains both European (CETEMPúblico) and Brazilian (CETENFolha) "
            "variants'. Sent_id prefix CP is European, CF is Brazilian",
            variety_of=_bosque_variety),
    Dataset("gsd", "UD_Portuguese-GSD", "pt_gsd-ud", "CC BY-SA 4.0",
            "licenses/by-sa/4.0", "pt-BR",
            "README: 'The Brazilian Portuguese UD is converted from the Google "
            "Universal Dependency Treebanks'"),
    Dataset("pud", "UD_Portuguese-PUD", "pt_pud-ud", "CC BY-SA 3.0",
            "licenses/by-sa/3.0", "unspecified",
            "README names no variety. It is the 1000-sentence parallel PUD set"),
    Dataset("cintil", "UD_Portuguese-CINTIL", "pt_cintil-ud", "CC BY-NC-ND 4.0",
            "licenses/by-nc-nd/4.0", "pt-PT (inferred)",
            "README names no variety. It credits PORTULAN CLARIN and Portuguese "
            "FCT projects and describes 'mostly newspaper text'"),
    Dataset("petrogold", "UD_Portuguese-PetroGold", "pt_petrogold-ud", "CC BY-SA 4.0",
            "licenses/by-sa/4.0", "pt-BR",
            "README: 'academic texts from the oil & gas domain in Brazilian Portuguese'"),
    Dataset("porttinari", "UD_Portuguese-Porttinari", "pt_porttinari-ud", "CC BY 4.0",
            "licenses/by/4.0", "pt-BR (inferred)", _BR_PORTTINARI),
    Dataset("dantestocks", "UD_Portuguese-DANTEStocks", "pt_dantestocks-ud", "CC BY 4.0",
            "licenses/by/4.0", "pt-BR",
            "README: 'a collection of Brazilian Portuguese tweets on the stock market domain'"),
    Dataset("portjur", "UD_Portuguese-PortJur", "pt_portjur-ud", "CC BY-SA 4.0",
            "licenses/by-sa/4.0", "pt-BR (inferred)",
            "Legal portion of Porttinari. " + _BR_PORTTINARI),
    Dataset("pprincipe", "UD_Portuguese-PPrincipe", "pt_pprincipe-ud", "CC BY-SA 4.0",
            "licenses/by-sa/4.0", "pt-BR (inferred)",
            "Literary portion of Porttinari. " + _BR_PORTTINARI),
    Dataset("alienista", "UD_Portuguese-Alienista", "pt_alienista-ud", "CC BY-SA 4.0",
            "licenses/by-sa/4.0", "pt-BR (inferred)",
            "Literary portion of Porttinari (O Alienista). " + _BR_PORTTINARI),
]}
