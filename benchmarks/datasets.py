"""Gold loaders. Each dataset is one `Dataset` entry; `load()` returns its sentences.

Universal Dependencies treebanks are downloaded on demand from the pinned release tag
into the cache directory (`TUGATAGGER_BENCH_CACHE`, default `~/.cache/tugatagger/bench`)
and are never committed.
"""
import gzip
import io
import os
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

UD_RELEASE = "r2.19"
UD_RAW = "https://raw.githubusercontent.com/UniversalDependencies/{repo}/{tag}/{name}"

# One gold token: form, UPOS, UD FEATS as a dict. UPOS is a list when the tagset
# documentation accepts several values, and None when it does not cover the tag.
Token = Tuple[str, Union[str, List[str], None], Dict[str, str]]


@dataclass(frozen=True)
class Sentence:
    sent_id: str
    tokens: List[Token]
    tags: Tuple[str, ...] = ()  # native tag of each token, for corpora with a tagset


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
    reader: Optional[Callable[["Dataset"], List[Sentence]]] = None  # None: a UD treebank
    tagset: Optional[str] = None  # tugatagger.tagsets name of the native tags
    urls: Tuple[str, ...] = ()
    every: int = 1  # keep every n-th sentence
    unavailable: str = ""  # why the data cannot be downloaded

    @property
    def treebank(self) -> str:
        return self.repo or self.name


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


class DataNotAvailable(Exception):
    pass


def load(ds: Dataset) -> List[Sentence]:
    if ds.unavailable:
        raise DataNotAvailable(ds.unavailable)
    if ds.reader:
        return ds.reader(ds)[:: ds.every]
    license_text = _fetch(ds, "LICENSE.txt").read_text(encoding="utf-8").lower()
    if ds.license_phrase not in license_text:
        raise ValueError(f"{ds.name}: LICENSE.txt does not match {ds.license}")
    _fetch(ds, "README.md")
    path = _fetch(ds, f"{ds.prefix}-{ds.split}.conllu")
    with open(path, encoding="utf-8") as handle:
        return parse_conllu(handle)


def _download(ds: Dataset, url: str) -> bytes:
    path = cache_dir() / "other" / ds.name / url.rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=300) as response:
            path.write_bytes(response.read())
    return path.read_bytes()


def _sentence(ds: Dataset, sent_id: str, pairs: List[Tuple[str, str]]) -> Sentence:
    """A sentence from (form, native tag) pairs, through the tagset converter."""
    from tugatagger.tagsets import to_ud

    tokens = []
    for form, tag in pairs:
        ud = to_ud(ds.tagset, tag, form)
        tokens.append((form, ud[0] if ud else None, ud[1] if ud else {}))
    return Sentence(sent_id, tokens, tuple(tag for _, tag in pairs))


def read_macmorpho(ds: Dataset) -> List[Sentence]:
    """NLTK mac_morpho.zip: one `word_TAG` per line, no sentence marks, so a sentence ends at . ? or !."""
    sentences, pairs = [], []
    with zipfile.ZipFile(io.BytesIO(_download(ds, ds.urls[0]))) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".txt")):
            for line in archive.read(name).decode("latin-1").splitlines():
                form, tag = line.rsplit("_", 1)
                pairs.append((form, tag))
                if form in (".", "?", "!") and tag == form:
                    sentences.append(_sentence(ds, f"{name[-12:-4]}-{len(sentences)}", pairs))
                    pairs = []
    return sentences


def read_tycho(ds: Dataset) -> List[Sentence]:
    """Tycho Brahe pos.zip: `word/TAG` tokens. Only the top-level files are read, because the zip repeats them in subfolders. ID and CODE tokens are locators, and PONFP ends a sentence."""
    sentences, pairs = [], []
    with zipfile.ZipFile(io.BytesIO(_download(ds, ds.urls[0]))) as archive:
        for name in sorted(n for n in archive.namelist() if "/" not in n and n.endswith("_pos.txt")):
            for line in archive.read(name).decode("utf-8", "replace").splitlines():
                for token in line.split():
                    form, _, tag = token.rpartition("/")
                    if not form or tag in ("ID", "CODE"):
                        continue
                    pairs.append((form.replace("@", ""), tag))
                    if tag == "PONFP":
                        sentences.append(_sentence(ds, f"{name[:5]}-{len(sentences)}", pairs))
                        pairs = []
    return sentences


_AD_LEAF = re.compile(r"^=*(?:[^:\s=]+:)?([a-z-]+)(?:\(.*\))?\t(.+)$")
_AD_ID = re.compile(r"^(C[FP]\d+-\d+)\s")


def read_floresta_ad(ds: Dataset) -> List[Sentence]:
    """Floresta AD trees: a leaf is `FUNCTION:tag('lemma' ...)<TAB>form`, a punctuation leaf is `=,`.

    A leaf whose form joins words with `_` or `=` is a multiword unit and gets no UPOS.
    """
    sentences, pairs, sent_id = [], [], ""
    for url in ds.urls:
        text = gzip.decompress(_download(ds, url)).decode("latin-1")
        for line in text.splitlines():
            if m := _AD_ID.match(line):
                sent_id = m.group(1)
            elif m := _AD_LEAF.match(line):
                tag, form = m.groups()
                pairs.append((form, "multiword" if re.search("[_=]", form) else tag))
            elif line.startswith("=") and "\t" not in line and not re.search(r"\w", line):
                pairs.append((line.lstrip("="), line.lstrip("=")))
            elif line == "</s>" and pairs:
                sentences.append(_sentence(ds, sent_id, pairs))
                pairs = []
    return sentences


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
    Dataset("floresta-bosque", "", "", "No license stated: free download, formal licensing needs the consent of the text owners, the PALAVRAS owner and the Floresta team",
            "", "pt-PT+pt-BR",
            "Linguateca page: CP is Público (Portugal) and CF is Folha (Brazil). Sent_id prefix CP or CF gives the variety",
            split="all (Bosque 8.0 has no split)", variety_of=_bosque_variety, reader=read_floresta_ad,
            tagset="visl_floresta",
            urls=("https://www.linguateca.pt/floresta/ficheiros/gz/Bosque_CP_8.0.ad.txt.gz",
                  "https://www.linguateca.pt/floresta/ficheiros/gz/Bosque_CF_8.0.ad.txt.gz")),
    Dataset("macmorpho", "", "", "Distributed with permission of NILC through the NLTK package. Commercial terms unverified",
            "", "pt-BR",
            "NLTK package and Hugging Face card: Brazilian Portuguese newspaper texts (Folha de S. Paulo, 1994)",
            split="every 10th sentence of the NLTK files (no split in the package)", reader=read_macmorpho,
            tagset="macmorpho", every=10,
            urls=("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/mac_morpho.zip",)),
    Dataset("tycho", "", "", "Academic and pedagogic use only, no commercial use, no redistribution (Tycho Brahe terms of use)",
            "", "historical, mixed",
            "Tycho Brahe catalog: authors born in Brazil, Portugal and Africa, 1380 to 1978",
            split="every 20th sentence of pos.zip (no split in the corpus)", reader=read_tycho,
            tagset="tycho", every=20,
            urls=("https://www.tycho.iel.unicamp.br/corpus/texts/pos.zip",)),
    *[Dataset(name, "", "", license, "", variety, evidence, unavailable=why)
      for name, license, variety, evidence, why in [
          ("cintil-definitions", "CC BY", "pt-PT", "PORTULAN CLARIN page: geographic coverage Portugal",
           "PORTULAN CLARIN download page. The format is not documented in the saved pages"),
          ("cintil-upos", "CC BY-NC-ND", "pt-PT", "PORTULAN CLARIN page: geographic coverage Portugal",
           "PORTULAN CLARIN access is not verified"),
          ("cintil-corpus", "ELRA end-user licence, academic non-commercial use", "pt-PT",
           "PORTULAN CLARIN page: geographic coverage Portugal",
           "Click-through licence page on PORTULAN CLARIN"),
          ("cetempublico", "Free to registered users, conditions in the Linguateca page", "pt-PT",
           "Linguateca page: European Portuguese, Público", "Registration form, no direct URL"),
          ("cetenfolha", "Registration form, licence text not read", "pt-BR",
           "Linguateca page: Folha de S. Paulo 1994", "Registration form, no direct URL"),
          ("cordial-sin", "CC BY-NC-ND", "pt-PT dialects",
           "PORTULAN CLARIN page: spoken dialectal European Portuguese", "PORTULAN CLARIN access is not verified"),
          ("c-oral-rom", "Academic non-commercial use", "pt-PT",
           "PORTULAN CLARIN page: geographic coverage Portugal", "Download location is hidden on the PORTULAN CLARIN page"),
          ("colonia", "Not verified", "historical, mixed",
           "Zampieri and Becker 2013: 52 Brazilian texts and 48 European texts", "The host corporavm.uni-koeln.de did not answer"),
      ]],
]}
