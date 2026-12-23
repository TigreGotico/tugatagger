"""Gold loaders. Each dataset is one `Dataset` entry; `load()` returns its sentences.

Universal Dependencies treebanks are downloaded on demand from the pinned release tag
into the cache directory (`TUGATAGGER_BENCH_CACHE`, default `~/.cache/tugatagger/bench`)
and are never committed.

A corpus behind a registration or a click-through licence is never downloaded. Its reader
takes the directory from `TUGATAGGER_BENCH_<NAME>_DIR`, and the dataset is "data not
available" while that variable is unset.
"""
import functools
import gzip
import html
import io
import json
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
    homograph: int = -1  # index of the homograph in `tokens` (bifonia sets), -1 when the row has none
    pos: str = ""  # the UPOS of the homograph by the dataset; `A|B` accepts both
    group: Tuple[str, str] = ("", "")  # (word, sense) of a bifonia row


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
    unavailable: str = ""  # why the data cannot be read and no reader exists
    access: str = ""  # how to get data that the benchmark does not download
    gap: str = ""  # what the saved documentation of the format or the tagset lacks
    documented: bool = True  # False: the layout or the tagset is not documented, so a reader is unverified or missing

    @property
    def treebank(self) -> str:
        return self.repo or self.name

    @property
    def env_var(self) -> str:
        return f"TUGATAGGER_BENCH_{self.name.upper().replace('-', '_')}_DIR"

    def data_dir(self) -> Optional[Path]:
        value = os.environ.get(self.env_var)
        return Path(value) if value else None

    def missing(self) -> str:
        """Why the data cannot be read now, or "" when it can."""
        if self.unavailable:
            return self.unavailable
        if self.access and not self.data_dir():
            return f"Set {self.env_var} to the directory of the corpus. Access: {self.access}"
        return ""

    @property
    def status(self) -> str:
        if not self.documented:
            return "reader unverified" if self.reader else "format undocumented"
        return "reader ready, data not available" if self.access else "scored"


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
    gold holds the syntactic words ("de", "o"), never the surface contraction. CINTIL marks the
    pieces of a multiword token: a final "_" on a contraction head ("de_" + "o"), a final "#" on
    a verb before a clitic ("encontrá#" + "-la"), and a hyphen before the clitic. The marks are
    removed, so the words are those of the other treebanks ("de", "encontrá", "la").
    """
    sentences, sent_id, tokens, range_end = [], "", [], 0
    for line in lines:
        line = line.rstrip("\n")
        if line.startswith("# sent_id"):
            sent_id = line.split("=", 1)[1].strip()
        elif line.startswith("#"):
            continue
        elif not line:
            if tokens:
                sentences.append(Sentence(sent_id, tokens))
            sent_id, tokens, range_end = "", [], 0
        else:
            cols = line.split("\t")
            if "-" in cols[0] and cols[0].replace("-", "").isdigit():
                range_end = int(cols[0].split("-")[1])
            if not cols[0].isdigit():
                continue
            form = cols[1]
            if int(cols[0]) <= range_end and len(form) > 1:
                form = form.removesuffix("_").removesuffix("#").removeprefix("-")
            feats = {} if cols[5] == "_" else dict(f.split("=", 1) for f in cols[5].split("|"))
            tokens.append((form, cols[3], feats))
    if tokens:
        sentences.append(Sentence(sent_id, tokens))
    return sentences


@dataclass(frozen=True)
class SurfaceSentence:
    text: str  # the "# text" line
    tokens: List[Tuple[str, str]]  # surface token, UPOS; a multiword token has the UPOS of its first word


def parse_conllu_surface(lines) -> List[SurfaceSentence]:
    """Parse CoNLL-U into the raw text and its surface tokens, multiword tokens kept whole."""
    sentences, text, tokens, range_end = [], "", [], 0
    for line in lines:
        line = line.rstrip("\n")
        if line.startswith("# text ="):
            text = line.split("=", 1)[1].strip()
        elif line.startswith("#"):
            continue
        elif not line:
            if tokens and text:
                sentences.append(SurfaceSentence(text, tokens))
            text, tokens, range_end = "", [], 0
        else:
            cols = line.split("\t")
            if "-" in cols[0] and cols[0].replace("-", "").isdigit():
                range_end = int(cols[0].split("-")[1])
                tokens.append((cols[1], ""))
            elif cols[0].isdigit():
                if int(cols[0]) <= range_end:
                    if tokens[-1][1] == "":
                        tokens[-1] = (tokens[-1][0], cols[3])
                else:
                    tokens.append((cols[1], cols[3]))
    if tokens and text:
        sentences.append(SurfaceSentence(text, tokens))
    return sentences


class DataNotAvailable(Exception):
    pass


def load(ds: Dataset) -> List[Sentence]:
    if ds.missing():
        raise DataNotAvailable(ds.missing())
    if ds.reader:
        return ds.reader(ds)[:: ds.every]
    license_text = _fetch(ds, "LICENSE.txt").read_text(encoding="utf-8").lower()
    if ds.license_phrase not in license_text:
        raise ValueError(f"{ds.name}: LICENSE.txt does not match {ds.license}")
    _fetch(ds, "README.md")
    path = _fetch(ds, f"{ds.prefix}-{ds.split}.conllu")
    with open(path, encoding="utf-8") as handle:
        return parse_conllu(handle)


def load_surface(ds: Dataset) -> List[SurfaceSentence]:
    """The test split of a UD treebank as raw text with surface tokens; [] for a corpus with a reader."""
    if ds.reader or ds.missing():
        return []
    with open(_fetch(ds, f"{ds.prefix}-{ds.split}.conllu"), encoding="utf-8") as handle:
        return parse_conllu_surface(handle)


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


def _files(ds: Dataset, *patterns: str) -> List[Path]:
    root = ds.data_dir()
    return sorted({p for pattern in patterns for p in root.rglob(pattern) if p.is_file()})


_TOK = re.compile(r"<tok\b([^>]*)>([^<]*)</tok>")
_CTAG = re.compile(r'\bctag="([^"]*)"')
_SENT_XML = re.compile(r'<s id="([^"]*)"[^>]*>(.*?)</s>', re.S)
_UPOS = frozenset("ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split())


_NO_WORD = re.compile(r"\W+$")


_NO_GOLD = re.compile(r"_+$|.*#-CL-")


def _cintil_pair(form: str, tag: str) -> Tuple[str, str]:
    """The cleaned word and its tag. A separator line ("_") and a mesoclisis form ("tê#-CL-ia") get the tag "_", which has no UPOS."""
    return _cintil_word(form), "_" if _NO_GOLD.match(form) else tag


def _cintil_word(form: str) -> str:
    """Remove the CINTIL marks from a token.

    A multiword token has "de_" + "o" and "encontrá#" + "-la". A punctuation token has `*` for a
    missing space before it or after it (`,*`, a leading `*` or backslash and `*`).
    """
    if form.startswith("\\*"):
        return form[2:].removesuffix("*") or "*"
    if "#-CL-" in form:
        return form.replace("#-CL-", "")
    if _NO_WORD.match(form):
        return form.removeprefix("*").removesuffix("*") or form
    if len(form) > 1:
        form = form.removesuffix("_").removesuffix("#")
        if form[0] == "-" and form[1:2].isalpha():
            form = form[1:]
    return form


def read_cintil_definitions(ds: Dataset) -> List[Sentence]:
    """LX-Definitions XML (LT4ELAna DTD): `<s id=..>` holds `<tok base= ctag= msd=>form</tok>`, and `markedTerm` elements wrap some of them."""
    sentences = []
    for path in _files(ds, "*.xml"):
        for sid, body in _SENT_XML.findall(path.read_text(encoding="utf-8")):
            pairs = [_cintil_pair(html.unescape(form), _CTAG.search(attrs).group(1)) for attrs, form in _TOK.findall(body)]
            if pairs:
                sentences.append(_sentence(ds, f"{path.stem}-{sid}", pairs))
    return sentences


_COL_SENT = re.compile(r'<s\b[^>]*?\bid="(\d+)"')


def read_cintil_corpus(ds: Dataset) -> List[Sentence]:
    """CINTIL `.col` files (Latin-1): `<s id=..>` ... `</s>` around lines of token, lemma, `POS#inflection`, entity tag.

    The tag NONL marks a speaker label or a pause, and its tokens are dropped.
    """
    sentences, pairs, sid = [], [], None
    for path in _files(ds, "*.col"):
        part = re.search("SPOKEN|WRITTEN", path.name).group().lower()
        for line in path.read_text(encoding="latin-1").split("\n"):
            line = line.rstrip("\r")
            if "\t" in line:
                cols = line.split("\t")
                tag = cols[2].split("#")[0] if len(cols) > 2 else ""
                if sid is None or tag == "NONL":
                    continue
                pairs.append(_cintil_pair(cols[0], tag))
            elif m := _COL_SENT.search(line):
                sid = m.group(1)
            elif "</s>" in line:
                if pairs:
                    sentences.append(_sentence(ds, f"{part}-{sid}", pairs))
                sid, pairs = None, []
    return sentences


def read_cintil_upos(ds: Dataset) -> List[Sentence]:
    """`cintil-upos-contracted.tsv`: token TAB UPOS, a blank line ends a sentence.

    A contraction is one token with the tags of its words ("ao	ADP+DET"). The gold keeps the tag of the
    first word, as the surface score of the UD treebanks does. A tag that is not a UPOS has no UPOS.
    """
    sentences, tokens, tags = [], [], []
    for path in _files(ds, "cintil-upos-contracted.tsv"):
        for line in path.read_text(encoding="utf-8").split("\n") + [""]:
            if line:
                form, tag = line.split("\t")
                upos = tag.split("+")[0]
                tokens.append((_cintil_word(form), upos if upos in _UPOS and not _NO_GOLD.match(form) else None, {}))
                tags.append(tag)
            elif tokens:
                sentences.append(Sentence(f"cintil-upos-{len(sentences)}", tokens, tuple(tags)))
                tokens, tags = [], []
    return sentences


def read_palavras(ds: Dataset) -> List[Sentence]:
    """AC/DC vertical text: `<s>` and `</s>` lines and one token per line, tab-separated word, lemma, pos (CWB attribute order)."""
    sentences, pairs = [], []
    for path in _files(ds, "*.vrt", "*.txt"):
        for line in path.read_text(encoding="latin-1").splitlines():
            if line.startswith("</s>"):
                if pairs:
                    sentences.append(_sentence(ds, f"{path.stem}-{len(sentences)}", pairs))
                pairs = []
            elif not line.startswith("<"):
                cols = line.split("\t")
                if len(cols) >= 3:
                    pairs.append((cols[0], cols[2]))
    return sentences


def read_colonia(ds: Dataset) -> List[Sentence]:
    """TreeTagger output: tab-separated token, tag, lemma. A SENT tag ends a sentence."""
    sentences, pairs = [], []
    for path in _files(ds, "*.txt"):
        for line in path.read_text(encoding="utf-8").splitlines():
            cols = line.split("\t")
            if len(cols) >= 2 and not line.startswith("<"):
                pairs.append((cols[0], cols[1]))
                if cols[1] == "SENT":
                    sentences.append(_sentence(ds, f"{path.stem}-{len(sentences)}", pairs))
                    pairs = []
    return sentences


def read_cordial_sin(ds: Dataset) -> List[Sentence]:
    """annotation_corpus.txt: tab-separated location, token, POS, lemma, phonetic form. A final stop or a blank line (end of an excerpt) ends a sentence."""
    sentences, pairs = [], []
    with zipfile.ZipFile(io.BytesIO(_download(ds, ds.urls[0]))) as archive:
        lines = archive.read("annotation_corpus.txt").decode("utf-8").split("\n")
    for line in lines:
        cols = line.split("\t")
        if len(cols) >= 3 and cols[1]:
            pairs.append((cols[1], cols[2]))
        if pairs and (len(cols) < 3 or (cols[2] == "." and cols[1] in (".", "?", "!", "…"))):
            sentences.append(_sentence(ds, f"{cols[0] or 'end'}-{len(sentences)}", pairs))
            pairs = []
    return sentences


BIFONIA = "https://huggingface.co/datasets/TigreGotico/{repo}/resolve/{revision}/upos/{file}"
BIFONIA_FILES = {"bifonia-synth": ("bifonia-pt-homographs", "c7dd294c6f6f26645044844df3173e9d812f9f8b", ("train", "test")),
                 "bifonia-wild": ("bifonia-pt-homographs-wild", "4ce2b845620a707fe3c6ffd540d431e0ea2f455e", ("test",)),
                 "bifonia-gold": ("bifonia-pt-homographs-gold", "21704900bec6d8426a2a819a3e84638acbc43274", ("gold",))}


def bifonia_urls(name: str) -> Tuple[str, ...]:
    repo, revision, files = BIFONIA_FILES[name]
    return tuple(BIFONIA.format(repo=repo, revision=revision, file=f"{f}.jsonl") for f in files)


@functools.lru_cache(maxsize=None)
def _uncontract() -> Dict[str, Tuple[str, str]]:
    """Surface contraction -> its two syntactic words: the inverse of `train.data.CONTRACTIONS`."""
    from train.data import CONTRACTIONS

    return {surface: pair for pair, surface in CONTRACTIONS.items()}


def bifonia_words(token: str, joined: str) -> List[Tuple[str, Optional[str]]]:
    """The syntactic words of one surface token with a joined tag (`do`, `ADP+DET` -> `de` ADP, `o` DET).

    A token that the contraction table cannot split into one word for each tag (a verb with a clitic) stays whole with no UPOS.
    """
    tags = joined.split("+")
    if len(tags) == 1:
        return [(token, joined)]
    pair = _uncontract().get(token.lower())
    if pair is None or len(pair) != len(tags):
        return [(token, None)]
    words = list(pair)
    if token.isupper():
        words = [w.upper() for w in words]
    elif token[0].isupper():
        words[0] = words[0].capitalize()
    return list(zip(words, tags))


def bifonia_rows(ds: Dataset) -> List[Sentence]:
    """Every row of the files of the set, in file order. `sent_id` is `<file>-<line>`."""
    out = []
    for url in ds.urls:
        stem = url.rsplit("/", 1)[1].removesuffix(".jsonl")
        for n, line in enumerate(_download(ds, url).decode("utf-8").splitlines()):
            row = json.loads(line)
            tokens, home = [], -1
            for token, joined in zip(row["tokens"], row["upos"]):
                if home < 0 and token.lower() == row["word"].lower():
                    home = len(tokens)
                tokens += [(form, upos, {}) for form, upos in bifonia_words(token, joined)]
            out.append(Sentence(f"{stem}-{n}", tokens, homograph=home, pos=row["pos"], group=(row["word"], row["sense"])))
    return out


def read_bifonia(ds: Dataset) -> List[Sentence]:
    """The test part of the split rule of `train.data.bifonia_split`: the benchmark scores it."""
    from train.data import bifonia_sentences

    return bifonia_sentences(ds)["test"]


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
    Dataset("cordial-sin", "", "", "CC BY-NC-ND 4.0 (stated in the XML of the corpus). Evaluate only, never redistribute",
            "", "pt-PT dialects",
            "CORDIAL-SIN is the Syntax-oriented Corpus of Portuguese Dialects: spoken dialectal European Portuguese from 42 locations",
            split="every 10th sentence of annotation_corpus.txt (no split in the corpus)", reader=read_cordial_sin,
            tagset="cordial_sin", every=10,
            urls=("http://teitok.clul.ul.pt/synapse/PDF/annotation_corpus.zip",)),
    Dataset("bifonia-synth", "", "", "Apache-2.0 (dataset card). The sentences are machine-written, the tags are by Claude Opus 5.5",
            "", "pt-PT",
            "Dataset card: labelled European-Portuguese (pt-PT) sentences, written by coding-agent CLIs",
            split="test file; dev is every 10th row of each (word, sense) group of the train file", reader=read_bifonia,
            urls=bifonia_urls("bifonia-synth")),
    Dataset("bifonia-wild", "", "", "CC BY-SA 4.0 (dataset card). The tags are by Claude Opus 5.5",
            "", "pt-PT+pt-BR",
            "Dataset card: real sentences from Portuguese Wikipedia and CommonCrawl, mixed European and Brazilian Portuguese",
            split="about 20 % of each (word, sense) group by sentence hash (no split in the corpus)", reader=read_bifonia,
            urls=bifonia_urls("bifonia-wild")),
    Dataset("bifonia-gold", "", "", "Mixed-source research benchmark (dataset card): Wikipedia CC BY-SA 3.0, OpenSubtitles through OPUS, web excerpts. The tags are by Claude Opus 5.5",
            "", "pt-PT+pt-BR",
            "Dataset card: a sense-balanced real-text set of European-Portuguese sentences. Some Wikipedia sentences have Brazilian spellings (equipe, gol)",
            split="about 20 % of each (word, sense) group by sentence hash (no split in the corpus)", reader=read_bifonia,
            urls=bifonia_urls("bifonia-gold")),
    *[Dataset(name, "", "", license, "", variety, evidence, reader=reader, tagset=tagset, access=access, gap=gap,
              documented=documented, split="all" if every == 1 else f"one sentence in {every} (no split in the corpus)", every=every, unavailable=gap if reader is None else "")
      for name, license, variety, evidence, reader, tagset, access, gap, documented, every in [
          ("cintil-definitions", "CC BY 3.0", "pt-PT", "PORTULAN CLARIN page: geographic coverage Portugal",
           read_cintil_definitions, "cintil",
           "PORTULAN CLARIN, CC BY click-through licence, no account: https://portulanclarin.net/repository/download/2f2a00e4b92f11e1a404080027e73ea2eccd095ad8b0407989b2adb143ab6095/ . The variable names the folder of LX-Definitions (the XML files sit below `resource/`)",
           "The ctag set is the CINTIL set of the concordancer tables. No standalone tagset document is saved. The tags PP (492 tokens) and EADR (8) and the separator token `_` (7,828) have no UPOS", True, 3),
          ("cintil-upos", "CC BY-NC-ND", "pt-PT", "PORTULAN CLARIN page: geographic coverage Portugal",
           read_cintil_upos, "",
           "PORTULAN CLARIN, CC BY-NC-ND click-through licence, no account: https://portulanclarin.net/repository/download/3aeee0ba7d2511ec93d302420a87011b71d1cce08e0e4689a3ce96b6fda67312/ . The variable names the folder that holds `cintil-upos-contracted.tsv`",
           "Contracted file only. A contraction has the tag of its first word. Tag INT (124 tokens) and 12 mesoclisis forms have no UPOS", True, 10),
          ("cintil-corpus", "ELRA end-user licence, academic non-commercial use", "pt-PT",
           "PORTULAN CLARIN page: geographic coverage Portugal",
           read_cintil_corpus, "cintil",
           "PORTULAN CLARIN, ELRA end-user click-through licence, no account: https://portulanclarin.net/repository/download/fe32ebf2485511e2a2aa782bcb074135aa0fdcd287ac45e7b67de9c36d8d2890/ . The variable names the folder that holds the two `.col` files (`archive/`)",
           "Tags that the CINTIL table does not cover (FRAG, PL, EL, EMP, Simp, Pimp, NP, UNIT and others) have no UPOS. Mesoclisis forms and the separator token `_` have no UPOS. Tokens of tag NONL are dropped", True, 10),
          ("cetempublico", "Free to registered users, research use only (Leia-me)", "pt-PT",
           "Linguateca page: European Portuguese, Público", read_palavras, "acdc_palavras",
           "Registration form at https://www.linguateca.pt/cetempublico/informacoes.html. The plain text has no POS: the reader needs the PALAVRAS vertical (AC/DC) version",
           "No raw vertical sample is saved: the column order word, lemma, pos follows the CWB attribute list of the AC/DC page", False, 1),
          ("cetenfolha", "Free text by FTP, licence text not found", "pt-BR",
           "Linguateca page: Folha de S. Paulo 1994", read_palavras, "acdc_palavras",
           "FTP at cetempublico.linguateca.pt with the credentials on the CETENFolha page of Linguateca. The plain text has no POS: the reader needs a PALAVRAS vertical version",
           "No annotated vertical documentation for CETENFolha is saved: the layout of CETEMPúblico is assumed", False, 1),
          ("c-oral-rom", "Academic non-commercial use", "pt-PT",
           "PORTULAN CLARIN page: geographic coverage Portugal", None, "",
           "PORTULAN CLARIN, click-through licence, no account (C-ORAL-ROM_EXM): https://portulanclarin.net/repository/download/362a2020cf5711e1a404080027e73ea28eaaf998e9aa47739841451ea4e16f51/",
           "No sample lines or file names, and no tagset document (Mendes, Amaro and Nascimento 2004 is not saved)", False, 1),
          ("colonia", "Not verified", "historical, mixed",
           "Zampieri and Becker 2013: 52 Brazilian texts and 48 European texts", read_colonia, "colonia",
           "The host corporavm.uni-koeln.de did not answer. The AC/DC copy at https://www.linguateca.pt/acesso/corpus.php?corpus=COLONIA is PALAVRAS-tagged, not TreeTagger",
           "No file samples or host: three columns token, tag, lemma follow the paper. One file layout is assumed", False, 1),
      ]],
]}
