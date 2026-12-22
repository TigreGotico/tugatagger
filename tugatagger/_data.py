import json
from pathlib import Path

try:
    from tugamorph import AnalysisConfig, PortugueseMorphAnalyzer, SuffixCategory
except ImportError:
    HAS_TUGAMORPH = False
    _SUFFIX_CAT_TO_POS = {}
else:
    HAS_TUGAMORPH = True
    _SUFFIX_CAT_TO_POS = {
        SuffixCategory.NOUN_ABSTRACT: "NOUN",
        SuffixCategory.NOUN_ACTION: "NOUN",
        SuffixCategory.NOUN_AGENT: "NOUN",
        SuffixCategory.NOUN_PLACE: "NOUN",
        SuffixCategory.COLLECTIVE: "NOUN",
        SuffixCategory.DIMINUTIVE: "NOUN",
        SuffixCategory.AUGMENTATIVE: "NOUN",
        SuffixCategory.PEJORATIVE: "NOUN",
        SuffixCategory.ADJECTIVE: "ADJ",
        SuffixCategory.ADVERB: "ADV",
        SuffixCategory.SCIENTIFIC: "NOUN",
        SuffixCategory.GENTILICO: "ADJ",
    }

_morph = None


def _get_morph():
    global _morph
    if _morph is None:
        _morph = PortugueseMorphAnalyzer(config=AnalysisConfig())
    return _morph


_TENSE_MOOD_TO_POS = {
    "pres_ind": "VERB",
    "pret_perf": "VERB",
    "pret_imperf": "VERB",
    "imperf": "VERB",
    "fut_ind": "VERB",
    "conditional": "VERB",
    "subj_pres": "VERB",
    "subj_imperf": "VERB",
    "subj_fut": "VERB",
    "imperative": "VERB",
    "gerund": "VERB",
    "participle": "VERB",
    "inf_pessoal": "VERB",
    "none": "VERB",
}


# Closed-class function words. A homograph gets one tag: UD pt_pud tags "se" PRON
# 95 times and SCONJ 23 times; "nos" is PRON (em+os is a contraction).
_CLOSED = {
    "o": "DET", "a": "DET", "os": "DET", "as": "DET",
    "um": "DET", "uma": "DET", "uns": "DET", "umas": "DET",
    "de": "ADP", "do": "ADP", "da": "ADP", "dos": "ADP", "das": "ADP",
    "em": "ADP", "no": "ADP", "na": "ADP", "nas": "ADP",
    "por": "ADP", "pelo": "ADP", "pela": "ADP", "pelos": "ADP", "pelas": "ADP",
    "para": "ADP", "com": "ADP", "sem": "ADP", "sob": "ADP", "sobre": "ADP",
    "entre": "ADP", "até": "ADP", "após": "ADP", "ante": "ADP",
    "e": "CCONJ", "mas": "CCONJ", "ou": "CCONJ", "nem": "CCONJ", "porém": "CCONJ",
    "que": "SCONJ", "porque": "SCONJ", "embora": "SCONJ",
    "quando": "SCONJ", "como": "SCONJ",
    "eu": "PRON", "tu": "PRON", "ele": "PRON", "ela": "PRON",
    "nós": "PRON", "vós": "PRON", "eles": "PRON", "elas": "PRON",
    "me": "PRON", "te": "PRON", "se": "PRON", "lhe": "PRON",
    "nos": "PRON", "vos": "PRON", "lhes": "PRON",
    "isso": "PRON", "isto": "PRON", "aquilo": "PRON",
    "este": "PRON", "essa": "PRON", "esse": "PRON", "aquele": "PRON", "aquela": "PRON",
    "é": "AUX", "foi": "AUX", "são": "AUX", "eram": "AUX",
    "está": "AUX", "estar": "AUX", "ser": "AUX",
    "ter": "AUX", "tem": "AUX", "tinha": "AUX", "tido": "AUX",
    "haver": "AUX", "há": "AUX",
    "não": "ADV", "sim": "ADV", "muito": "ADV", "mais": "ADV",
    "já": "ADV", "ainda": "ADV", "sempre": "ADV", "nunca": "ADV",
    "aqui": "ADV", "aí": "ADV", "ali": "ADV", "lá": "ADV",
    "hoje": "ADV", "ontem": "ADV", "amanhã": "ADV",
}

# Fallback suffix table, used when tugamorph is absent. First match wins.
_SUFFIX_RULES = [
    ("mente", "ADV"),
    ("ando", "VERB"), ("endo", "VERB"), ("indo", "VERB"),
    ("aram", "VERB"), ("eram", "VERB"), ("iram", "VERB"),
    ("avam", "VERB"), ("iam", "VERB"),
    ("ava", "VERB"), ("ria", "VERB"),
    ("ção", "NOUN"), ("são", "NOUN"), ("dade", "NOUN"),
    ("dor", "NOUN"), ("ismo", "NOUN"), ("ista", "NOUN"),
    ("oso", "ADJ"), ("osa", "ADJ"), ("vel", "ADJ"), ("al", "ADJ"),
    ("ar", "VERB"), ("er", "VERB"), ("ir", "VERB"),
]


# Contractions of a preposition with an article, pronoun or demonstrative. UD
# splits each into ADP + DET (or PRON); a span covers the written word, so it
# gets the tag of its first part, ADP.
_CONTRACTIONS = frozenset(
    "ao aos à às dum duma duns dumas num numa nuns numas "
    "dele dela deles delas nele nela neles nelas "
    "disso disto daquilo nisso nisto naquilo "
    "deste desta destes destas desse dessa desses dessas "
    "neste nesta nestes nestas nesse nessa nesses nessas "
    "daquele daquela daqueles daquelas naquele naquela naqueles naquelas "
    "pelo pela pelos pelas".split()
)

_SUBJECT_PRONOUNS = frozenset(
    "eu tu ele ela nós vós eles elas você vocês".split()
)

# Enclitic and mesoclitic pronoun forms that follow a hyphen.
_ENCLITICS = frozenset(
    "me te se o a os as lo la los las lhe lhes nos vos no na nas lho lha lhos lhas".split()
)

# Closed-class words that can also be a verb form: "para".
_CLOSED_VERB_ALT = frozenset({"para"})

# Closed-class words that only the "rules" engine knows: forms of ser and estar
# (copula, AUX in UD), modals, numerals, possessives, quantifiers and common
# adverbs and prepositions. Tags follow the UD Portuguese PUD treebank.
_RULES_EXTRA = {
    **dict.fromkeys(
        "sou és somos era éramos eram fui foste fomos foram fosse fossem seja sejam "
        "será serão seria seriam sendo sido estou estamos estão estava estavam esteve "
        "estiveram estaria estarão estejam estando "
        "pode podem podia podiam poderia poderiam puder possa possam deve devem devia deviam "
        "têm tinham teria teriam tiveram teve".split(),
        "AUX"),
    **dict.fromkeys(
        "dois duas três quatro cinco seis sete oito nove dez onze doze treze quinze "
        "vinte trinta quarenta cinquenta cem cento mil milhão milhões bilhão bilhões".split(),
        "NUM"),
    **dict.fromkeys(
        "meu minha meus minhas teu tua teus tuas seu sua seus suas "
        "nosso nossa nossos nossas".split(), "PRON"),
    **dict.fromkeys("você vocês".split(), "PRON"),
    **dict.fromkeys(
        "algum alguma alguns algumas nenhum nenhuma nenhuns nenhumas cada qualquer "
        "todo toda todos todas vários várias outro outra outros outras muitos muitas poucos "
        "poucas".split(), "DET"),
    **dict.fromkeys(
        "também onde bem apenas depois antes mal talvez agora então assim menos tão "
        "quase logo cedo longe perto somente só".split(), "ADV"),
    **dict.fromkeys("durante contra desde perante mediante".split(), "ADP"),
    **dict.fromkeys("tudo nada quem quais qual".split(), "PRON"),
}


def _load_ambiguous_pos() -> dict:
    """word -> UPOS values the word can take, in order of preference."""
    path = Path(__file__).parent / "data" / "ambiguous_pos.json"
    with open(path, encoding="utf-8") as f:
        return {word: row["upos"] for word, row in json.load(f).items()}


AMBIGUOUS_POS = _load_ambiguous_pos()
