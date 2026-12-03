"""Gold sentences for the engine tests.

Each sentence is copied from the UD Portuguese PUD test file
(`pt_pud-ud-test.conllu`, as shipped with brill_postaggers training data).
Tokens and UPOS are verbatim; `sent_id` is the UD id. The sentences have no
multiword tokens and every engine returns one tag per gold token.
"""

GOLD = [
    ("n01087018", [
        ("Penso", "VERB"), ("que", "SCONJ"), ("é", "VERB"), ("por", "ADP"),
        ("isso", "PRON"), ("que", "SCONJ"), ("eles", "PRON"), ("se", "PRON"),
        ("imergiram", "VERB"), ("em", "ADP"), ("padrões", "NOUN"), ("e", "CCONJ"),
        ("cor", "NOUN"), (".", "PUNCT"),
    ]),
    ("n01105023", [
        ("Eu", "PRON"), ("também", "ADV"), ("penso", "VERB"), ("se", "SCONJ"),
        ("a", "DET"), ("Taça", "NOUN"), ("Davis", "PROPN"), ("desempenhou", "VERB"),
        ("algum", "DET"), ("papel", "NOUN"), (".", "PUNCT"),
    ]),
    ("n01003013", [
        ("Possivelmente", "ADV"), ("a", "DET"), ("indumentária", "NOUN"),
        ("aconselhada", "ADJ"), ("foi", "AUX"), ("muito", "ADV"), ("rígida", "ADJ"),
        (".", "PUNCT"),
    ]),
    ("n01027049", [
        ("Nem", "ADV"), ("todo", "ADJ"), ("mundo", "NOUN"), ("pode", "AUX"),
        ("superar", "VERB"), ("isso", "PRON"), (".", "PUNCT"),
    ]),
    ("n01050019", [
        ("As", "DET"), ("novas", "ADJ"), ("orientações", "NOUN"), ("de", "ADP"),
        ("valores", "NOUN"), ("de", "ADP"), ("ferro", "NOUN"), ("dizem", "VERB"),
        ("que", "SCONJ"), ("serão", "AUX"), ("necessários", "ADJ"), ("mais", "ADJ"),
        ("dadores", "NOUN"), (".", "PUNCT"),
    ]),
    ("n01068038", [
        ("A", "DET"), ("sua", "PRON"), ("habilidade", "NOUN"), ("para", "ADP"),
        ("obter", "VERB"), ("respostas", "NOUN"), ("para", "ADP"), ("os", "DET"),
        ("contribuintes", "NOUN"), ("trará", "VERB"), ("uma", "DET"),
        ("profunda", "ADJ"), ("saudade", "NOUN"), (".", "PUNCT"),
    ]),
    ("n01074011", [
        ("Eles", "PRON"), ("têm", "VERB"), ("uma", "DET"), ("hipótese", "NOUN"),
        ("de", "ADP"), ("redenção", "NOUN"), (",", "PUNCT"), ("vencendo", "VERB"),
        ("a", "DET"), ("Inglaterra", "PROPN"), (".", "PUNCT"),
    ]),
    ("n01087005", [
        ("É", "AUX"), ("justo", "ADJ"), ("dizer", "VERB"), ("que", "SCONJ"),
        ("Rocco", "PROPN"), ("Catalano", "PROPN"), ("trabalha", "VERB"),
        (",", "PUNCT"), ("vive", "VERB"), ("e", "CCONJ"), ("respira", "VERB"),
        ("retro", "NOUN"), (".", "PUNCT"),
    ]),
    ("n01095009", [
        ("Não", "ADV"), ("o", "PRON"), ("chamo", "VERB"), ("de", "ADP"),
        ("besta", "NOUN"), ("levemente", "ADV"), (".", "PUNCT"),
    ]),
    ("n01117014", [
        ("Em", "ADP"), ("teoria", "NOUN"), (",", "PUNCT"), ("se", "SCONJ"),
        ("for", "AUX"), ("bem", "ADV"), ("feito", "VERB"), (",", "PUNCT"),
        ("não", "ADV"), ("é", "AUX"), ("detectável", "ADJ"), (".", "PUNCT"),
    ]),
    ("n01120020", [
        ("Todos", "DET"), ("os", "DET"), ("médicos", "NOUN"), ("estavam", "AUX"),
        ("armados", "ADJ"), (",", "PUNCT"), ("exceto", "ADP"), ("eu", "PRON"),
        (".", "PUNCT"),
    ]),
    ("n01144041", [
        ("Eu", "PRON"), ("era", "AUX"), ("apenar", "ADV"), ("um", "DET"),
        ("rapaz", "NOUN"), ("com", "ADP"), ("sapatos", "NOUN"), ("lamacentos", "ADJ"),
        (".", "PUNCT"),
    ]),
    ("w01025087", [
        ("Danevirke", "PROPN"), ("permanece", "VERB"), ("propriedade", "NOUN"),
        ("alemã", "ADJ"), ("desde", "ADP"), ("então", "ADV"), (".", "PUNCT"),
    ]),
    ("w01071036", [
        ("A", "DET"), ("sua", "PRON"), ("importância", "NOUN"), ("reside", "VERB"),
        ("em", "ADP"), ("dois", "NUM"), ("fatos", "NOUN"), (".", "PUNCT"),
    ]),
    ("w01106021", [
        ("Com", "ADP"), ("o", "DET"), ("crescimento", "NOUN"), ("populacional", "ADJ"),
        (",", "PUNCT"), ("foram", "AUX"), ("criados", "VERB"), ("novos", "ADJ"),
        ("bairros", "NOUN"), ("indígenas", "ADJ"), (".", "PUNCT"),
    ]),
    ("w01116100", [
        ("Alguns", "DET"), ("estudiosos", "NOUN"), ("cristãos", "ADJ"),
        ("criticam", "VERB"), ("os", "DET"), ("ensinamentos", "NOUN"), ("de", "ADP"),
        ("Tolle", "PROPN"), (",", "PUNCT"), ("enquanto", "SCONJ"), ("outros", "NOUN"),
        ("os", "PRON"), ("elogiam", "VERB"), (".", "PUNCT"),
    ]),
    ("w01136029", [
        ("Valentino", "PROPN"), ("tentou", "VERB"), ("distanciar", "VERB"),
        ("a", "DET"), ("personagem", "NOUN"), ("de", "ADP"), ("um", "DET"),
        ("retrato", "NOUN"), ("estereotipado", "ADJ"), ("de", "ADP"), ("um", "DET"),
        ("homem", "NOUN"), ("árabe", "ADJ"), (".", "PUNCT"),
    ]),
    ("n02033063", [
        ("Kühn", "PROPN"), ("só", "ADV"), ("pode", "AUX"), ("sacudir", "VERB"),
        ("sua", "PRON"), ("cabeça", "NOUN"), (".", "PUNCT"),
    ]),
    ("n02043008", [
        ("E", "CCONJ"), ("agora", "ADV"), ("ele", "PRON"), ("também", "ADV"),
        ("é", "AUX"), ("campeão", "NOUN"), ("mundial", "ADJ"), (".", "PUNCT"),
    ]),
    ("n03008011", [
        ("ETA", "PROPN"), ("está", "AUX"), ("de", "ADP"), ("saída", "NOUN"),
        (",", "PUNCT"), ("o", "DET"), ("contigente", "NOUN"), ("Francês", "ADJ"),
        ("revelou", "VERB"), (".", "PUNCT"),
    ]),
]

# (sentence index, token index) -> tag the engine returns, for tokens it gets wrong.
WRONG = {
    "dummy": {
        (0, 0): "PROPN", (0, 2): "AUX", (0, 10): "VERB", (1, 1): "NOUN",
        (1, 2): "NOUN", (1, 3): "PRON", (1, 5): "PROPN", (1, 6): "VERB",
        (1, 8): "NOUN", (3, 0): "CCONJ", (3, 1): "NOUN", (3, 3): "VERB",
        (4, 1): "VERB", (4, 2): "VERB", (4, 4): "VERB", (4, 9): "VERB",
        (4, 10): "NOUN", (4, 11): "ADV", (4, 12): "VERB", (5, 1): "NOUN",
        (5, 5): "VERB", (5, 8): "VERB", (5, 11): "NOUN", (7, 1): "NOUN", (7, 5): "ADJ",
        (7, 6): "NOUN", (7, 8): "NOUN", (7, 10): "NOUN", (8, 1): "DET", (8, 2): "NOUN",
        (9, 1): "VERB", (9, 3): "PRON", (9, 4): "VERB", (9, 5): "NOUN", (9, 6): "NOUN",
        (10, 0): "PROPN", (10, 3): "VERB", (10, 6): "NOUN", (11, 1): "VERB",
        (11, 2): "VERB", (11, 7): "NOUN", (12, 1): "NOUN", (12, 3): "NOUN",
        (12, 4): "NOUN", (12, 5): "NOUN", (13, 1): "NOUN", (13, 3): "NOUN",
        (13, 5): "VERB", (14, 5): "VERB", (14, 6): "ADJ", (14, 7): "NOUN",
        (14, 9): "VERB", (15, 0): "PROPN", (15, 2): "NOUN", (15, 9): "NOUN",
        (15, 11): "DET", (16, 11): "VERB", (16, 12): "NOUN", (17, 1): "NOUN",
        (17, 2): "VERB", (17, 4): "NOUN", (18, 1): "NOUN", (18, 3): "NOUN",
        (19, 0): "NOUN",
    },
    "lexicon": {
        (0, 0): "NOUN", (0, 2): "AUX", (0, 10): "VERB", (1, 1): "NOUN", (1, 2): "NOUN",
        (1, 3): "PRON", (1, 6): "VERB", (1, 8): "NOUN", (3, 0): "CCONJ",
        (3, 1): "NOUN", (3, 3): "VERB", (4, 1): "VERB", (4, 2): "VERB", (4, 4): "VERB",
        (4, 9): "VERB", (4, 10): "NOUN", (4, 11): "ADV", (4, 12): "VERB",
        (5, 1): "NOUN", (5, 5): "VERB", (5, 8): "VERB", (5, 11): "NOUN",
        (6, 9): "NOUN", (7, 1): "NOUN", (7, 4): "NOUN", (7, 5): "ADJ", (7, 6): "NOUN",
        (7, 8): "NOUN", (7, 10): "NOUN", (8, 1): "DET", (8, 2): "NOUN", (9, 1): "VERB",
        (9, 3): "PRON", (9, 4): "VERB", (9, 5): "NOUN", (9, 6): "NOUN",
        (10, 0): "NOUN", (10, 3): "VERB", (10, 6): "NOUN", (11, 1): "VERB",
        (11, 2): "VERB", (11, 7): "NOUN", (12, 0): "NOUN", (12, 1): "NOUN",
        (12, 3): "NOUN", (12, 4): "NOUN", (12, 5): "NOUN", (13, 1): "NOUN",
        (13, 3): "NOUN", (13, 5): "VERB", (14, 5): "VERB", (14, 6): "ADJ",
        (14, 7): "NOUN", (14, 9): "VERB", (15, 0): "NOUN", (15, 2): "NOUN",
        (15, 7): "NOUN", (15, 9): "NOUN", (15, 11): "DET", (16, 0): "NOUN",
        (16, 11): "VERB", (16, 12): "NOUN", (17, 0): "NOUN", (17, 1): "NOUN",
        (17, 2): "VERB", (17, 4): "NOUN", (18, 1): "NOUN", (18, 3): "NOUN",
        (19, 0): "NOUN",
    },
    "brill": {
        (0, 2): "AUX", (0, 4): "NOUN", (0, 5): "PRON", (0, 7): "SCONJ",
        (1, 5): "PROPN", (2, 1): "ADP", (2, 3): "VERB", (2, 6): "NOUN", (3, 1): "DET",
        (3, 3): "VERB", (4, 11): "ADV", (5, 1): "DET", (5, 3): "SCONJ", (6, 1): "AUX",
        (7, 5): "ADJ", (9, 3): "PRON", (10, 4): "VERB", (11, 2): "VERB",
        (12, 0): "NOUN", (12, 5): "NOUN", (13, 1): "DET", (14, 9): "NOUN",
        (15, 2): "NOUN", (15, 9): "ADV", (15, 10): "DET", (16, 0): "NOUN",
        (16, 8): "VERB", (17, 0): "NOUN", (17, 2): "VERB", (17, 4): "DET",
        (19, 1): "VERB", (19, 6): "ADV",
    },
    "rules": {
        (0, 0): "NOUN", (0, 1): "PRON", (0, 2): "AUX", (1, 2): "NOUN", (1, 3): "PRON",
        (1, 5): "PROPN", (3, 0): "CCONJ", (3, 1): "DET", (4, 1): "NOUN", (4, 10): "NOUN",
        (4, 11): "ADV", (5, 11): "NOUN", (6, 1): "AUX", (7, 1): "NOUN", (7, 6): "NOUN",
        (7, 8): "NOUN", (7, 10): "NOUN", (8, 1): "DET", (8, 2): "NOUN", (9, 1): "VERB",
        (9, 3): "PRON", (9, 4): "VERB", (9, 6): "NOUN", (10, 6): "NOUN", (11, 2): "VERB",
        (11, 7): "NOUN", (12, 0): "NOUN", (12, 1): "NOUN", (12, 3): "NOUN", (13, 3): "NOUN",
        (14, 6): "ADJ", (14, 7): "NOUN", (14, 9): "NOUN", (15, 2): "NOUN", (15, 9): "NOUN",
        (15, 10): "DET", (15, 11): "DET", (15, 12): "NOUN", (16, 0): "NOUN", (16, 12): "NOUN",
        (17, 0): "NOUN", (19, 0): "NOUN", (19, 7): "PROPN",
    },
}
