"""Span offsets and the rules engine on hand cases from the UD conventions."""
import dataclasses
import sys

import pytest

from tugatagger import Span, TugaTagger

SENTENCES = [
    "O gato preto pulou o muro.",
    "Eu como pão.",
    "Eu jogo à bola.",
    "O jogo acabou.",
    "Ela deu-me o livro.",
    "Ninguém dá-lo-ia assim.",
    "Fá-lo-ia, se pudesse.",
    "Foram ao mercado pelo caminho mais longo.",
    "  Espaços   duplos  e\ttabs\ne quebras de linha.  ",
    "Disse: \"Não sei!\" e saiu.",
    "«Aspas francesas» também contam.",
    "Custou 3,50 euros e pesava 1.200 gramas.",
    "Em 2020, o PIB subiu 2,5%.",
    "O guarda-chuva está no guarda-roupa.",
    "Vi o ex-presidente na rua.",
    "A água d'Ouro é fresca.",
    "Olá!",
    "",
    "   ",
    "Lisboa, Porto e Coimbra são cidades.",
    "Ele disse que não vem; eu disse que sim.",
    "Quando chegar, liga-me (por favor).",
    "Comprou maçãs, laranjas, pêras e uvas.",
    "O Sr. Silva mora na Av. da Liberdade.",
    "Há muito tempo que não o vejo.",
    "Ainda não percebeu porquê.",
    "A União Europeia aprovou o orçamento.",
    "Nós não sabemos o que fazer.",
    "Pensa-se que o tempo vai mudar...",
    "Ao chegar a casa, ligou à mãe.",
    "As crianças brincavam no jardim.",
    "Ninguém sabe onde ele está - nem eu.",
    "Cantou-lhe uma canção de embalar.",
    "O café é bom, mas o chá é melhor!",
    "Preciso de 10 minutos e de 2 horas.",
    "Ele mora em São Paulo desde 1999.",
    "Escreveu-o ontem à noite.",
    "Tu falas demasiado depressa.",
    "Vendem-se casas e apartamentos novos.",
    "O que é que ele disse?",
    "Não me digas!",
    "Dar-te-ei o que quiseres.",
    "A cidade foi fundada em 1143.",
    "Isto não é um teste, é a vida real.",
    "Os alunos entregaram os trabalhos à professora.",
    "Pôs a chave no bolso e foi-se embora.",
    "Já comeste? Eu ainda não.",
    "Havia tantas flores no campo...",
    "Ça va? Não, isto é português.",
    "Tudo bem, obrigado.",
]


def test_fifty_sentences():
    assert len(SENTENCES) == 50


@pytest.mark.parametrize("text", SENTENCES)
def test_offsets_slice_the_input(text):
    spans = TugaTagger(engine="rules").analyze(text)
    for span in spans:
        assert text[span.start:span.end] == span.text
        assert span.text == span.text.strip() and span.text != ""
    assert [s.start for s in spans] == sorted(s.start for s in spans)
    assert "".join(text[a.end:b.start] for a, b in zip(spans, spans[1:])).strip() == ""
    assert "".join(s.text for s in spans) == "".join(text.split())


def test_span_is_frozen():
    span = TugaTagger(engine="rules").analyze("casa")[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        span.upos = "VERB"


def upos(text, engine="rules"):
    return [(s.text, s.upos) for s in TugaTagger(engine=engine).analyze(text)]


def test_punctuation_is_split_from_words():
    assert upos("Olá, mundo!") == [("Olá", "NOUN"), (",", "PUNCT"), ("mundo", "NOUN"), ("!", "PUNCT")]


def test_como_after_a_pronoun_keeps_its_closed_reading():
    # pt_pud tags "como" SCONJ or ADP after "ele", never VERB.
    assert upos("Eu como pão")[1] == ("como", "SCONJ")
    assert upos("em ele como produto")[2] == ("como", "SCONJ")


def test_voce_is_a_pronoun():
    assert upos("Você fala")[0] == ("Você", "PRON")
    assert upos("em vocês")[1] == ("vocês", "PRON")


@pytest.mark.parametrize("text,index,word", [
    ("Eu falo", 1, "falo"), ("Ele fala", 1, "fala"), ("Você fala", 1, "fala"),
    ("Eu jogo à bola", 1, "jogo"),
])
def test_word_after_a_subject_pronoun_is_a_verb(text, index, word):
    pytest.importorskip("tugamorph")
    assert upos(text)[index] == (word, "VERB")


def test_determiner_a_before_a_noun_that_reads_as_an_infinitive():
    pytest.importorskip("tugamorph")
    span = TugaTagger(engine="rules").analyze("A mulher viu")[:2]
    assert [(s.text, s.upos) for s in span] == [("A", "DET"), ("mulher", "NOUN")]
    assert "tense_mood" not in span[1].features and span[1].lemma is None


def test_a_before_an_infinitive_inside_a_sentence_is_a_preposition():
    pytest.importorskip("tugamorph")
    assert upos("Ele começou a chorar")[2:] == [("a", "ADP"), ("chorar", "VERB")]


def test_homograph_after_pronoun_and_adverb_is_a_verb():
    pytest.importorskip("tugalex")
    assert upos("Eu jogo à bola") == [("Eu", "PRON"), ("jogo", "VERB"), ("à", "ADP"), ("bola", "NOUN")]
    assert upos("Eu não jogo")[2] == ("jogo", "VERB")


def test_homograph_after_a_determiner_is_a_noun():
    pytest.importorskip("tugalex")
    assert upos("o jogo acabou")[:2] == [("o", "DET"), ("jogo", "NOUN")]
    assert upos("o pelo do gato")[1] == ("pelo", "NOUN")


def test_como_before_a_verb_stays_a_conjunction():
    pytest.importorskip("tugamorph")
    assert upos("Eu como disse")[1] == ("como", "SCONJ")


def test_contraction_is_one_adp_span():
    assert upos("pelo caminho")[0] == ("pelo", "ADP")
    assert upos("Vou ao mercado")[1] == ("ao", "ADP")


def test_enclitic_form_is_one_verb_span_with_the_clitic_in_features():
    pytest.importorskip("tugamorph")
    span = TugaTagger(engine="rules").analyze("dá-lo")[0]
    assert (span.text, span.start, span.end, span.upos) == ("dá-lo", 0, 5, "VERB")
    assert span.features["clitics"] == ["lo"]
    assert span.source == "morph"


def test_clitic_form_has_lemma_and_mesoclitic_is_one_span():
    pytest.importorskip("tugamorph")
    deu = TugaTagger(engine="rules").analyze("deu-me")[0]
    assert (deu.upos, deu.lemma, deu.features["clitics"]) == ("VERB", "dar", ["me"])
    fa = TugaTagger(engine="rules").analyze("fá-lo-ia")
    assert len(fa) == 1 and fa[0].upos == "VERB" and fa[0].features["clitics"] == ["lo"]


def test_source_names_the_evidence():
    pytest.importorskip("tugalex")
    pytest.importorskip("tugamorph")
    got = {s.text: s.source for s in TugaTagger(engine="rules").analyze("Eu jogo em Lisboa e cantavam felicidade")}
    assert got["Eu"] == "closed"
    assert got["jogo"] == "context"
    assert got["Lisboa"] == "context"
    assert got["cantavam"] == "morph"
    assert got["felicidade"] == "suffix"


def test_tag_reads_analyze():
    tagger = TugaTagger(engine="rules")
    text = "Eu como pão, e ele dá-lo."
    assert tagger.tag(text) == [(s.text, s.upos) for s in tagger.analyze(text)]


def test_span_type():
    assert isinstance(TugaTagger(engine="rules").analyze("casa")[0], Span)


def test_bare_install_offsets_and_closed_tags():
    text = "Eu vou ao mar, de novo."
    spans = TugaTagger(engine="rules").analyze(text)
    assert [(s.text, s.start, s.end, s.upos) for s in spans] == [
        ("Eu", 0, 2, "PRON"), ("vou", 3, 6, spans[1].upos), ("ao", 7, 9, "ADP"),
        ("mar", 10, 13, spans[3].upos), (",", 13, 14, "PUNCT"), ("de", 15, 17, "ADP"),
        ("novo", 18, 22, spans[6].upos), (".", 22, 23, "PUNCT"),
    ]


def test_ambiguous_words_need_no_tugalex_lexicon(monkeypatch):
    monkeypatch.setitem(sys.modules, "tugalex", None)
    tagger = TugaTagger(engine="rules")
    assert tagger._lexicon is None
    assert [(s.text, s.upos) for s in tagger.analyze("Eu jogo à bola")] == [
        ("Eu", "PRON"), ("jogo", "VERB"), ("à", "ADP"), ("bola", "NOUN")]


def test_tag_surface_gives_each_token_the_tag_of_its_first_word():
    from tugatagger.span import tag_surface

    seen = []

    def tag_words(words):
        seen.append(words)
        return [f"T{i}" for i in range(len(words))]

    assert tag_surface(["Vi-o", "do", "muro", "dei-lho"], tag_words) == [
        ("Vi-o", "T0"), ("do", "T2"), ("muro", "T4"), ("dei-lho", "T5")]
    assert seen == [["Vi", "o", "de", "o", "muro", "dei", "lhe", "o"]]
    assert tag_surface([], lambda words: []) == []
