"""Write space/fixture.json: Python tokens, syntactic words, window-v1 ids, WordPiece chunks and model tags.

    .venv/bin/python space/make_fixture.py

`space/test_parity.mjs` checks the JavaScript port against the file, and tests/test_space_fixture.py checks
that the file matches the Python code. The tags need the `onnx` extra and a download of the models. The tags of the `PYTHON_MODELS` need `tugamorph`
without `tugalex`, as in the Pyodide runtime of the page.
"""
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from tugatagger.features import window_v1, wordpiece_v1
from tugatagger.onnx_engine import OnnxTagger
from tugatagger.span import split_words, tokenize
from tugatagger.version import VERSION_STR
from tugatagger.wordpiece import WordPieceTokenizer

SPACE = Path(__file__).parent
REPO = "TigreGotico/tugatagger-models"
WINDOW_MODEL = "linearsvc-window-v1-clean-2e16-int16"
BERT_MODEL = "bertimbau-base-ud-int8"
# Models whose features need tugamorph: the page runs them with Pyodide (space/pytagger.py).
PYTHON_MODELS = ["linearsvc-morph-v1-clean-2e16-int16", "bilstm-morph-v1-clean-int8",
                 "nupyml-hashed-linear-morph-v1-clean-int8", "nupyml-perceptron-morph-v1-clean-int8",
                 "nupyml-hmm-morph-v1-clean-int8", "nupyml-memm-morph-v1-clean-int8"]
WINDOW_DIM = 65536
MAX_POSITIONS = 256

SENTENCES = [
    "O gato dorme no sofá da sala.",
    "Vi-o ontem no mercado.",
    "Dei-lho com muito gosto.",
    "Far-se-á o possível para ajudar.",
    "Ele quer fazê-lo hoje e dá-lo amanhã.",
    "Pô-lo-ei na mesa.",
    "A manga está madura, mas ele não quer manga.",
    "Eu vou ao banco levantar dinheiro e depois sento-me no banco do jardim.",
    "Os alunos do 3.º ano visitaram a fábrica da Renault em Lisboa.",
    "O Dr. Silva chegou às 10h30 com o Sr. Costa.",
    "A empresa Aerospatiale S.A. vendeu 1.234,56 unidades.",
    "Visite https://www.exemplo.pt/pagina?x=1, por favor.",
    "Escreva para info@exemplo.com.pt antes de sexta-feira.",
    "Ele disse: «Não sei!», e saiu...",
    "Será que ela vem?! Não sei.",
    "COMIGO NÃO, CONTIGO TAMBÉM NÃO.",
    "Nunca me disseram nada daquilo.",
    "Pelo menos, nesta altura do ano, ninguém sai de casa.",
    "O pessoal está a fazer o almoço para os convidados.",
    "Ó pá, não me digas que perdeste o autocarro!",
    "Fui ao supermercado comprar pão, leite e ovos.",
    "A Maria e o João foram ao cinema ver um filme de terror.",
    "O rapaz comeu a sandes e bebeu o sumo de laranja.",
    "Estou a ver o comboio a chegar à estação.",
    "Vou-te contar uma história muito antiga.",
    "Eles disseram-nos que não havia bilhetes.",
    "Isto custa 25€ e aquilo custa 3,50 euros.",
    "Em 2024, a população era de 10.343.066 habitantes.",
    "Ele nasceu em São Paulo e mora no Rio de Janeiro.",
    "A gente vai pegar o ônibus às oito da manhã.",
    "Cadê o meu celular? Deixei aqui em cima da mesa.",
    "Você viu o jogo ontem? Foi muito legal!",
    "O time ganhou de dois a zero no estádio do Maracanã.",
    "Me dá um copo d'água, por favor.",
    "Ela está falando com o chefe pelo telefone.",
    "Eu moro no Brasil há dez anos e adoro a comida baiana.",
    "Para mim, isso não faz sentido nenhum.",
    "Os guarda-chuvas e os arranha-céus são úteis.",
    "O co-autor do livro, o Prof. Dr. J. Pereira, esteve lá.",
    "Choveu tanto que a ponte caiu.",
    "Ninguém sabia onde ele estava; talvez tivesse partido.",
    "«Sim», respondeu ela, «mas só depois do jantar».",
    "A água do rio é fria — mesmo no verão.",
    "Naquele café servem um bom café.",
    "Comprei-lhes uns livros, mas esqueci-me deles.",
    "Ça ne marche pas: 日本語 e emoji 🔥 no texto.",
    "Isso é a_b e x_y, não é?",
    "O número 2² é quatro.",
    "A ÉPOCA começou. Éramos poucos.",
    "Ele é o melhor do mundo, o que ninguém pode negar.",
    "Etc. e tal, vs. o resto.",
    "Ficou em 1º lugar e na 2ª vez em 16h, às 22h27.",
    "Adorei o jogo #Benfica @amigo :) mas perdi 5 US$ e R$ 20.",
    "Pagou c/ cartão (...) e saiu; a) primeiro, b) segundo.",
    "Ele é ex-ministro, pós-graduado e vice-presidente.",
    "Foi-se embora sem dizer \"adeus\" — que pena!",
]


def tokens_of(sentence):
    return [m.group() for m in tokenize(sentence)]


def static_part(sentence):
    """The entries that depend on the Python code only."""
    tokens = tokens_of(sentence)
    words = [w for t in tokens for w in split_words(t)]
    return {"text": sentence, "tokens": tokens, "words": words,
            "window_ids": window_v1(words, WINDOW_DIM).tolist() if words else []}


def wordpiece_part(entry, tokenizer):
    chunks = wordpiece_v1(entry["words"], tokenizer, MAX_POSITIONS)
    return [{"input_ids": c["input_ids"].tolist(), "first": c["first"].tolist()} for c in chunks]


def load_tokenizer(revision):
    path = hf_hub_download(REPO, f"{BERT_MODEL}/tokenizer.json", revision=revision)
    return WordPieceTokenizer.from_file(path)


def build(revision):
    tokenizer = load_tokenizer(revision)
    window = OnnxTagger.load(f"{REPO}/{WINDOW_MODEL}", revision)
    bert = OnnxTagger.load(f"{REPO}/{BERT_MODEL}", revision)
    python = {m: OnnxTagger.load(f"{REPO}/{m}", revision) for m in PYTHON_MODELS}
    sentences = []
    for text in SENTENCES:
        entry = static_part(text)
        entry["wordpiece"] = wordpiece_part(entry, tokenizer)
        entry["window_tags"] = window.tag(text)
        entry["bert_tags"] = bert.tag(text)
        entry["python_tags"] = {m: [tag for _, tag in tagger.tag(text)] for m, tagger in python.items()}
        sentences.append(entry)
    return {"tugatagger": VERSION_STR, "revision": revision, "window_model": WINDOW_MODEL,
            "bert_model": BERT_MODEL, "python_models": PYTHON_MODELS, "window_dim": WINDOW_DIM, "max_positions": MAX_POSITIONS,
            "sentences": sentences}


if __name__ == "__main__":
    revision = json.loads((SPACE / "version.json").read_text())["models_revision"]
    data = build(revision)
    (SPACE / "fixture.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(data['sentences'])} sentences, {sum(len(s['words']) for s in data['sentences'])} words", file=sys.stderr)
