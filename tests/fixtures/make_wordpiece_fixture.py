"""Write `wordpiece_bosque.json`: word -> ids from the `tokenizers` package, for the BERTimbau Bosque tokenizer.

Needs `tokenizers` (install it in a scratch venv; the package itself does not use it):

    python tests/fixtures/make_wordpiece_fixture.py path/to/tokenizer.json [path/to/UD_dir ...]

`tokenizer.json` is in the folder `bertimbau-base-ud-bosque` of the Hugging Face repo
TigreGotico/tugatagger-models. The fixture holds HARD_CASES plus a seeded sample of the word forms in the
given UD directories (the `.conllu` files). `tests/test_wordpiece_encoder.py` checks the pure-Python encoder against it.
"""
import glob
import json
import os
import random
import sys

from tokenizers import Tokenizer

HARD_CASES = [
    "casa", "Casa", "CASA", "ação", "coração", "Ação", "ç", "Ç", "ª", "º", "1ª", "2º", "nº", "São", "são", "à", "às",
    "pão-de-ló", "viu-o", "dá-lo-ei", "d'água", "O'Neil", "e-mail", "http://example.com/a?b=c&d=1", "www.tigre.pt",
    "R$", "R$10,50", "#tag", "@user", "50%", "3.14", "1,000.5", "2024", "123abc", "abc123", "...", "?!", "!!!", "(a)",
    "«x»", "“x”", "—", "–", "a/b", "a_b", "a+b=c", "x^2", "~", "`", "|", "<>", "€", "£", "©", "™", "°",
    "😀", "ab😀cd", "👍🏽", "🇵🇹", "日本語", "ab日本cd", "한국어", "中", "𠀀", "​", "a​b", "­", "so­ft",
    "\u0000", "a\u0000b", "�", "x�y", "\x01", "a\x07b", "\x7f", "\x85", "a\x85b", "\t", "a\tb", "a\nb", "a\rb",
    "a\x0bb", "a\x0cb", "a b", "a b", "a　b", "a b", "a b", "́", "é", "café",
    "Å", "Å", "ı", "İ", "ß", "ǅ", "", "\U0010ffff", "͸", "\U000e0001", "[CLS]", "[SEP]", "[UNK]", "[PAD]",
    "[MASK]", "a[UNK]b", "[UNK][UNK]", "[cls]", "[", "]", "", " ", "   ", "a" * 99, "a" * 100, "a" * 101, "á" * 100,
    "á" * 101, "ab" * 60, "pneumoultramicroscopicossilicovulcanoconiótico", "Supercalifragilisticexpialidocious" * 4,
    "abcdefghijklmnopqrstuvwxyz", "ÀÉÎÕÜ", "àéîõü", "ΑΒΓ", "αβγ", "Привет", "مرحبا", "שלום", "हिन्दी", "ก", "ｱｲｳ", "Ａ", "ﬁ",
]


def ud_forms(directories):
    forms = set()
    for directory in directories:
        for path in glob.glob(os.path.join(directory, "*.conllu")):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip() and not line.startswith("#"):
                        forms.add(line.split("\t")[1])
    return forms


def reference(path):
    tokenizer = Tokenizer.from_file(path)
    return tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer


def main():
    tokenizer_json, directories = sys.argv[1], sys.argv[2:]
    tokenizer = reference(tokenizer_json)
    forms = sorted(ud_forms(directories))
    words = list(dict.fromkeys(HARD_CASES + random.Random(0).sample(forms, min(300, len(forms)))))
    ids = [e.ids for e in tokenizer.encode_batch(words, add_special_tokens=False)]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wordpiece_bosque.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"tokenizer": os.path.basename(os.path.dirname(os.path.abspath(tokenizer_json))),
                   "pairs": [[w, i] for w, i in zip(words, ids)]}, f, ensure_ascii=True, indent=0)
    print(f"{len(words)} words written to {out}")


if __name__ == "__main__":
    main()
