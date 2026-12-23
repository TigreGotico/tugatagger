"""Label sentences with UPOS through the Anthropic Message Batches API.

    python -m train.label_batch gold    --model claude-opus-5-5 --out out/label/gold-opus [--sentences 400]
    python -m train.label_batch submit  --model claude-opus-5-5 --out out/label/bifonia --input train.jsonl test.jsonl
    python -m train.label_batch collect --out out/label/gold-opus
    python -m train.label_batch check   --input benchmarks/results/label-batch-gold.json

`export` writes each input file again with the labels: `python -m train.label_batch export --out DIR --input FILE...`.
`gold` sends UD test sentences, so `collect` scores the labels against the gold tags and writes the
scores and the tags to `gold.json`. `check` reads such a file and scores its tags again.
`submit` sends the `sentence` field of each JSON line. A line with the fields `word`, `sense`
and `pos` (a bifonia row: the sentence was written to use that word in that sense) also sends
them, as a note on the line. `collect` waits for the batches, writes `labels.jsonl` (one row
for each sentence: tokens, one tag for each token, and `flag` when the model reports that the
sentence does not use the word as the note says) and prints the token usage. A surface token of several syntactic words gets the tags of its
words joined by `+` (`do` is `ADP+DET`, `tornou-se` is `VERB+PRON`).

`gold`, `submit` and `collect` need the `anthropic` package and a key in ANTHROPIC_API_KEY.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from benchmarks.datasets import DATASETS, UD_RELEASE, _fetch
from tugatagger.span import tokenize

UPOS = ("ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT",
        "SCONJ", "SYM", "VERB", "X")
GOLD_SETS = ("bosque", "gsd", "pud", "porttinari")
PER_REQUEST = 25
PER_BATCH = 5000  # requests

SYSTEM = """You are an expert annotator of Portuguese for Universal Dependencies (UD). You tag each token of each sentence with its universal part-of-speech tag (UPOS), as the UD Portuguese treebanks (Bosque, GSD, PUD, Porttinari) do. European and Brazilian Portuguese both occur.

The tags: ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X.

Conventions of the Portuguese treebanks:
- AUX is a closed class: ser and estar as copula ("é bonito", "está em casa") and before a participle or a gerund ("foi visto", "está chovendo"); ter and haver before a participle ("tinha feito", "havia dito"); ir before an infinitive ("vai chover"). The same verbs as full verbs are VERB ("tenho um carro", "vou a Lisboa", "há pão"). Every other verb before an infinitive or a gerund is VERB, never AUX: poder, dever, querer, costumar, conseguir, começar, continuar, ficar, andar, vir, passar, acabar, deixar, "ter que", "ter de" ("pode chover": VERB VERB; "tem que sair": VERB SCONJ VERB).
- A participle in a compound tense or a passive is VERB ("tinha fechado", "foi fechada"). A participle that only describes a noun, like an adjective, is ADJ ("porta fechada", "homem cansado").
- DET: articles, and demonstratives, possessives, indefinites and quantifiers that come with a noun ("este livro", "meu carro", "todos os dias", "alguns alunos"). The same words alone, in place of a noun phrase, are PRON ("este é meu", "todos sabem"). Personal, relative, interrogative and clitic pronouns are PRON.
- "que": SCONJ when it introduces a complement clause, PRON as a relative or interrogative pronoun, DET before a noun ("que livro?"), ADV in exclamations of degree ("que lindo!"), CCONJ in comparatives ("mais do que").
- "se": PRON as a clitic (reflexive, passive, impersonal), SCONJ for "if" and "whether".
- "como", "quando", "onde": ADV as interrogative or relative adverbs; "como" and "quando" are SCONJ when they introduce an adverbial clause ("quando chegou, saí"); "como" is ADP before a noun phrase in the sense "as" ("como professor").
- "a": DET (article), ADP (preposition) or PRON (clitic "a vi"). "o", "os", "as" the same. "o", "a", "os", "as" right before the relative "que" or before "de" stand for a noun phrase and are PRON, never DET ("o que ele disse": PRON PRON PRON VERB; "os de casa": PRON ADP NOUN).
- A preposition is ADP also before an infinitive ("para fazer", "sem saber", "de pensar") and before "que" ("a notícia de que": ADP SCONJ). Possessives before a noun are DET ("sua casa").
- NUM: cardinal numbers, in digits or words. Ordinals are ADJ. "um", "uma" are DET as articles and NUM when they count.
- PROPN: names of people, places, organizations, institutions, events and works. Each content word of a name with several words is PROPN, and a preposition, article or conjunction inside it keeps its own tag ("Rio de Janeiro": PROPN ADP PROPN; "Polícia Civil": PROPN PROPN; "Ministério da Saúde": PROPN ADP+DET PROPN; "Conselho Regional de Corretores de Imóveis": PROPN PROPN ADP PROPN ADP PROPN; "Star Wars": PROPN PROPN). A common noun that stands alone is NOUN also with a capital letter ("o Estado", "a Presidência", "o Governo"). Titles before a name are NOUN ("Sr. Silva", "presidente Lula", "Dr. Bacamarte"). Months and weekdays are NOUN ("outubro", "sexta-feira"). Initials and acronyms of organizations are PROPN ("IBM", "ONU").
- ADV: "não", "também", "já", "muito" before an adjective or a verb. "muito" before a noun is DET.
- CCONJ: e, ou, mas, nem, porém. SCONJ: porque, embora, se, que, enquanto, conforme.
- INTJ: interjections. SYM: symbols such as %, $, +, =. X: foreign words that are not names, and fragments. PUNCT: punctuation.
- Tag each word by its use in this sentence, never by its most frequent use. A word that can be a noun or a verb form ("jogo", "acordo", "começo", "gosto", "colher", "sede", "força") needs the reading that the syntax of the sentence gives it.

One token of the text can hold several syntactic words. Give the tags of its words in order, joined by "+":
- a contraction of a preposition and a determiner, pronoun or adverb: "do", "na", "pelos", "ao", "à", "dele", "nisso", "daqui", "num", "duma", "àquele": ADP+DET, ADP+PRON or ADP+ADV. "do que" in comparatives: "do" is ADP+PRON.
- a verb with enclitic or mesoclitic pronouns: "tornou-se" is VERB+PRON, "dá-mo" is VERB+PRON+PRON, "dir-se-ia" is VERB+PRON, "fê-lo" is VERB+PRON; an auxiliary with a clitic is AUX+PRON.
- contracted clitic pairs: "lho", "mo", "to" are PRON+PRON.
Every other token gets exactly one tag. A hyphenated compound ("guarda-chuva", "anti-incendiário", "segunda-feira") is one word with one tag.

Input: one sentence per line, as a line number, a tab, and the tokens separated by one space. The tokens are already split: never merge, split, change, add or drop a token.
A line can end with a tab and a note, "word=W | sense=S | pos=P". The sentence was written on purpose to use the word W with the meaning S (an English gloss) and the part of speech P. W is a homograph, so use the note to choose its reading, and let that reading guide the tags of the words around it. P is a coarse label: give W the UD tag of that reading (a copula or auxiliary form is AUX, not VERB). The note is not a token of the sentence. If the sentence clearly uses W with another part of speech than the note says, tag W as the sentence uses it and put " !" at the end of the output line, after the last token.
Output: for each input line, one line with the same line number, a tab, and each token of the line, copied exactly, followed by "/" and its tag (or its joined tag), separated by one space, in the order of the tokens. Example: input "7<tab>Eu gosto do jogo ." gives "7<tab>Eu/PRON gosto/VERB do/ADP+DET jogo/NOUN ./PUNCT". Output nothing else: no headings, no notes, no code fences."""


def chunks(items: list, size: int) -> Iterable[list]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


def surface_gold(name: str) -> List[Tuple[List[str], List[str]]]:
    """Surface tokens of a UD test file, a multiword token with the joined tags of its words."""
    ds = DATASETS[name]
    out, tokens, tags, end = [], [], [], 0
    for line in _fetch(ds, f"{ds.prefix}-{ds.split}.conllu").read_text(encoding="utf-8").splitlines() + [""]:
        cols = line.split("\t")
        if not line:
            if tokens:
                out.append((tokens, tags))
            tokens, tags, end = [], [], 0
        elif line.startswith("#") or "." in cols[0]:
            continue
        elif "-" in cols[0]:
            end = int(cols[0].split("-")[1])
            tokens.append(cols[1])
            tags.append("")
        elif int(cols[0]) <= end:
            tags[-1] = f"{tags[-1]}+{cols[3]}" if tags[-1] else cols[3]
        else:
            tokens.append(cols[1])
            tags.append(cols[3])
    return [(t, g) for t, g in out if not any(" " in token for token in t)]


def gold_sample(count: int) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """The tokens and the gold tags of `count` UD test sentences, the same number from each of GOLD_SETS."""
    sentences, gold = {}, {}
    each = count // len(GOLD_SETS)
    for name in GOLD_SETS:
        rows = surface_gold(name)
        for index, (tokens, tags) in enumerate(rows[::max(1, len(rows) // each)][:each]):
            sentences[f"{name}:{index}"], gold[f"{name}:{index}"] = tokens, tags
    return sentences, gold


def build_requests(model: str, effort: str, sentences: Dict[str, List[str]], notes: Dict[str, str]
                   ) -> Tuple[List[dict], Dict[str, List[str]]]:
    """The requests, and for each request id the sentence keys of its lines, in order."""
    requests, lines = [], {}
    for part in chunks(sorted(sentences), PER_REQUEST):
        text = "\n".join(f"{n}\t{' '.join(sentences[key])}" + (f"\t{notes[key]}" if key in notes else "")
                         for n, key in enumerate(part, 1))
        custom_id = hashlib.sha1(text.encode("utf-8")).hexdigest()[:32]
        lines[custom_id] = part
        requests.append({
            "custom_id": custom_id,
            "params": {
                "model": model, "max_tokens": 16000, "output_config": {"effort": effort},
                "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                "messages": [{"role": "user", "content": text}]}})
    return requests, lines


def parse_reply(text: str, keys: List[str], sentences: Dict[str, List[str]]) -> Dict[str, Tuple[List[str], bool]]:
    """Tags and flag of the lines whose number is known, whose tokens equal the input and whose tags are valid."""
    out = {}
    for line in text.splitlines():
        number, _, tags = line.partition("\t")
        key = keys[int(number) - 1] if number.isdigit() and 0 < int(number) <= len(keys) else None
        pairs = tags.split()
        flag = pairs[-1:] == ["!"]
        pairs = [pair.rpartition("/") for pair in (pairs[:-1] if flag else pairs)]
        tags = [tag for _, _, tag in pairs]
        if key and key not in out and [token for token, _, _ in pairs] == sentences[key] and all(
                part in UPOS for tag in tags for part in tag.split("+")):
            out[key] = (tags, flag)
    return out


def submit(client, out: Path, model: str, effort: str, sentences: Dict[str, List[str]], gold=None, notes=None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    requests, lines = build_requests(model, effort, sentences, notes or {})
    batches = [client.messages.batches.create(requests=part).id for part in chunks(requests, PER_BATCH)]
    (out / "sentences.json").write_text(json.dumps(sentences, ensure_ascii=False), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({"model": model, "effort": effort, "batches": batches, "gold": gold,
                                              "notes": notes, "lines": lines},
                                             ensure_ascii=False), encoding="utf-8")
    print(f"sentences {len(sentences)}, with a note {len(notes or {})}, requests {len(requests)}, "
          f"batches {len(batches)}: {' '.join(batches)}")


def collect(client, out: Path, poll: int) -> None:
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    sentences = json.loads((out / "sentences.json").read_text(encoding="utf-8"))
    labels, usage, results = {}, {}, {"succeeded": 0}
    raw = open(out / "raw.jsonl", "w", encoding="utf-8")
    for batch_id in run["batches"]:
        while client.messages.batches.retrieve(batch_id).processing_status != "ended":
            time.sleep(poll)
        for result in client.messages.batches.results(batch_id):
            kind = result.result.type
            results[kind] = results.get(kind, 0) + 1
            if kind != "succeeded":
                continue
            message = result.result.message
            for field in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
                usage[field] = usage.get(field, 0) + (getattr(message.usage, field) or 0)
            if message.stop_reason != "end_turn":
                results[message.stop_reason] = results.get(message.stop_reason, 0) + 1
                continue
            text = "".join(b.text for b in message.content if b.type == "text")
            raw.write(json.dumps({"custom_id": result.custom_id, "text": text}, ensure_ascii=False) + "\n")
            labels.update(parse_reply(text, run["lines"][result.custom_id], sentences))
    raw.close()
    with open(out / "labels.jsonl", "w", encoding="utf-8") as handle:
        for key in sorted(labels):
            row = {"id": key, "tokens": sentences[key], "upos": labels[key][0]}
            if labels[key][1]:
                row["flag"] = True
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"sentences in {len(sentences)}, labelled {len(labels)}, not labelled {len(sentences) - len(labels)}, "
          f"flagged {sum(flag for _, flag in labels.values())}")
    print("requests:", results)
    print("usage:", usage)
    if run["gold"]:
        tags = {key: tags for key, (tags, _) in labels.items()}
        result = {"model": run["model"], "batches": run["batches"], "ud_release": UD_RELEASE,
                  "sentences": len(sentences), "labelled": len(tags), "usage": usage, **score(tags, run["gold"]),
                  "tags": {key: " ".join(tags[key]) for key in run["gold"] if key in tags}}
        (out / "gold.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def check(path: Path) -> None:
    """Score the tags of a `gold.json` file again and compare the scores with those of the file."""
    result = json.loads(path.read_text(encoding="utf-8"))
    assert result["ud_release"] == UD_RELEASE, (result["ud_release"], UD_RELEASE)
    gold = gold_sample(result["sentences"])[1]
    scores = score({key: tags.split() for key, tags in result["tags"].items()}, gold)
    assert scores == {key: result[key] for key in scores}, path
    print(f"{path}: the scores match its tags")


def score(labels: Dict[str, List[str]], gold: Dict[str, List[str]]) -> dict:
    """The share of surface tokens whose tag is the gold tag, in all and for each treebank, and the differences."""
    by_set: Dict[str, List[int]] = {}
    wrong: Dict[str, int] = {}
    for key in gold:
        if key not in labels:
            continue
        assert len(labels[key]) == len(gold[key]), key
        right = by_set.setdefault(key.split(":")[0], [0, 0])
        right[0] += sum(a == b for a, b in zip(labels[key], gold[key]))
        right[1] += len(gold[key])
        for a, b in zip(labels[key], gold[key]):
            if a != b:
                wrong[f"gold {b} label {a}"] = wrong.get(f"gold {b} label {a}", 0) + 1

    def share(right, total):
        return {"tokens": total, "correct": right, "accuracy": round(100 * right / total, 2)}

    result = {"all": share(*(sum(v[i] for v in by_set.values()) for i in (0, 1))),
              "treebanks": {name: share(*v) for name, v in by_set.items()},
              "differences": dict(sorted(wrong.items(), key=lambda kv: (-kv[1], kv[0])))}
    for name, row in [*result["treebanks"].items(), ("all", result["all"])]:
        print(f"{name}\ttokens {row['tokens']}\tsurface UPOS accuracy {row['accuracy']:.2f}")
    print("most frequent differences:", list(result["differences"].items())[:25])
    return result


def export(out: Path, inputs: List[Path]) -> None:
    """Each input file again as `<out>/<name>`, each row with `tokens`, `upos` and `flag`."""
    labels = {}
    for line in open(out / "labels.jsonl", encoding="utf-8"):
        row = json.loads(line)
        labels[row["id"]] = row
    for path in inputs:
        rows_in = rows_out = 0
        with open(out / path.name, "w", encoding="utf-8") as handle:
            for line in open(path, encoding="utf-8"):
                row = json.loads(line)
                rows_in += 1
                label = labels.get(hashlib.sha1(row["sentence"].encode("utf-8")).hexdigest()[:12])
                if label is None:
                    continue
                rows_out += 1
                row.update(tokens=label["tokens"], upos=label["upos"], flag=label.get("flag", False))
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{path.name}: rows in {rows_in}, rows out {rows_out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("gold", "submit", "collect", "check", "export"))
    parser.add_argument("--out", type=Path, help="the folder of the run")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="low", choices=("low", "medium", "high"))
    parser.add_argument("--input", nargs="+", type=Path, help="submit, export: JSON lines files with a `sentence` field; check: a gold.json file")
    parser.add_argument("--sentences", type=int, default=400, help="gold: sentences in all, spread over the treebanks")
    parser.add_argument("--limit", type=int, help="submit: only the first N sentences")
    parser.add_argument("--every", type=int, default=1, help="submit: every n-th sentence")
    parser.add_argument("--blind", action="store_true", help="submit: send no note of word, sense and pos")
    parser.add_argument("--poll", type=int, default=60, help="collect: seconds between two status reads")
    args = parser.parse_args()
    if args.command == "export":
        return export(args.out, args.input)
    if args.command == "check":
        return check(args.input[0])
    import anthropic

    client = anthropic.Anthropic()
    if args.command == "collect":
        collect(client, args.out, args.poll)
    elif args.command == "gold":
        sentences, gold = gold_sample(args.sentences)
        submit(client, args.out, args.model, args.effort, sentences, gold)
    else:
        rows = {}
        for path in args.input:
            for line in open(path, encoding="utf-8"):
                row = json.loads(line)
                rows.setdefault(row["sentence"], row)
        sentences, notes = {}, {}
        for text in sorted(rows)[:: args.every][: args.limit]:
            key = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
            sentences[key] = [m.group() for m in tokenize(text)]
            if not args.blind and "word" in rows[text]:
                notes[key] = " | ".join(f"{field}={rows[text][field]}" for field in ("word", "sense", "pos"))
        submit(client, args.out, args.model, args.effort, sentences, notes=notes)


if __name__ == "__main__":
    main()
