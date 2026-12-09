"""Label sentences with UPOS through the Anthropic Message Batches API.

    python -m train.label_batch gold    --model claude-opus-5-5 --out out/label/gold-opus [--sentences 400]
    python -m train.label_batch submit  --model claude-opus-5-5 --out out/label/bifonia --input train.jsonl test.jsonl
    python -m train.label_batch collect --out out/label/gold-opus

`gold` sends UD test sentences, so `collect` scores the labels against the gold tags.
`submit` sends the `sentence` field of each JSON line. `collect` waits for the batches,
writes `labels.jsonl` (one row for each sentence: tokens and one tag for each token) and
prints the token usage. A surface token of several syntactic words gets the tags of its
words joined by `+` (`do` is `ADP+DET`, `tornou-se` is `VERB+PRON`).

Needs the `anthropic` package and a key in ANTHROPIC_API_KEY.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from benchmarks.datasets import DATASETS, _fetch
from tugatagger.span import tokenize

UPOS = ("ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN", "PUNCT",
        "SCONJ", "SYM", "VERB", "X")
GOLD_SETS = ("bosque", "gsd", "pud", "porttinari")
PER_REQUEST = 25
PER_BATCH = 5000  # requests

SYSTEM = """You are an expert annotator of Portuguese for Universal Dependencies (UD). You tag each token of each sentence with its universal part-of-speech tag (UPOS), as the UD Portuguese treebanks (Bosque, GSD, PUD, Porttinari) do. European and Brazilian Portuguese both occur.

The tags: ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X.

Conventions of the Portuguese treebanks:
- AUX: ser and estar as copula; ter, haver, ser, estar, ir and the other auxiliaries before a participle, a gerund or an infinitive of another verb. The same verbs as full verbs are VERB ("tenho um carro": VERB).
- A participle in a compound tense or a passive is VERB. A participle that modifies a noun is ADJ when it works as an adjective ("porta fechada").
- DET: articles, and demonstratives, possessives, indefinites and quantifiers that come with a noun ("este livro", "meu carro", "todos os dias", "alguns alunos"). The same words alone, in place of a noun phrase, are PRON ("este é meu", "todos sabem"). Personal, relative, interrogative and clitic pronouns are PRON.
- "que": SCONJ when it introduces a complement clause, PRON as a relative or interrogative pronoun, DET before a noun ("que livro?"), ADV in exclamations of degree ("que lindo!"), CCONJ in comparatives ("mais do que").
- "se": PRON as a clitic (reflexive, passive, impersonal), SCONJ for "if" and "whether".
- "como", "quando", "onde": ADV as interrogative or relative adverbs; "como" and "quando" are SCONJ when they introduce an adverbial clause ("quando chegou, saí"); "como" is ADP before a noun phrase in the sense "as" ("como professor").
- "a": DET (article), ADP (preposition) or PRON (clitic "a vi"). "o", "os", "as" the same, with PRON also before "que" or "de" ("o que", "os de casa").
- NUM: cardinal numbers, in digits or words. Ordinals are ADJ. "um", "uma" are DET as articles and NUM when they count.
- PROPN: names. Each word of a name with several words is PROPN, but a preposition or an article inside it keeps its own tag ("Rio de Janeiro": PROPN ADP PROPN).
- ADV: "não", "também", "já", "muito" before an adjective or a verb. "muito" before a noun is DET.
- CCONJ: e, ou, mas, nem, porém. SCONJ: porque, embora, se, que, enquanto, conforme.
- INTJ: interjections. SYM: symbols such as %, $, +, =. X: foreign words that are not names, and fragments. PUNCT: punctuation.
- Tag each word by its use in this sentence, never by its most frequent use. A word that can be a noun or a verb form ("jogo", "acordo", "começo", "gosto", "colher", "sede", "força") needs the reading that the syntax of the sentence gives it.

One token of the text can hold several syntactic words. Give the tags of its words in order, joined by "+":
- a contraction of a preposition and a determiner, pronoun or adverb: "do", "na", "pelos", "ao", "à", "dele", "nisso", "daqui", "num", "duma", "àquele": ADP+DET, ADP+PRON or ADP+ADV. "do que" in comparatives: "do" is ADP+PRON.
- a verb with enclitic or mesoclitic pronouns: "tornou-se" is VERB+PRON, "dá-mo" is VERB+PRON+PRON, "dir-se-ia" is VERB+PRON, "fê-lo" is VERB+PRON; an auxiliary with a clitic is AUX+PRON.
- contracted clitic pairs: "lho", "mo", "to" are PRON+PRON.
Every other token gets exactly one tag. A hyphenated compound ("guarda-chuva", "anti-incendiário", "segunda-feira") is one word with one tag.

Input: one sentence per line, as an identifier, a tab, and the tokens separated by one space. The tokens are already split: never merge, split, add or drop a token.
Output: for each input line, one line with the same identifier, a tab, and one tag (or one joined tag) for each token, separated by one space, in the order of the tokens. The count of tags in a line must equal the count of tokens in that line. Output nothing else: no headings, no notes, no code fences."""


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


def build_requests(model: str, effort: str, sentences: Dict[str, List[str]]) -> List[Request]:
    requests = []
    for part in chunks(sorted(sentences), PER_REQUEST):
        text = "\n".join(f"{key}\t{' '.join(sentences[key])}" for key in part)
        requests.append(Request(
            custom_id=hashlib.sha1(text.encode("utf-8")).hexdigest()[:32],
            params=MessageCreateParamsNonStreaming(
                model=model, max_tokens=16000, output_config={"effort": effort},
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": text}])))
    return requests


def parse_reply(text: str, sentences: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """The lines whose identifier is known and whose tags are valid and match the token count."""
    out = {}
    for line in text.splitlines():
        key, _, tags = line.partition("\t")
        tags = tags.split()
        if key in sentences and len(tags) == len(sentences[key]) and all(
                part in UPOS for tag in tags for part in tag.split("+")):
            out[key] = tags
    return out


def submit(client, out: Path, model: str, effort: str, sentences: Dict[str, List[str]], gold=None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    requests = build_requests(model, effort, sentences)
    batches = [client.messages.batches.create(requests=part).id for part in chunks(requests, PER_BATCH)]
    (out / "sentences.json").write_text(json.dumps(sentences, ensure_ascii=False), encoding="utf-8")
    (out / "run.json").write_text(json.dumps({"model": model, "effort": effort, "batches": batches, "gold": gold},
                                             ensure_ascii=False), encoding="utf-8")
    print(f"sentences {len(sentences)}, requests {len(requests)}, batches {len(batches)}: {' '.join(batches)}")


def collect(client, out: Path, poll: int) -> None:
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    sentences = json.loads((out / "sentences.json").read_text(encoding="utf-8"))
    labels, usage, results = {}, {}, {"succeeded": 0}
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
            labels.update(parse_reply("".join(b.text for b in message.content if b.type == "text"), sentences))
    with open(out / "labels.jsonl", "w", encoding="utf-8") as handle:
        for key in sorted(labels):
            handle.write(json.dumps({"id": key, "tokens": sentences[key], "upos": labels[key]}, ensure_ascii=False) + "\n")
    print(f"sentences in {len(sentences)}, labelled {len(labels)}, not labelled {len(sentences) - len(labels)}")
    print("requests:", results)
    print("usage:", usage)
    if run["gold"]:
        score(labels, run["gold"])


def score(labels: Dict[str, List[str]], gold: Dict[str, List[str]]) -> None:
    by_set: Dict[str, List[int]] = {}
    for key, tags in labels.items():
        right = by_set.setdefault(key.split(":")[0], [0, 0])
        right[0] += sum(a == b for a, b in zip(tags, gold[key]))
        right[1] += len(tags)
    for name, (right, total) in sorted(by_set.items()):
        print(f"{name}\ttokens {total}\tsurface UPOS accuracy {100 * right / total:.2f}")
    right, total = (sum(v[i] for v in by_set.values()) for i in (0, 1))
    print(f"all\ttokens {total}\tsurface UPOS accuracy {100 * right / total:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("gold", "submit", "collect"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="low", choices=("low", "medium", "high"))
    parser.add_argument("--input", nargs="+", type=Path, help="JSON lines files with a `sentence` field")
    parser.add_argument("--sentences", type=int, default=400, help="gold: sentences in all, spread over the treebanks")
    parser.add_argument("--limit", type=int, help="submit: only the first N sentences")
    parser.add_argument("--poll", type=int, default=60, help="collect: seconds between two status reads")
    args = parser.parse_args()
    client = anthropic.Anthropic()
    if args.command == "collect":
        collect(client, args.out, args.poll)
    elif args.command == "gold":
        sentences, gold = {}, {}
        for name in GOLD_SETS:
            rows = surface_gold(name)
            step = max(1, len(rows) // (args.sentences // len(GOLD_SETS)))
            for index, (tokens, tags) in enumerate(rows[::step][: args.sentences // len(GOLD_SETS)]):
                sentences[f"{name}:{index}"], gold[f"{name}:{index}"] = tokens, tags
        submit(client, args.out, args.model, args.effort, sentences, gold)
    else:
        texts = sorted({json.loads(line)["sentence"] for path in args.input for line in open(path, encoding="utf-8")})
        sentences = {hashlib.sha1(t.encode("utf-8")).hexdigest()[:12]: [m.group() for m in tokenize(t)]
                     for t in texts[: args.limit]}
        submit(client, args.out, args.model, args.effort, sentences)


if __name__ == "__main__":
    main()
