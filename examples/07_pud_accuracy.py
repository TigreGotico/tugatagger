"""UPOS accuracy and speed on a UD conllu file.

Usage: python pud_accuracy.py pt_pud-ud-test.conllu [engine ...]

Each sentence is its gold tokens joined by spaces. A sentence where the engine
returns another token count is skipped.
"""
import sys
import time

from tugatagger import TugaTagger


def read_conllu(path):
    sents, cur = [], []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line:
            if cur:
                sents.append(cur)
                cur = []
        elif line[0] != "#":
            f = line.split("\t")
            if f[0].isdigit():
                cur.append((f[1], f[3]))
    if cur:
        sents.append(cur)
    return sents


def evaluate(tagger, sents):
    correct = total = skipped = 0
    start = time.perf_counter()
    for sent in sents:
        out = tagger.tag(" ".join(w for w, _ in sent))
        if len(out) != len(sent):
            skipped += 1
            continue
        for (_, gold), (_, got) in zip(sent, out):
            total += 1
            correct += gold == got
    elapsed = time.perf_counter() - start
    return correct / total, total, skipped, total / elapsed


if __name__ == "__main__":
    sents = read_conllu(sys.argv[1])
    for engine in sys.argv[2:] or ["rules"]:
        acc, total, skipped, rate = evaluate(TugaTagger(engine=engine), sents)
        print(f"{engine}: UPOS {acc:.4f} on {total} tokens, {skipped}/{len(sents)} sentences skipped, {rate:.0f} tokens/s")
