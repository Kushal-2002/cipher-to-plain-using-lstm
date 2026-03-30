from __future__ import annotations

import math

from tqdm import tqdm


def char_accuracy(pred: str, target: str) -> float:
    n = min(len(pred), len(target))
    if n == 0:
        return 0.0
    return sum(1 for i in range(n) if pred[i] == target[i]) / max(len(target), 1)


def word_accuracy(pred: str, target: str) -> float:
    p = pred.split()
    t = target.split()
    n = min(len(p), len(t))
    if n == 0:
        return 0.0
    return sum(1 for i in range(n) if p[i] == t[i]) / max(len(t), 1)


def levenshtein(a: str, b: str, show_progress: bool = False, desc: str | None = None) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    row_iter = enumerate(a, start=1)
    if show_progress:
        row_iter = enumerate(tqdm(a, desc=desc or "Levenshtein", unit="row"), start=1)

    for i, ca in row_iter:
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (ca != cb)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


def perplexity_from_loss(loss: float) -> float:
    return float(math.exp(min(20.0, loss)))


def bleu_score(candidate: list[str], reference: list[str], max_n: int = 4) -> float:
    if not candidate:
        return 0.0

    weights = [1.0 / max_n] * max_n
    precisions: list[float] = []
    for n in range(1, max_n + 1):
        cand_ngrams: dict[tuple[str, ...], int] = {}
        ref_ngrams: dict[tuple[str, ...], int] = {}
        for i in range(len(candidate) - n + 1):
            g = tuple(candidate[i : i + n])
            cand_ngrams[g] = cand_ngrams.get(g, 0) + 1
        for i in range(len(reference) - n + 1):
            g = tuple(reference[i : i + n])
            ref_ngrams[g] = ref_ngrams.get(g, 0) + 1
        overlap = 0
        total = max(sum(cand_ngrams.values()), 1)
        for g, c in cand_ngrams.items():
            overlap += min(c, ref_ngrams.get(g, 0))
        precisions.append((overlap + 1.0) / (total + 1.0))

    bp = 1.0
    if len(candidate) < len(reference):
        bp = math.exp(1 - len(reference) / max(len(candidate), 1))

    score = bp * math.exp(sum(w * math.log(p) for w, p in zip(weights, precisions)))
    return float(score)


def rouge_l(candidate: list[str], reference: list[str]) -> float:
    if not candidate or not reference:
        return 0.0
    m, n = len(candidate), len(reference)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        cur = [0] * (n + 1)
        ci = candidate[i - 1]
        for j in range(1, n + 1):
            if ci == reference[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[n]
    prec = lcs / m
    rec = lcs / n
    if prec + rec == 0:
        return 0.0
    return float((2 * prec * rec) / (prec + rec))
