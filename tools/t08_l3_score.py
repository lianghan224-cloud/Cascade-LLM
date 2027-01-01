"""CPU-independent L3 accounting. It never returns an acceptance decision."""
from collections import Counter
from math import exp, fsum, isfinite, log, sqrt

from .practical_device import require


def _id(x, vocab):
    return type(x) is int and 0 <= x < vocab


def targets(tokens, prompt, valid, windows, vocab):
    """Yield (window, local logit row, absolute logit row, label) in first-cover order.

    windows are half-open input spans in absolute coordinates. A logit at
    the right edge still predicts the next token outside that span. Left
    padding is not a prompt. valid excludes only the right padding.
    """
    require(type(vocab) is int and vocab > 0 and type(tokens) is list and
            type(prompt) is type(valid) is int and 0 < prompt < valid <= len(tokens)
            and all(_id(t, vocab) for t in tokens[:valid]), "invalid prompt, target or empty label set")
    cursor = prompt - 1
    previous = -1
    for i, (start, end) in enumerate(windows):
        require(type(start) is type(end) is int and previous < start < end <= len(tokens)
                and start <= cursor, "out of order, duplicate or missing window")
        previous = start
        for pos in range(cursor, min(end, valid - 1)):
            yield i, pos - start, pos, tokens[pos + 1]
            cursor += 1
    require(cursor == valid - 1, "truncated labels")


def loss(logits, label, vocab):
    require(_id(label, vocab) and len(logits) == vocab
            and all(type(x) in (int, float) and isfinite(x) for x in logits),
            "invalid target or full vocabulary")
    peak = max(logits)
    value = (peak - logits[label]) + log(fsum(exp(x - peak) for x in logits))
    require(isfinite(value) and value >= 0, "nonfinite NLL")
    return value


def summary(values):
    require(values and all(type(x) in (int, float) and isfinite(x) and x >= 0 for x in values),
            "empty or invalid NLL denominator")
    total = fsum(values)
    mean = total / len(values)
    try:
        ppl = exp(mean)
    except OverflowError:
        # Never clip high loss or serialize non-standard JSON infinities.
        ppl = None
    return dict(tokens=len(values), sum_nll=total, mean_nll=mean, ppl=ppl, overflow=ppl is None)


def teacher(prompt, target, rows, vocab):
    """Rows carry independent absolute logit positions and observed next labels."""
    expected = targets(prompt + target, len(prompt), len(prompt) + len(target),
                       [(0, len(prompt) + len(target) - 1)], vocab)
    values = []
    for (_, _, pos, label), (actual, observed, logits) in zip(expected, rows, strict=True):
        require(type(actual) is int and actual == pos and _id(observed, vocab) and observed == label,
                "missing, shifted or duplicate teacher prediction")
        values.append(loss(logits, label, vocab))
    return dict(summary(values), nll=values)


def delivered(tokens, eos, limit, vocab):
    require(type(limit) is int and type(tokens) is list and 0 < len(tokens) <= limit
            and all(_id(t, vocab) for t in tokens) and eos and all(_id(t, vocab) for t in eos)
            and not set(eos).intersection(tokens[:-1]), "invalid tokens or delivery after EOS")
    stop = tokens[-1] in eos
    require(stop or len(tokens) == limit, "truncated delivery without EOS")
    return dict(length=len(tokens), reason="eos" if stop else "length", empty_eos=stop and len(tokens) == 1,
                repeated_bigrams=len(tokens) - 1 - len(set(zip(tokens, tokens[1:]))))


def paired(left, right):
    require(left["tokens"] == right["tokens"], "changed denominator")
    keys = ("mean_nll", "sum_nll", "ppl")
    return {k: right[k] - left[k] if None not in (left[k], right[k]) else None for k in keys}


def distribution(samples, seeds):
    """Marginal token frequency, two-sided 95% Wilson intervals, no paired-token test."""
    require(seeds and len(seeds) == len(set(seeds)) and len(samples) == len(seeds),
            "incomplete sampling or duplicate seed")
    counts = Counter(samples)
    n = len(samples)
    z = 1.959963984540054
    rows = {}
    for token, count in sorted(counts.items()):
        p = count / n
        denominator = 1 + z*z/n
        center = (p + z*z/(2*n)) / denominator
        margin = z*sqrt((p*(1-p)+z*z/(4*n))/n) / denominator
        rows[str(token)] = dict(count=count, frequency=p, low=max(0., center-margin),
                                 high=min(1., center+margin))
    return rows


def sample_comparison(reference, candidate, seeds):
    a, b = (distribution(values, seeds) for values in (reference, candidate))
    tv = fsum(abs(a.get(t, {}).get("frequency", 0.) - b.get(t, {}).get("frequency", 0.))
              for t in a.keys() | b.keys()) / 2
    return dict(hf=a, candidate=b, empirical_total_variation=tv, n_per_side=len(seeds),
                uncertainty="marginal Wilson 95% for observed tokens, descriptive only")
