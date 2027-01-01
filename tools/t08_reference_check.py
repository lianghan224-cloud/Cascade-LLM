"""Independent CPU sanity check for small softmax diagnostic references.

The caller supplies unmasked scores and the visible prefix from semantic
positions, never from the backend mask. A conflict quarantines that reference.
This is not a model score and must not replace either operand of an HF check.
"""
import math

from .practical_device import require


def causal_lengths(past, count):
    """Consecutive absolute query positions after a complete prefix."""
    require(type(past) is int and past >= 0 and type(count) is int and count > 0,
            "invalid absolute query span")
    return [past + step + 1 for step in range(count)]


def check_reference(scores, observed, visible, *, logarithmic, tolerance):
    """Check all rows, including padding, against independently normalized exp."""
    require(type(logarithmic) is bool and type(tolerance) in (float, int)
            and math.isfinite(tolerance) and 0 <= tolerance < 1, "invalid diagnostic settings")
    require(len(scores) == len(observed) == len(visible) > 0, "missing or misaligned rows")
    width = len(scores[0])
    rows = []
    for i, (source, ref, length) in enumerate(zip(scores, observed, visible)):
        require(type(length) is int and 0 < length <= width == len(ref) == len(source),
                "invalid visible prefix or width")
        require(all(math.isfinite(v) for v in source[:length]), "nonfinite source")
        peak = max(source[:length])
        numerator = [math.exp(x - peak) for x in source[:length]]
        den = math.fsum(numerator)
        log_den = math.log(den)
        reasons = []
        first = None
        values = []
        max_relative = 0.
        unbounded = False
        for j, x in enumerate(ref):
            reason = None
            if j >= length:
                if x != (-math.inf if logarithmic else 0.):
                    reason = "mask"
            elif not math.isfinite(x) or (x > 0 if logarithmic else not 0 <= x <= 1):
                reason = "invalid_probability"
            else:
                actual = math.exp(x) if logarithmic else x
                values.append(actual)
                wanted = numerator[j] / den
                # Two distinct finite log probabilities can collapse to the
                # same subnormal (or zero). Compare their ratio before exp.
                if logarithmic:
                    expected_log = (source[j] - peak) - log_den
                    try:
                        error = abs(math.expm1(x - expected_log))
                    except OverflowError:
                        error = math.inf
                elif wanted:
                    error = abs(actual - wanted) / wanted
                else:
                    error = math.inf if actual else 0.
                if error:
                    if not math.isfinite(error):
                        unbounded = True
                        reason = "formula"
                    else:
                        max_relative = max(error, max_relative)
                        if error > tolerance:
                            reason = "formula"
            if reason:
                if first is None:
                    first = j
                if reason not in reasons:
                    reasons.append(reason)
        mass = math.fsum(values)
        if abs(mass - 1.) > tolerance:
            reasons.append("mass")
        rows.append(dict(row=i, visible=length, first=first, reasons=reasons, mass=mass,
                         max_relative=None if unbounded else max_relative))
    return dict(quarantined=any(row["reasons"] for row in rows), rows=rows, qualification=False)

