"""Standard-library acceptance gates for a pinned TheWhisper comparison.

These gates compare supplied data only. They never import a model framework,
load weights, execute a backend, or infer acceptance from timing.
"""

import math
from numbers import Real
import unicodedata


MIN_LOGIT_COSINE = 0.999
MAX_LOGIT_RELATIVE_L2 = 0.02


class AcceptanceError(ValueError):
    """Failed gate with its report attached for a durable failure receipt."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def _shape_and_values(value, label):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{label}: expected a nonempty logit array")

    def visit(node):
        if isinstance(node, (list, tuple)):
            if not node:
                raise ValueError(f"{label}: empty logit dimension")
            children = [visit(child) for child in node]
            child_shape = children[0][0]
            if any(shape != child_shape for shape, _ in children[1:]):
                raise ValueError(f"{label}: ragged logit array")
            return (len(node),) + child_shape, [x for _, values in children for x in values]
        if isinstance(node, bool) or not isinstance(node, Real):
            raise ValueError(f"{label}: logits must be real numbers")
        try:
            number = float(node)
        except (OverflowError, ValueError) as error:
            raise ValueError(f"{label}: logit cannot be represented as a finite float") from error
        if not math.isfinite(number):
            raise ValueError(f"{label}: nonfinite logit")
        return (), [number]

    return visit(value)


def logit_metrics(reference, actual):
    """Compare equal, rectangular nested list/tuple arrays, including scale.

    A flattened element count alone cannot establish shape compatibility. Both
    original shapes are checked before any numerical metric is computed.
    """
    reference_shape, reference_values = _shape_and_values(reference, "reference")
    actual_shape, actual_values = _shape_and_values(actual, "actual")
    if reference_shape != actual_shape:
        raise ValueError(f"logit shape mismatch: {reference_shape} != {actual_shape}")

    reference_norm = math.hypot(*reference_values)
    actual_norm = math.hypot(*actual_values)
    if not all(math.isfinite(norm) and norm > 0.0 for norm in (reference_norm, actual_norm)):
        raise ValueError("logit arrays must have finite, positive L2 norms")

    # Normalize before products to avoid overflow in otherwise usable inputs.
    cosine = math.fsum((r / reference_norm) * (a / actual_norm)
                       for r, a in zip(reference_values, actual_values))
    cosine = max(-1.0, min(1.0, cosine))
    relative_l2 = math.hypot(*(a / reference_norm - r / reference_norm
                              for r, a in zip(reference_values, actual_values)))
    norm_ratio = actual_norm / reference_norm
    if not all(math.isfinite(metric) for metric in (cosine, relative_l2, norm_ratio)):
        raise ValueError("logit comparison produced a nonfinite metric")

    return {
        "shape": list(reference_shape),
        "count": len(reference_values),
        "cosine": cosine,
        "relative_l2": relative_l2,
        "norm_ratio": norm_ratio,
        "reference_l2_norm": reference_norm,
        "actual_l2_norm": actual_norm,
    }


def require_logits(reference, actual):
    """Enforce fixed, predeclared cosine and relative-L2 gates."""
    report = logit_metrics(reference, actual)
    report["thresholds"] = {
        "minimum_cosine": MIN_LOGIT_COSINE,
        "maximum_relative_l2": MAX_LOGIT_RELATIVE_L2,
    }
    report["passed"] = (report["cosine"] >= MIN_LOGIT_COSINE and
                        report["relative_l2"] <= MAX_LOGIT_RELATIVE_L2)
    if not report["passed"]:
        raise AcceptanceError(
            f"logit acceptance failed: cosine={report['cosine']:.9g} "
            f"(minimum {MIN_LOGIT_COSINE}), relative_l2={report['relative_l2']:.9g} "
            f"(maximum {MAX_LOGIT_RELATIVE_L2})", report)
    return report


def normalize_transcript(text):
    """NFKC/casefold, removing Unicode punctuation and whitespace only.

    Letters from every script, digits, combining marks and symbols survive;
    an unexpected script or symbol must not vanish during comparison.
    """
    if not isinstance(text, str):
        raise ValueError("transcript must be a string")
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in text
                   if not character.isspace() and not unicodedata.category(character).startswith("P"))


def require_transcript(reference, actual):
    """Require nonempty, equal normalized content; preserve raw evidence."""
    reference_normalized = normalize_transcript(reference)
    actual_normalized = normalize_transcript(actual)
    report = {
        "raw_reference": reference,
        "raw_actual": actual,
        "normalized_reference": reference_normalized,
        "normalized_actual": actual_normalized,
        "criterion": "nonempty normalized exact match (CER 0)",
        "passed": bool(reference_normalized and actual_normalized and
                       reference_normalized == actual_normalized),
    }
    if not report["passed"]:
        raise AcceptanceError("transcript acceptance failed: empty or unequal normalized content", report)
    report["normalized_cer"] = 0.0
    return report
