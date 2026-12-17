"""
Limnex Detector: checks whether a web link looks like phishing, from the link alone.

    from limnex_detector import load_scorer
    scorer = load_scorer()                    # after `limnex-detector download`
    result = scorer.score("example-bank-login.test/verify", include_explanation=True)
    result.level, result.probability, result.reasons

The link is never opened: only its text is read.
"""

from __future__ import annotations

__version__ = "3.9.4"


def load_scorer(with_explanation: bool = True):
    """The PhishingScorer for the model this package ships, from the model cache."""
    from limnex_detector.model_files import MODEL_VERSION
    from limnex_detector.serving import PhishingScorer

    return PhishingScorer.load(version=MODEL_VERSION, with_explanation=with_explanation)


__all__ = ["__version__", "load_scorer"]
