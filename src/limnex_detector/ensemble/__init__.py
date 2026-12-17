"""
ensemble package: the loadable frozen rank-fusion ensemble (EnsembleScorer).
"""

from .ensemble_scorer import EnsembleScorer, EnsembleScorerError, reference_quantiles

__all__ = ["EnsembleScorer", "EnsembleScorerError", "reference_quantiles"]
