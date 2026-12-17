"""
validation/

Shared validation layer (maps to the Core "URLValidator" and the
"Feature Validation" stages of the pipeline).

- url_validator:     structural validation of raw URL strings (input gate
                     for the scorer and the REST API).
- feature_validator: validation of extracted feature vectors before they
                     reach any model.
"""

from .url_validator import URLValidator
from .feature_validator import (
    FeatureValidationError,
    FeatureValidator,
    conventional_ranges,
)

__all__ = [
    "URLValidator",
    "FeatureValidator",
    "FeatureValidationError",
    "conventional_ranges",
]
