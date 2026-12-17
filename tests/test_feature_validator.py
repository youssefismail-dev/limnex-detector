"""
tests/test_feature_validator.py

Tests for the Feature Validation stage (validation/feature_validator.py):
happy path against real URLExtractor output, then each violation class
(schema, order, dtype, NaN, Inf, range) exercised in isolation, plus the
all-violations-reported-at-once contract.

Run with: pytest tests/test_feature_validator.py
"""

import numpy as np
import pandas as pd
import pytest

from limnex_detector.feature_engineering.url_extractor import URLExtractor
from limnex_detector.validation.feature_validator import (
    FeatureValidationError,
    FeatureValidator,
    conventional_ranges,
)

EXTRACT_COLUMNS = URLExtractor.feature_names()[:-1]  # extract() output (no sentinel)


@pytest.fixture
def extracted() -> pd.DataFrame:
    return URLExtractor().extract("https://mail.google.com/inbox?x=1")


@pytest.fixture
def validator() -> FeatureValidator:
    return FeatureValidator(EXTRACT_COLUMNS, ranges=conventional_ranges(EXTRACT_COLUMNS))


# ---------------------------------------------------------------------- #
# Happy path                                                              #
# ---------------------------------------------------------------------- #

def test_real_extractor_output_passes_and_is_returned(validator, extracted):
    assert validator.validate(extracted) is extracted   # chaining contract


def test_full_schema_with_sentinel_also_validates(extracted):
    with_sentinel = extracted.copy()
    with_sentinel["feature_extraction_failed"] = 0
    names = URLExtractor.feature_names()
    v = FeatureValidator(names, ranges=conventional_ranges(names))
    v.validate(with_sentinel)


def test_multi_row_matrix_passes(validator):
    ex = URLExtractor()
    df = pd.concat(
        [ex.extract("http://a.com/x"), ex.extract("https://b.org/y?z=1")],
        ignore_index=True,
    )
    validator.validate(df)


# ---------------------------------------------------------------------- #
# Constructor contract                                                    #
# ---------------------------------------------------------------------- #

def test_empty_expected_columns_rejected():
    with pytest.raises(ValueError, match="must not be empty"):
        FeatureValidator([])


# ---------------------------------------------------------------------- #
# Violations -- one rule broken at a time                                 #
# ---------------------------------------------------------------------- #

def test_non_dataframe_rejected(validator):
    with pytest.raises(FeatureValidationError, match="DataFrame"):
        validator.validate([[1, 2, 3]])


def test_empty_matrix_rejected(validator, extracted):
    with pytest.raises(FeatureValidationError, match="empty"):
        validator.validate(extracted.iloc[0:0])


def test_missing_column_rejected(validator, extracted):
    broken = extracted.drop(columns=["entropy"])
    with pytest.raises(FeatureValidationError, match="Missing column"):
        validator.validate(broken)


def test_unexpected_column_rejected(validator, extracted):
    broken = extracted.copy()
    broken["rogue_feature"] = 1
    with pytest.raises(FeatureValidationError, match="Unexpected column"):
        validator.validate(broken)


def test_wrong_order_rejected(validator, extracted):
    reordered = extracted[list(extracted.columns[::-1])]
    with pytest.raises(FeatureValidationError, match="out of order"):
        validator.validate(reordered)


def test_non_numeric_dtype_rejected(validator, extracted):
    broken = extracted.copy()
    broken["url_length"] = "eighty"
    with pytest.raises(FeatureValidationError, match="Non-numeric"):
        validator.validate(broken)


def test_nan_rejected(validator, extracted):
    broken = extracted.copy()
    broken.loc[0, "entropy"] = np.nan
    with pytest.raises(FeatureValidationError, match="NaN"):
        validator.validate(broken)


def test_inf_rejected(validator, extracted):
    broken = extracted.copy()
    broken.loc[0, "entropy"] = np.inf
    with pytest.raises(FeatureValidationError, match="Inf"):
        validator.validate(broken)


def test_out_of_range_binary_rejected(validator, extracted):
    broken = extracted.copy()
    broken.loc[0, "is_https"] = 3            # binary feature forced out of [0, 1]
    with pytest.raises(FeatureValidationError, match="outside \\[0.0, 1.0\\]"):
        validator.validate(broken)


def test_unbounded_column_is_not_range_checked(validator, extracted):
    ok = extracted.copy()
    ok.loc[0, "url_length"] = 10_000          # large but legal: no bound configured
    validator.validate(ok)


# ---------------------------------------------------------------------- #
# All violations reported at once                                         #
# ---------------------------------------------------------------------- #

def test_all_violations_reported_in_one_error(validator, extracted):
    broken = extracted.drop(columns=["entropy"]).copy()
    broken["rogue_feature"] = 1
    broken.loc[0, "digit_ratio"] = np.nan
    broken.loc[0, "is_https"] = 3

    with pytest.raises(FeatureValidationError) as excinfo:
        validator.validate(broken)

    message = str(excinfo.value)
    for fragment in ("Missing column", "Unexpected column", "NaN", "outside"):
        assert fragment in message, f"expected '{fragment}' in:\n{message}"


# ---------------------------------------------------------------------- #
# conventional_ranges helper                                              #
# ---------------------------------------------------------------------- #

def test_conventional_ranges_covers_binary_and_ratio_conventions():
    ranges = conventional_ranges(URLExtractor.feature_names())
    for name in ("has_at_symbol", "is_https", "digit_ratio", "ratio_unique_chars"):
        assert ranges[name] == (0.0, 1.0)
    assert "url_length" not in ranges          # counts are unbounded
    assert "entropy" not in ranges
