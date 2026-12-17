"""
tests/test_ensemble_scorer.py

EnsembleScorer (ensemble/ensemble_scorer.py): the loadable frozen-ensemble
bundle with reference-quantile rank fusion.

Locks the properties serving depends on:
- reference quantiles are correct and BATCH-INDEPENDENT (the same URL
  scores identically alone or inside any batch — the whole point of
  freezing a reference distribution),
- mixed views route per member; weights apply; calibrator applies,
- versioned bundle persistence: SHA-verified references/calibrator/members,
  tamper fails loudly, round trip is bit-exact,
- no fit() (assembled from frozen artifacts only).

Run with: pytest tests/test_ensemble_scorer.py
"""

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import pytest

from limnex_detector.ensemble.ensemble_scorer import (
    EnsembleScorer,
    EnsembleScorerError,
    reference_quantiles,
)
from limnex_detector.models.base import BaseModel
from limnex_detector.models.views import URL


class _IdentityCalibrator:
    """Deterministic stand-in calibrator (predict = identity)."""

    def predict(self, x):
        return np.asarray(x, dtype=float)


class _TabularMember(BaseModel):
    supports_feature_importance = False

    def __init__(self, column="f1", name="tab"):
        self._column, self._name, self._is_fitted = column, name, True

    @property
    def name(self):
        return self._name

    def _fit(self, X, y):  # pragma: no cover
        pass

    def _predict_proba(self, X):
        assert "url" not in X.columns, "tabular member must get the tabular view"
        return np.clip(X[self._column].to_numpy(dtype=float), 0, 1)

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(f"{self._column},{self._name}", encoding="utf-8")

    @classmethod
    def load(cls, path):
        column, name = Path(path).read_text("utf-8").split(",")
        return cls(column, name)


class _URLMember(BaseModel):
    supports_feature_importance = False
    required_view = URL

    def __init__(self, name="seq"):
        self._name, self._is_fitted = name, True

    @property
    def name(self):
        return self._name

    def _fit(self, X, y):  # pragma: no cover
        pass

    def _predict_proba(self, X):
        assert list(X.columns) == ["url"], "url member must get the url view"
        return np.array([min(len(u), 100) / 100 for u in X["url"]], dtype=float)

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(self._name, encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(Path(path).read_text("utf-8"))


#: The stand-in members, by the class path a saved manifest records for them.
STAND_INS = {f"{c.__module__}:{c.__qualname__}": c for c in (_TabularMember, _URLMember)}


FEATURES = ["f1", "f2"]


def _frame(n=6, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "url": [f"http://s{i}.test/{'x' * int(40 * rng.random())}" for i in range(n)],
        "f1": rng.random(n),
        "f2": rng.random(n),
    })


def _scorer(tmp_path=None):
    members = {"tab": _TabularMember(), "seq": _URLMember()}
    references = {"tab": np.sort(np.linspace(0, 1, 101)),
                  "seq": np.sort(np.linspace(0, 1, 51))}
    return EnsembleScorer(
        members=members,
        weights={"tab": 0.6, "seq": 0.4},
        references=references,
        calibrator=_IdentityCalibrator(),
        operating_threshold=0.5,
        tabular_columns=FEATURES,
        version="test-v1",
    )


# --------------------------------------------------------------------------- #
# Quantiles + fusion                                                           #
# --------------------------------------------------------------------------- #

def test_reference_quantiles_are_midrank():
    ref = np.array([0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(
        reference_quantiles(ref, np.array([0.05, 0.2, 0.35, 0.9])),
        [0.0, 0.375, 0.75, 1.0],     # midrank: ties land mid-block
    )

def test_midrank_matches_average_rank_convention_on_ties():
    # The property that made midrank necessary: for a value inside a tie
    # block, the quantile equals the block's AVERAGE rank / n (the
    # rankdata convention the fusion was fit with), not the block top.
    ref = np.sort(np.array([0.2, 0.5, 0.5, 0.5, 0.9]))
    q = reference_quantiles(ref, np.array([0.5]))[0]
    assert q == pytest.approx((1 + 4) / 2 / 5)   # (left=1, right=4) midrank

def test_predict_is_weighted_quantile_fusion():
    scorer = _scorer()
    X = _frame()
    proba, scores = scorer.score_with_members(X)
    expected = (0.6 * reference_quantiles(scorer._references["tab"], scores["tab"])
                + 0.4 * reference_quantiles(scorer._references["seq"], scores["seq"]))
    np.testing.assert_allclose(proba, expected)

def test_scores_are_batch_independent():
    # THE serving property: a URL's score must not depend on batch-mates.
    scorer = _scorer()
    X = _frame(n=8, seed=1)
    full = scorer.predict_proba(X)
    alone = np.concatenate([scorer.predict_proba(X.iloc[[i]]) for i in range(len(X))])
    np.testing.assert_array_equal(full, alone)

def test_decide_uses_the_frozen_threshold():
    scorer = _scorer()
    X = _frame()
    proba = scorer.predict_proba(X)
    np.testing.assert_array_equal(scorer.decide(proba), proba >= 0.5)

def test_weights_are_normalized_and_views_routed():
    scorer = _scorer()
    assert pytest.approx(sum(scorer.weights.values())) == 1.0
    proba = scorer.predict_proba(_frame())        # would assert inside members
    assert np.all((proba >= 0) & (proba <= 1))

def test_fit_is_refused():
    with pytest.raises(NotImplementedError):
        _scorer().fit(_frame(), np.array([0, 1, 0, 1, 0, 1]))


# --------------------------------------------------------------------------- #
# IDN handling (v3.6): abstaining members go neutral on punycode hosts         #
# --------------------------------------------------------------------------- #

_IDN_URL = "http://xn--l-7sbq6ba.test/login"     # punycode host (an invented homograph)


def _idn_scorer():
    return EnsembleScorer(
        members={"tab": _TabularMember(), "seq": _URLMember()},
        weights={"tab": 0.6, "seq": 0.4},
        references={"tab": np.sort(np.linspace(0, 1, 101)),
                    "seq": np.sort(np.linspace(0, 1, 51))},
        calibrator=_IdentityCalibrator(), operating_threshold=0.5,
        tabular_columns=FEATURES, version="idn-v",
        idn_abstain_members=("seq",), idn_operating_threshold=0.3,
    )


def _idn_frame():
    return pd.DataFrame({"url": ["http://example.com/x", _IDN_URL],
                         "f1": [0.4, 0.4], "f2": [0.4, 0.4]})


def test_abstaining_member_neutralized_on_idn_rows_only():
    scorer = _idn_scorer(); X = _idn_frame()
    proba, scores = scorer.score_with_members(X)
    q_tab = reference_quantiles(scorer._references["tab"], scores["tab"])
    q_seq = reference_quantiles(scorer._references["seq"], scores["seq"])
    expected = [0.6 * q_tab[0] + 0.4 * q_seq[0],     # ASCII: normal fusion
                0.6 * q_tab[1] + 0.4 * 0.5]          # IDN: seq forced to 0.5
    np.testing.assert_allclose(proba, expected)


def test_abstention_does_not_alter_raw_member_scores():
    _, scores = _idn_scorer().score_with_members(_idn_frame())
    assert scores["seq"][1] == pytest.approx(min(len(_IDN_URL), 100) / 100)  # real, not 0.5


def test_decide_uses_idn_threshold_on_idn_rows():
    scorer = _idn_scorer(); X = _idn_frame()
    proba = np.array([0.4, 0.4])                     # straddles idn(0.3) and main(0.5)
    assert scorer.decide(proba, X).tolist() == [False, True]
    np.testing.assert_array_equal(scorer.decide(proba), proba >= 0.5)  # no X -> single thr


def test_no_abstain_member_is_backward_compatible():
    scorer = _scorer(); X = _frame(); proba = scorer.predict_proba(X)
    np.testing.assert_array_equal(scorer.decide(proba), scorer.decide(proba, X))


def test_idn_abstain_members_must_be_real_members():
    with pytest.raises(ValueError, match="idn_abstain_members"):
        EnsembleScorer(
            members={"a": _TabularMember()}, weights={"a": 1.0},
            references={"a": np.array([0.5])}, calibrator=_IdentityCalibrator(),
            operating_threshold=0.5, tabular_columns=FEATURES, version="v",
            idn_abstain_members=("ghost",))


def test_idn_fields_survive_round_trip(tmp_path):
    scorer = _idn_scorer()
    tf, sf = tmp_path / "t.bin", tmp_path / "s.bin"
    scorer._members["tab"].save(tf); scorer._members["seq"].save(sf)
    bundle = tmp_path / "idn-bundle"
    scorer.save(bundle, member_references={"tab": tf, "seq": sf})
    r = EnsembleScorer.load(bundle, member_classes=STAND_INS)
    assert r.idn_abstain_members == ("seq",)
    assert r.idn_operating_threshold == pytest.approx(0.3)
    np.testing.assert_allclose(r.predict_proba(_idn_frame()), scorer.predict_proba(_idn_frame()))


# --------------------------------------------------------------------------- #
# Construction guards                                                          #
# --------------------------------------------------------------------------- #

def test_mismatched_keys_rejected():
    with pytest.raises(ValueError, match="share keys"):
        EnsembleScorer(
            members={"a": _TabularMember()}, weights={"b": 1.0},
            references={"a": np.array([0.5])}, calibrator=_IdentityCalibrator(),
            operating_threshold=0.5, tabular_columns=FEATURES, version="v",
        )

def test_unsorted_reference_rejected():
    with pytest.raises(ValueError, match="sorted"):
        EnsembleScorer(
            members={"a": _TabularMember()}, weights={"a": 1.0},
            references={"a": np.array([0.9, 0.1])}, calibrator=_IdentityCalibrator(),
            operating_threshold=0.5, tabular_columns=FEATURES, version="v",
        )


# --------------------------------------------------------------------------- #
# Versioned bundle persistence                                                 #
# --------------------------------------------------------------------------- #

def _saved(tmp_path):
    scorer = _scorer()
    tab_file = tmp_path / "frozen_tab.bin"
    seq_file = tmp_path / "frozen_seq.bin"
    scorer._members["tab"].save(tab_file)
    scorer._members["seq"].save(seq_file)
    bundle = tmp_path / "v-test"
    scorer.save(bundle, member_references={"tab": tab_file, "seq": seq_file})
    return scorer, bundle, tab_file

def test_bundle_round_trip_is_bit_exact(tmp_path):
    scorer, bundle, _ = _saved(tmp_path)
    reloaded = EnsembleScorer.load(bundle, member_classes=STAND_INS)
    X = _frame(n=10, seed=3)
    np.testing.assert_array_equal(reloaded.predict_proba(X), scorer.predict_proba(X))
    assert reloaded.version == "test-v1"
    assert reloaded.operating_threshold == 0.5
    assert reloaded.tabular_columns == FEATURES

def test_members_are_referenced_not_copied(tmp_path):
    _, bundle, _ = _saved(tmp_path)
    assert not list(bundle.glob("*.bin")), "members must not be copied into the bundle"

def test_tampered_member_fails_loudly(tmp_path):
    _, bundle, tab_file = _saved(tmp_path)
    tab_file.write_text("f2,tab", encoding="utf-8")      # swap the artifact
    with pytest.raises(EnsembleScorerError, match="SHA256"):
        EnsembleScorer.load(bundle, member_classes=STAND_INS)

def test_missing_member_reference_rejected(tmp_path):
    scorer = _scorer()
    with pytest.raises(EnsembleScorerError, match="cover every member"):
        scorer.save(tmp_path / "b", member_references={"tab": tmp_path / "x"})
