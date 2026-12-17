"""
tests/test_levels.py

The three levels a person sees (red / amber / none), the bundle's `serving.json`,
and the whole path from the model cache to a scored link, on the tiny bundle
of conftest.py.

Run with: pytest tests/test_levels.py
"""

import json
import math
import shutil

import pytest

from limnex_detector.model_files import MODEL_VERSION, download, members_dir
from limnex_detector.serving import LEVEL_VERDICTS, Level, PhishingScorer, ScoreStatus, SiteLevels
from limnex_detector.serving.registry import ServingInfo, load_serving_info

from conftest import AMBER_LINE, PLAIN, RED_LINE, RISKY


# --------------------------------------------------------------------------- #
# SiteLevels                                                                  #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("probability, level", [
    (0.0, Level.NONE), (0.2999, Level.NONE),
    (0.3, Level.AMBER), (0.6999, Level.AMBER),
    (0.7, Level.RED), (1.0, Level.RED),
])
def test_each_probability_falls_in_one_level(probability, level):
    assert SiteLevels(amber=0.3, red=0.7).level(probability) is level


@pytest.mark.parametrize("amber, red", [
    (0.8, 0.7),                 # amber above red
    (-0.1, 0.7), (0.3, 1.5),    # not probabilities
    (math.nan, 0.7), (0.3, math.inf),
])
def test_impossible_lines_are_refused(amber, red):
    with pytest.raises(ValueError):
        SiteLevels(amber=amber, red=red)


def test_the_words_never_say_safe():
    assert LEVEL_VERDICTS[Level.RED] == "Likely phishing"
    assert LEVEL_VERDICTS[Level.AMBER] == "Suspicious, be careful"
    assert LEVEL_VERDICTS[Level.NONE] == "No warning signs found"
    assert not any("safe" in words.lower() for words in LEVEL_VERDICTS.values())


# --------------------------------------------------------------------------- #
# serving.json                                                                #
# --------------------------------------------------------------------------- #

def _info(tmp_path, data):
    (tmp_path / "serving.json").write_text(json.dumps(data), encoding="utf-8")
    return load_serving_info(tmp_path)


def test_no_serving_json_means_defaults(tmp_path):
    assert load_serving_info(tmp_path) == ServingInfo(feature_extractor="url", red_line=None)


def test_serving_json_is_read(tmp_path):
    info = _info(tmp_path, {"feature_extractor": "site_split", "levels": {"red": 0.65}})
    assert info == ServingInfo(feature_extractor="site_split", red_line=0.65)


def test_an_unknown_feature_reading_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown feature_extractor"):
        _info(tmp_path, {"feature_extractor": "something_else"})


@pytest.mark.parametrize("red", [-0.1, 1.01, "nan"])
def test_a_red_line_outside_zero_to_one_is_refused(tmp_path, red):
    with pytest.raises(ValueError, match="levels.red"):
        _info(tmp_path, {"levels": {"red": red}})


# --------------------------------------------------------------------------- #
# end to end: cache -> PhishingScorer -> levels                               #
# --------------------------------------------------------------------------- #

@pytest.fixture
def ready_cache(packaged_tiny, model_cache, fake_hub):
    download(MODEL_VERSION, log=lambda _: None)
    return packaged_tiny


def test_the_scorer_loads_from_the_cache_and_marks_each_link_with_its_level(ready_cache):
    scorer = PhishingScorer.load(version=MODEL_VERSION)
    assert scorer.model_version == MODEL_VERSION
    lines = SiteLevels(amber=AMBER_LINE, red=RED_LINE)
    results = scorer.score_batch(RISKY + PLAIN + ["not a link at all"], include_explanation=True)
    for result in results[:-1]:
        assert result.status is ScoreStatus.SCORED
        assert result.level == lines.level(result.probability).value
        assert result.decision == (result.probability >= AMBER_LINE)
        assert set(result.member_scores) == {"rf", "cb", "cnn", "t"}
    assert results[-1].status is ScoreStatus.INVALID and results[-1].level is None
    assert results[0].as_dict()["level"] == results[0].level


def test_the_site_split_reading_named_in_serving_json_is_used(ready_cache):
    from limnex_detector.feature_engineering.site_split_extractor import SiteSplitURLExtractor

    scorer = PhishingScorer.load(version=MODEL_VERSION, with_explanation=False)
    assert isinstance(scorer._extractor, SiteSplitURLExtractor)


def test_one_link_scores_the_same_every_time(ready_cache):
    scorer = PhishingScorer.load(version=MODEL_VERSION, with_explanation=False)
    first = scorer.score(RISKY[0]).probability
    assert all(scorer.score(RISKY[0]).probability == first for _ in range(3))


def test_an_allow_listed_link_has_no_level_above_none(ready_cache):
    scorer = PhishingScorer.load(version=MODEL_VERSION, with_explanation=False)
    domain = sorted(scorer._allowlist._domains)[0]
    result = scorer.score(f"https://{domain}/")
    assert result.decision_source == "allowlist" and result.level == Level.NONE.value


def test_a_member_file_changed_after_download_is_refused_at_load(ready_cache):
    from limnex_detector.ensemble.ensemble_scorer import EnsembleScorerError

    target = members_dir() / ready_cache.members["cb"].name
    target.write_bytes(target.read_bytes() + b"\0")
    with pytest.raises(EnsembleScorerError, match="SHA256 verification"):
        PhishingScorer.load(version=MODEL_VERSION)


def test_a_bundle_without_a_red_line_has_no_levels(ready_cache, tmp_path):
    registry = tmp_path / "registry"
    shutil.copytree(ready_cache.registry, registry / "serving")
    shutil.copytree(members_dir(), registry / "candidate")
    (registry / "serving" / MODEL_VERSION / "serving.json").unlink()
    scorer = PhishingScorer.load(version=MODEL_VERSION, registry_dir=registry / "serving",
                                 with_explanation=False)
    assert scorer.score(RISKY[0]).level is None
