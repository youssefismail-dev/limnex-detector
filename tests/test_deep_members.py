"""
tests/test_deep_members.py

The two character-sequence members (models/deep_models.py) as this package uses them:
load-only, CPU, the same scores after a save/load round trip and whatever the batch
size, and only the four known member classes are ever loaded from a bundle.

Run with: pytest tests/test_deep_members.py
"""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from limnex_detector.ensemble.ensemble_scorer import EnsembleScorer, EnsembleScorerError
from limnex_detector.models.char_encoding import URLCharEncoder
from limnex_detector.models.deep_models import CharCNNModel, CharTransformerModel

from conftest import PLAIN, RISKY

URLS = pd.DataFrame({"url": RISKY + PLAIN + ["x" * 400, "例え.jp/パス"]})
FAMILIES = [("cnn", CharCNNModel), ("t", CharTransformerModel)]


@pytest.mark.parametrize("key, cls", FAMILIES)
def test_a_saved_member_scores_the_same_after_loading(tiny_bundle, tmp_path, key, cls):
    model = cls.load(tiny_bundle.members[key])
    before = model.predict_proba(URLS)
    model.save(tmp_path / "again.pt")
    after = cls.load(tmp_path / "again.pt").predict_proba(URLS)
    assert before.shape == (len(URLS),) and np.all((before >= 0) & (before <= 1))
    assert np.array_equal(before, after)


@pytest.mark.parametrize("key, cls", FAMILIES)
def test_the_batch_size_does_not_change_the_scores(tiny_bundle, key, cls):
    model = cls.load(tiny_bundle.members[key])
    reference = model.predict_proba(URLS)
    for batch_size in (1, 3, 1000):
        model._batch_size = batch_size
        np.testing.assert_allclose(model.predict_proba(URLS), reference, rtol=0, atol=1e-6)


@pytest.mark.parametrize("key, cls", FAMILIES)
def test_members_are_load_only(tiny_bundle, key, cls):
    model = cls.load(tiny_bundle.members[key])
    with pytest.raises(NotImplementedError, match="load-only"):
        model.fit(URLS, np.zeros(len(URLS), dtype=int))


@pytest.mark.parametrize("key, cls", FAMILIES)
def test_the_url_view_is_required(tiny_bundle, key, cls):
    model = cls.load(tiny_bundle.members[key])
    with pytest.raises(ValueError, match="'url' view"):
        model.predict_proba(pd.DataFrame({"length": [1.0]}))


def test_the_encoder_round_trips_through_its_manifest():
    encoder = URLCharEncoder()
    again = URLCharEncoder.from_manifest(json.loads(json.dumps(encoder.to_manifest())))
    for url in RISKY[:3] + ["x" * 400]:
        assert np.array_equal(encoder.encode(url), again.encode(url))
    assert encoder.encode("x" * 400).shape == (encoder.max_len,)


def test_a_bundle_naming_another_class_is_refused(tiny_bundle, tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(tiny_bundle.root, root)
    manifest_path = root / "serving" / tiny_bundle.version / "ensemble_scorer.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["members"][0]["class_path"] = "os:system"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(EnsembleScorerError, match="unknown member class"):
        EnsembleScorer.load(root / "serving" / tiny_bundle.version)


def test_the_tiny_bundle_loads_with_the_four_known_classes(tiny_bundle):
    ensemble = EnsembleScorer.load(tiny_bundle.bundle)
    assert list(ensemble.weights) == ["rf", "cb", "cnn", "t"]
