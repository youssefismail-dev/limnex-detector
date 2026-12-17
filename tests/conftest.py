"""
tests/conftest.py

A tiny, real serving bundle for end-to-end tests: the same four member classes as the
released model (random forest, CatBoost, char CNN, char Transformer), but small and
trained on a few invented links in seconds. Its scores mean nothing; it exercises the
download, verification, loading and scoring paths exactly as the real bundle does.

Layout (as in the model cache):

    <root>/serving/<version>/   ensemble_scorer.json, references.npz, calibrator.joblib, serving.json
    <root>/candidate/           the four member files
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from limnex_detector.model_files import MODEL_VERSION

#: The member file names the released bundle uses.
MEMBER_FILES = {
    "rf": "member_0_random_forest.bin",
    "cb": "member_1_catboost.bin",
    "cnn": "cnn_s1337_char_cnn.pt",
    "t": "transformer_s2026_char_transformer.pt",
}

#: Invented links only (reserved names: .test, .example, example.com).
RISKY = [
    "example-bank-login.test/verify-account", "secure-example-pay.test/login?session=1",
    "account-update.example-bank.test/confirm", "example-wallet-verify.test/signin.php",
    "login-example-mail.test/reset/password", "verify.example-shop.test/billing/update",
    "example-bank.test.secure-login.test/auth", "update-example-account.test/verify?id=42",
    "example-paybox-support.test/unlock", "signin-example-cloud.test/session/verify",
    "my-sample-site.pages.dev/login/verify", "x1y2.example-host.test/secure/update",
]
PLAIN = [
    "www.example.com/start", "example.com/about", "docs.example.org/guide/intro",
    "www.example.net/news/2024", "shop.example.com/products/shoes", "example.org/contact",
    "blog.example.com/posts/hello", "www.example.com/help", "news.example.net/world",
    "example.com/search?q=books", "cdn.example.org/img/logo.png", "www.example.org/home",
]
RED_LINE = 0.7
AMBER_LINE = 0.3


@dataclass
class TinyBundle:
    root: Path
    version: str
    bundle: Path
    members: Dict[str, Path]

    @property
    def registry(self) -> Path:
        return self.root / "serving"


def build_tiny_bundle(root: Path, version: str = MODEL_VERSION) -> TinyBundle:
    import torch
    from sklearn.isotonic import IsotonicRegression

    from limnex_detector.core.url_normalization import NORMALIZERS
    from limnex_detector.ensemble.ensemble_scorer import EnsembleScorer, reference_quantiles
    from limnex_detector.feature_engineering.site_split_extractor import SiteSplitURLExtractor
    from limnex_detector.models.deep_models import CharCNNModel, CharTransformerModel
    from limnex_detector.models.tree_models import CatBoostModel, RandomForestModel
    from limnex_detector.models.views import select_view

    normalize = NORMALIZERS["strip_scheme_idn_path"]
    urls: List[str] = [normalize(u) for u in RISKY + PLAIN]
    y = np.array([1] * len(RISKY) + [0] * len(PLAIN))
    extractor = SiteSplitURLExtractor()
    feats = pd.concat([extractor.extract(u) for u in urls], ignore_index=True)
    columns = list(feats.columns)

    rf = RandomForestModel(n_estimators=5, n_jobs=1).fit(feats, y)
    cb = CatBoostModel(iterations=10, depth=3).fit(feats, y)
    torch.manual_seed(11)
    cnn = CharCNNModel(arch={"embed_dim": 8, "num_filters": 4, "kernel_sizes": (3, 5),
                             "fc_dim": 8, "dropout_pooled": 0.0, "dropout_fc": 0.0},
                       config={"batch_size": 7})
    tr = CharTransformerModel(arch={"d_model": 16, "n_layers": 1, "n_heads": 2, "ffn_dim": 16,
                                    "dropout_embed": 0.0, "dropout_block": 0.0, "max_positions": 161},
                              config={"batch_size": 5})
    for model in (cnn, tr):
        model._net = model._build_net(model._encoder.vocab_size, model._arch)
        model._net.eval()
        model._is_fitted = True

    candidate = root / "candidate"
    candidate.mkdir(parents=True, exist_ok=True)
    paths = {key: candidate / name for key, name in MEMBER_FILES.items()}
    for key, model in (("rf", rf), ("cb", cb), ("cnn", cnn), ("t", tr)):
        model.save(paths[key])
    members = {"rf": RandomForestModel.load(paths["rf"]), "cb": CatBoostModel.load(paths["cb"]),
               "cnn": CharCNNModel.load(paths["cnn"]), "t": CharTransformerModel.load(paths["t"])}

    composite = feats.copy()
    composite.insert(0, "url", urls)
    raw = {k: m.predict_proba(select_view(composite, m.required_view, columns)) for k, m in members.items()}
    references = {k: np.sort(v) for k, v in raw.items()}
    weights = {"rf": 0.125, "cb": 0.2, "cnn": 0.525, "t": 0.15}
    fused = sum(weights[k] * reference_quantiles(references[k], raw[k]) for k in weights)
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(fused, y)

    ensemble = EnsembleScorer(
        members=members, weights=weights, references=references, calibrator=calibrator,
        operating_threshold=AMBER_LINE, tabular_columns=columns, version=version,
        normalization="strip_scheme_idn_path",
    )
    bundle = root / "serving" / version
    ensemble.save(bundle, member_references=paths)
    (bundle / "serving.json").write_text(json.dumps(
        {"feature_extractor": "site_split", "levels": {"red": RED_LINE}}), encoding="utf-8")
    return TinyBundle(root=root, version=version, bundle=bundle, members=paths)


@pytest.fixture(scope="session")
def tiny_bundle(tmp_path_factory) -> TinyBundle:
    """One tiny bundle per test session (read-only: copy before changing it)."""
    return build_tiny_bundle(tmp_path_factory.mktemp("tiny-bundle"))


@pytest.fixture
def model_cache(tmp_path, monkeypatch):
    """An empty model cache folder, selected through the environment variable."""
    from limnex_detector.model_files import CACHE_ENV

    cache = tmp_path / "cache"
    monkeypatch.setenv(CACHE_ENV, str(cache))
    return cache


@pytest.fixture
def packaged_tiny(tiny_bundle, monkeypatch):
    """The tiny bundle stands in for the bundle shipped in the package."""
    from limnex_detector import model_files

    monkeypatch.setattr(model_files, "PACKAGED_BUNDLES", tiny_bundle.registry)
    return tiny_bundle


@pytest.fixture
def fake_hub(tiny_bundle, monkeypatch):
    """Replaces huggingface_hub.hf_hub_download with a copy from the tiny bundle's members.
    `fake_hub.calls` records each request; `fake_hub.corrupt` names files served with wrong bytes."""
    import shutil

    import huggingface_hub

    class Hub:
        calls: List[dict] = []
        corrupt: set = set()

    hub = Hub()
    hub.calls, hub.corrupt = [], set()
    by_name = {path.name: path for path in tiny_bundle.members.values()}

    def hf_hub_download(repo_id, filename, repo_type=None, revision=None, local_dir=None,
                        force_download=False, token=None, **_):
        hub.calls.append({"repo_id": repo_id, "filename": filename, "repo_type": repo_type,
                          "revision": revision, "token": token})
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if filename in hub.corrupt:
            target.write_bytes(b"not the model file")
        else:
            shutil.copyfile(by_name[filename], target)
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    return hub
