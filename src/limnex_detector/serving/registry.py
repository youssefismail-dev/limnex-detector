"""
serving/registry.py

Minimal model registry: a DIRECTORY CONVENTION, not a service.

    <registry>/<version>/     one loadable EnsembleScorer bundle
                              (manifest + references + calibrator + serving.json)

The default registry is the model cache (limnex_detector.model_files): the
packaged bundle is copied there, next to the downloaded member files. Every
bundle is immutable and SHA-verified by EnsembleScorer.load, so switching
versions can never silently mix state.

`serving.json` holds what the fusion manifest does not: which feature reading
the bundle's tree members were trained with, and the line of the red level
(serving/levels.py). A bundle without it is read with `URLExtractor` and has
no levels.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

from limnex_detector.ensemble.ensemble_scorer import SCORER_MANIFEST

#: Per-bundle serving facts (next to the manifest).
SERVING_INFO = "serving.json"

#: The feature readings a bundle may declare (`feature_extractor`).
FEATURE_EXTRACTORS = ("url", "site_split")


def default_registry_dir() -> Path:
    """The model cache's registry (see limnex_detector.model_files)."""
    from limnex_detector.model_files import registry_dir
    return registry_dir()


def resolve_bundle(version: str, registry_dir: Union[str, Path, None] = None) -> Path:
    """Path of the bundle directory for `version`; raises with the list of
    available versions if it does not exist (fail loudly, help the caller)."""
    root = Path(registry_dir) if registry_dir is not None else default_registry_dir()
    bundle = root / version
    if not (bundle / SCORER_MANIFEST).is_file():
        raise FileNotFoundError(
            f"no serving bundle for version {version!r} under {root} "
            f"(available: {list_versions(root) or 'none'})."
        )
    return bundle


def list_versions(registry_dir: Union[str, Path, None] = None) -> List[str]:
    """Versions with a complete bundle manifest, sorted."""
    root = Path(registry_dir) if registry_dir is not None else default_registry_dir()
    if not root.is_dir():
        return []
    return sorted(
        entry.name for entry in root.iterdir()
        if entry.is_dir() and (entry / SCORER_MANIFEST).is_file()
    )


@dataclass(frozen=True)
class ServingInfo:
    """What a bundle needs at serving time beyond its fusion manifest."""

    feature_extractor: str = "url"
    red_line: Optional[float] = None


def load_serving_info(bundle: Union[str, Path]) -> ServingInfo:
    """Read `serving.json` from a bundle (defaults when absent). Fails loudly on an
    unknown feature reading or a red line outside [0, 1]."""
    path = Path(bundle) / SERVING_INFO
    if not path.is_file():
        return ServingInfo()
    data = json.loads(path.read_text(encoding="utf-8"))
    extractor = data.get("feature_extractor", "url")
    if extractor not in FEATURE_EXTRACTORS:
        raise ValueError(f"{path}: unknown feature_extractor {extractor!r} "
                         f"(known: {', '.join(FEATURE_EXTRACTORS)}).")
    red = data.get("levels", {}).get("red")
    if red is not None:
        red = float(red)
        if not (math.isfinite(red) and 0.0 <= red <= 1.0):
            raise ValueError(f"{path}: levels.red must be a probability, got {red!r}.")
    return ServingInfo(feature_extractor=extractor, red_line=red)
