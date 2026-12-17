"""
ensemble/ensemble_scorer.py

EnsembleScorer: the LOADABLE form of a frozen rank-fusion ensemble
(frozen RF + CatBoost + CharCNN + CharTransformer with shrinkage weights):
the one object serving loads.

Reference-quantile rank fusion — the serving form of rank fusion:
    member score x  ->  quantile of x within that member's FROZEN
    reference distribution (its scores on the val fold the fusion was
    fit on), via searchsorted(sorted_ref, x, 'right') / len(ref)
    ->  weighted sum (shrinkage weights)  ->  isotonic  ->  P(phishing)

Why quantiles instead of within-set ranks: a single URL has no set to
rank within, and ranking within an incoming batch would make a URL's
score depend on its batch-mates. The frozen reference makes every score
well-defined for one URL, deterministic, and batch-independent — and the
reference distributions are FIRST-CLASS VERSIONED STATE of the bundle:
the same weights against different references is silently a different
model, so they are persisted and SHA-verified together with everything
else.

Persistence: a versioned bundle directory (the "registry entry"):
    ensemble_scorer.json   manifest (version, weights, threshold,
                           tabular columns, member paths + SHA256)
    references.npz         per-member sorted reference distributions
    calibrator.joblib      final isotonic
Members are stored BY REFERENCE (bundle-relative paths + SHA256, verified
at load): the member files are large and keep one canonical home (in this
package: the model cache, see limnex_detector.model_files).

No inference-time fault isolation (same reasoning as CalibratedEnsemble):
weights, references and calibrator are fit for the FULL member set; a
silently dropped member would produce a confidently wrong score.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd

from limnex_detector.core.url_normalization import DEFAULT_NORMALIZATION
from limnex_detector.models.base import BaseModel
from limnex_detector.models.views import COMPOSITE, select_view

SCORER_MANIFEST = "ensemble_scorer.json"
REFERENCES_FILE = "references.npz"
CALIBRATOR_FILE = "calibrator.joblib"
OVERRIDE_CALIBRATOR_FILE = "override_calibrator.joblib"


#: The member classes a bundle manifest may name, by the class path it records
#: (`<module>:<Class>`, module relative to this package). Anything else is refused:
#: a manifest never chooses which code gets imported.
MEMBER_CLASS_PATHS = frozenset({
    "models.tree_models:RandomForestModel",
    "models.tree_models:CatBoostModel",
    "models.deep_models:CharCNNModel",
    "models.deep_models:CharTransformerModel",
})
_PACKAGE = __name__.split(".")[0]


class EnsembleScorerError(RuntimeError):
    """Raised when the scorer cannot operate trustworthily."""


def _class_path(model: object) -> str:
    """`<module>:<Class>` with the module relative to this package, so a manifest
    reads the same whether the package is installed or not."""
    module = type(model).__module__
    if module.startswith(_PACKAGE + "."):
        module = module[len(_PACKAGE) + 1:]
    return f"{module}:{type(model).__qualname__}"


def _member_class(class_path: str, extra: Optional[Mapping[str, type]] = None) -> type:
    """The member class a manifest names: one of MEMBER_CLASS_PATHS, or a class the
    caller passed explicitly in `extra`. Anything else is refused."""
    if extra and class_path in extra:
        return extra[class_path]
    relative = class_path[len(_PACKAGE) + 1:] if class_path.startswith(_PACKAGE + ".") else class_path
    if relative not in MEMBER_CLASS_PATHS:
        raise EnsembleScorerError(f"the bundle names an unknown member class: {class_path!r}")
    module_name, qualname = relative.split(":")
    return getattr(importlib.import_module(f"{_PACKAGE}.{module_name}"), qualname)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reference_quantiles(sorted_reference: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """MIDRANK quantile of each score within the frozen reference:
    (count(ref < x) + count(ref <= x)) / 2 / n.

    Midrank -- not a right-continuous CDF -- because the fusion was FIT
    with average ranks (scipy rankdata), and members with heavily tied
    scores (the RF emits ~2k distinct vote fractions) land mid-tie-block
    under that convention. A right-CDF would push tied values to the TOP
    of their block, silently shifting the RF's contribution relative to
    how the weights and calibrator were fit (caught by the bundle build's
    verification gate)."""
    left = np.searchsorted(sorted_reference, scores, side="left")
    right = np.searchsorted(sorted_reference, scores, side="right")
    return (left + right) / 2.0 / sorted_reference.size


class EnsembleScorer(BaseModel):
    """BaseModel-conforming, loadable frozen rank-fusion ensemble."""

    supports_feature_importance = False   # serving artifact
    required_view = COMPOSITE             # mixed members need every view

    def __init__(
        self,
        members: Mapping[str, BaseModel],
        weights: Mapping[str, float],
        references: Mapping[str, np.ndarray],
        calibrator: object,
        operating_threshold: float,
        tabular_columns: Sequence[str],
        version: str,
        name: str = "ensemble_scorer",
        normalization: str = DEFAULT_NORMALIZATION,
        idn_abstain_members: Sequence[str] = (),
        idn_operating_threshold: float | None = None,
        override_member: str | None = None,
        override_calibrator: object | None = None,
        high_band: float | None = None,
    ) -> None:
        """Members arrive already fitted; references are each member's
        SORTED val-fold score distribution (asserted)."""
        keys = list(members)
        if not keys:
            raise ValueError("an ensemble needs at least one member.")
        if set(weights) != set(keys) or set(references) != set(keys):
            raise ValueError("members, weights and references must share keys.")
        total = float(sum(weights.values()))
        if total <= 0:
            raise ValueError("weights must sum to a positive value.")
        for key, ref in references.items():
            ref = np.asarray(ref, dtype=float)
            if ref.ndim != 1 or ref.size == 0:
                raise ValueError(f"reference for '{key}' must be a non-empty 1-D array.")
            if not np.all(np.diff(ref) >= 0):
                raise ValueError(f"reference for '{key}' must be sorted ascending.")

        self._member_keys = keys
        self._members: Dict[str, BaseModel] = dict(members)
        self._weights = {k: float(weights[k]) / total for k in keys}
        self._references = {k: np.asarray(references[k], dtype=float) for k in keys}
        self._calibrator = calibrator
        self._threshold = float(operating_threshold)
        self._tabular_columns = list(tabular_columns)
        self._version = str(version)
        self._name = name
        # Which shared URL transform this bundle's models were trained under
        # (core.url_normalization.NORMALIZERS key). Persisted so serving picks
        # the matching normalizer per-bundle -- versions coexist without skew.
        self._normalization = str(normalization)
        # v3.6 IDN handling: the deep char members are OUT-OF-DISTRIBUTION on
        # punycode hosts (they never trained on xn-- strings and flag many
        # legitimate IDNs). For an IDN host they ABSTAIN -- their rank-quantile
        # is forced to 0.5 (neutral) -- so the trees + confusable features decide,
        # and IDN rows use a separate operating point calibrated on legit IDNs.
        # Empty tuple (v3.4/v3.5) -> no abstention, single threshold: unchanged.
        bad = set(idn_abstain_members) - set(keys)
        if bad:
            raise ValueError(f"idn_abstain_members not in members: {sorted(bad)}")
        self._idn_abstain = tuple(idn_abstain_members)
        self._idn_threshold = (float(idn_operating_threshold)
                               if idn_operating_threshold is not None else self._threshold)
        # Confidence override (only in bundles that define one): final = max(calibrated fusion, the override
        # member's OWN calibrated probability) on rows where that member does not
        # abstain. None (v3.4-v3.7) -> the fusion alone: unchanged.
        if (override_member is None) != (override_calibrator is None):
            raise ValueError("override_member and override_calibrator go together.")
        if override_member is not None and override_member not in keys:
            raise ValueError(f"override_member '{override_member}' is not a member.")
        self._override_member = override_member
        self._override_calibrator = override_calibrator
        # The HIGH risk band's lower boundary, when the bundle fixes it (bundles with an override:
        # the 1%-FPR threshold). None -> the explanation layer's default.
        self._high_band = float(high_band) if high_band is not None else None
        self._is_fitted = True

    # ------------------------------------------------------------------ #
    # BaseModel surface                                                   #
    # ------------------------------------------------------------------ #

    @property
    def name(self) -> str:
        return self._name

    @property
    def version(self) -> str:
        return self._version

    @property
    def normalization(self) -> str:
        """Normalizer registry key this bundle was trained under (default
        'legacy' for pre-v3.5 bundles that predate the field)."""
        return self._normalization

    @property
    def operating_threshold(self) -> float:
        return self._threshold

    @property
    def idn_operating_threshold(self) -> float:
        """Operating threshold applied to IDN (punycode) hosts, where the deep
        members abstain. Equals `operating_threshold` when no member abstains."""
        return self._idn_threshold

    @property
    def idn_abstain_members(self) -> tuple:
        """Member keys that abstain (neutral vote) on IDN hosts."""
        return self._idn_abstain

    @property
    def override_member(self) -> str | None:
        """The member whose own calibrated probability can raise the fused one."""
        return self._override_member

    @property
    def high_band(self) -> float | None:
        """The HIGH risk band's lower boundary fixed by this bundle, if any."""
        return self._high_band

    @property
    def tabular_columns(self) -> List[str]:
        return list(self._tabular_columns)

    @property
    def weights(self) -> Dict[str, float]:
        return dict(self._weights)

    # -- Read-only explainability accessors (added for the Explanation Engine).
    # These expose already-stored state for post-scoring explanation; they do
    # NOT participate in and cannot alter any scoring computation.

    @property
    def references(self) -> Dict[str, np.ndarray]:
        """Each member's sorted reference distribution (read-only copy of the
        mapping; the arrays back the fusion quantiles)."""
        return dict(self._references)

    @property
    def members(self) -> Dict[str, BaseModel]:
        """The member models, keyed as in `weights` (read-only mapping copy).
        Explainability queries capabilities (shap_explainer, char_saliency)."""
        return dict(self._members)

    def _fit(self, X: pd.DataFrame, y: np.ndarray) -> None:
        raise NotImplementedError(
            "EnsembleScorer is assembled from frozen artifacts; "
            "it is not trained via fit()."
        )

    def member_scores(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Each member's raw P(phishing) on its declared view — also the
        explainability feed (per-model contribution)."""
        return {
            key: member.predict_proba(
                select_view(X, member.required_view, self._tabular_columns)
            )
            for key, member in self._members.items()
        }

    def _idn_host_mask(self, X: pd.DataFrame) -> np.ndarray:
        """Per-row: is the host an IDN (punycode) host? True where the (already-
        normalized) URL's host carries an `xn--` label. All-False when there is no
        url column or no abstaining member (so ASCII scoring is byte-unchanged)."""
        if not self._idn_abstain or "url" not in getattr(X, "columns", []):
            return np.zeros(len(X), dtype=bool)
        from urllib.parse import urlsplit
        from limnex_detector.core.url_normalization import for_parsing
        out = np.zeros(len(X), dtype=bool)
        for i, u in enumerate(X["url"].astype(str).to_numpy()):
            host = urlsplit(for_parsing(u)).hostname or ""
            out[i] = "xn--" in host.lower()
        return out

    def idn_mask(self, X: pd.DataFrame) -> np.ndarray:
        """Read-only: the rows on which the abstaining members abstain."""
        return self._idn_host_mask(X)

    def fusion_probability(self, scores: Mapping[str, np.ndarray], idn: np.ndarray) -> np.ndarray:
        """The calibrated weighted fusion of raw member scores, before any override.
        On IDN hosts the abstaining members contribute a NEUTRAL 0.5 quantile."""
        fused = np.zeros(len(idn), dtype=float)
        for key in self._member_keys:
            q = reference_quantiles(self._references[key], scores[key])
            if key in self._idn_abstain and idn.any():
                q = q.copy()
                q[idn] = 0.5                      # deep abstains on OOD punycode
            fused += self._weights[key] * q
        return np.asarray(self._calibrator.predict(fused), dtype=float)

    def override_probability(self, scores: Mapping[str, np.ndarray], idn: np.ndarray):
        """The override member's own calibrated probability (NaN where it abstains),
        or None when the bundle has no override."""
        if self._override_member is None:
            return None
        p = np.array(self._override_calibrator.predict(scores[self._override_member]), dtype=float)
        if self._override_member in self._idn_abstain:
            p[idn] = np.nan
        return p

    def score_with_members(self, X: pd.DataFrame):
        """(calibrated probabilities, raw member scores) in ONE member pass —
        the serving path needs both, and a second pass would double the
        Transformer's inference cost. Raw member_scores are returned intact
        (abstention and override are fusion decisions, transparent to
        explainability)."""
        scores = self.member_scores(X)
        idn = self._idn_host_mask(X)
        proba = self.fusion_probability(scores, idn)
        override = self.override_probability(scores, idn)
        if override is not None:
            proba = np.where(np.isnan(override), proba, np.maximum(proba, override))
        return proba, scores

    def _predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.score_with_members(X)[0]

    def decide(self, probabilities: np.ndarray, X: pd.DataFrame | None = None) -> np.ndarray:
        """Operating-point decision. IDN hosts (where the deep members abstained)
        use `idn_operating_threshold`; every other row uses the frozen threshold.
        Without `X`, or with no abstaining member, the single threshold applies —
        so v3.4/v3.5 behaviour is unchanged."""
        probabilities = np.asarray(probabilities)
        if X is None or not self._idn_abstain or self._idn_threshold == self._threshold:
            return probabilities >= self._threshold
        thr = np.full(len(probabilities), self._threshold, dtype=float)
        thr[self._idn_host_mask(X)] = self._idn_threshold
        return probabilities >= thr

    # ------------------------------------------------------------------ #
    # Persistence — a versioned bundle directory                          #
    # ------------------------------------------------------------------ #

    def save(
        self,
        path: Union[str, Path],
        member_references: Mapping[str, Union[str, Path]],
    ) -> None:
        """
        Writes the versioned bundle into `path`. Members are stored BY
        REFERENCE only: `member_references` must name the exact frozen
        artifact file each member was loaded from (SHA256-pinned; load()
        verifies). Copying is refused by design — frozen artifacts keep
        one canonical home.
        """
        missing = set(self._member_keys) - set(member_references)
        if missing:
            raise EnsembleScorerError(
                f"member_references must cover every member; missing {sorted(missing)}."
            )
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)

        members_meta = []
        for key in self._member_keys:
            source = Path(member_references[key])
            if not source.is_file():
                raise EnsembleScorerError(
                    f"member reference for '{key}' does not exist: {source}"
                )
            member = self._members[key]
            members_meta.append({
                "key": key,
                "name": member.name,
                "class_path": _class_path(member),
                "file": os.path.relpath(source, directory).replace("\\", "/"),
                "sha256": _sha256(source),
                "weight": self._weights[key],
                "required_view": member.required_view,
            })

        np.savez_compressed(directory / REFERENCES_FILE,
                            **{k: self._references[k] for k in self._member_keys})
        joblib.dump(self._calibrator, directory / CALIBRATOR_FILE)

        manifest = {
            "version": self._version,
            "name": self._name,
            "normalization": self._normalization,
            "operating_threshold": self._threshold,
            "idn_abstain_members": list(self._idn_abstain),
            "idn_operating_threshold": self._idn_threshold,
            "tabular_columns": self._tabular_columns,
            "members": members_meta,
            "references_file": REFERENCES_FILE,
            "references_sha256": _sha256(directory / REFERENCES_FILE),
            "calibrator_file": CALIBRATOR_FILE,
            "calibrator_sha256": _sha256(directory / CALIBRATOR_FILE),
        }
        # Written only when set, so v3.4-v3.7 manifests are unchanged byte for byte.
        if self._override_member is not None:
            joblib.dump(self._override_calibrator, directory / OVERRIDE_CALIBRATOR_FILE)
            manifest["override"] = {
                "member": self._override_member,
                "calibrator_file": OVERRIDE_CALIBRATOR_FILE,
                "calibrator_sha256": _sha256(directory / OVERRIDE_CALIBRATOR_FILE),
            }
        if self._high_band is not None:
            manifest["risk_bands"] = {"high": self._high_band}
        (directory / SCORER_MANIFEST).write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Union[str, Path], verify_integrity: bool = True,
             member_classes: Optional[Mapping[str, type]] = None) -> "EnsembleScorer":
        """Reconstructs the scorer from a bundle directory; verifies the
        SHA256 of every member file, the references and the calibrator
        (a silently swapped artifact must fail loudly).

        Member classes are resolved from MEMBER_CLASS_PATHS; `member_classes`
        adds classes by class path (for stand-in members in tests)."""
        directory = Path(path)
        manifest = json.loads((directory / SCORER_MANIFEST).read_text("utf-8"))

        members: Dict[str, BaseModel] = {}
        weights: Dict[str, float] = {}
        for meta in manifest["members"]:
            member_path = (directory / meta["file"]).resolve()
            if not member_path.is_file():
                raise EnsembleScorerError(
                    f"member '{meta['key']}' is missing: {member_path}"
                )
            if verify_integrity and _sha256(member_path) != meta["sha256"]:
                raise EnsembleScorerError(
                    f"member '{meta['key']}' failed SHA256 verification: {member_path}"
                )
            member_cls = _member_class(meta["class_path"], member_classes)
            members[meta["key"]] = member_cls.load(member_path)
            weights[meta["key"]] = meta["weight"]

        for artifact, recorded in (("references_file", "references_sha256"),
                                   ("calibrator_file", "calibrator_sha256")):
            file_path = directory / manifest[artifact]
            if verify_integrity and _sha256(file_path) != manifest[recorded]:
                raise EnsembleScorerError(
                    f"{manifest[artifact]} failed SHA256 verification."
                )

        with np.load(directory / manifest["references_file"]) as bundle:
            references = {k: bundle[k] for k in bundle.files}
        calibrator = joblib.load(directory / manifest["calibrator_file"])

        override = manifest.get("override")
        override_calibrator = None
        if override is not None:
            file_path = directory / override["calibrator_file"]
            if verify_integrity and _sha256(file_path) != override["calibrator_sha256"]:
                raise EnsembleScorerError(
                    f"{override['calibrator_file']} failed SHA256 verification."
                )
            override_calibrator = joblib.load(file_path)

        return cls(
            members=members,
            weights=weights,
            references=references,
            calibrator=calibrator,
            operating_threshold=manifest["operating_threshold"],
            tabular_columns=manifest["tabular_columns"],
            version=manifest["version"],
            name=manifest["name"],
            normalization=manifest.get("normalization", DEFAULT_NORMALIZATION),
            idn_abstain_members=manifest.get("idn_abstain_members", ()),
            idn_operating_threshold=manifest.get("idn_operating_threshold"),
            override_member=override["member"] if override is not None else None,
            override_calibrator=override_calibrator,
            high_band=manifest.get("risk_bands", {}).get("high"),
        )
