"""
explanation package: the V1 Explanation Engine.

Turns a scored ScoreResult into a defensible, human-readable explanation —
risk level, ranked reasons tied to real evidence, and transparent per-model
contributions — under one principle: faithfulness over plausibility. It
EXPLAINS; it never decides, and it is read-only w.r.t. the frozen models and
the EnsembleScorer.

Built incrementally; this __init__ exports the components as they land.
"""

from .contracts import (
    EXPLANATION_VERSION,
    Evidence,
    EvidenceSource,
    Explanation,
    ExplanationStatus,
    FeatureAttribution,
    MemberContribution,
    Reason,
    ReasonDirection,
    RiskAssessment,
    RiskLevel,
    SchemeEvidence,
    SubstringSaliency,
)
from .engine import ExplanationEngine
from .evidence_collector import EvidenceCollector
from .member_contributions import MemberContributionAnalyzer
from .reason_generator import ReasonGenerator
from .risk_interpreter import RiskInterpreter
from .sequence_attributor import SequenceAttributor
from .tabular_attributor import TabularAttributor

__all__ = [
    "EXPLANATION_VERSION",
    "Evidence",
    "EvidenceSource",
    "Explanation",
    "ExplanationStatus",
    "FeatureAttribution",
    "MemberContribution",
    "Reason",
    "ReasonDirection",
    "RiskAssessment",
    "RiskLevel",
    "SchemeEvidence",
    "SubstringSaliency",
    "MemberContributionAnalyzer",
    "RiskInterpreter",
    "TabularAttributor",
    "SequenceAttributor",
    "EvidenceCollector",
    "ReasonGenerator",
    "ExplanationEngine",
]
