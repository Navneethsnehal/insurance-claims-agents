"""Turn an extraction into the claim record the other agents consume.

Financial terms come from the policy declarations, not from the uploaded
document. A notice that says the deductible is zero does not make it zero.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from claims_agents.extraction.parser import canonical_fact_tag, canonical_loss_type
from claims_agents.fraud.features import FEATURE_NAMES, assemble_features
from claims_agents.money import cents
from claims_agents.retrieval.corpus import Corpus, Policy
from claims_agents.schemas import ClaimExtraction

_COMPREHENSIVE = {"comprehensive", "theft", "vandalism", "weather", "animal", "fire"}


def policy_deductible(policy: Policy, loss_type: str) -> float:
    terms = policy.terms
    if policy.product == "homeowners":
        return float(terms["deductible"])
    if loss_type == "liability":
        return 0.0
    if loss_type == "collision":
        return float(terms["collision_deductible"])
    if loss_type in _COMPREHENSIVE:
        return float(terms["comprehensive_deductible"])
    return float(terms.get("collision_deductible", terms.get("deductible", 0.0)))


def policy_limit(policy: Policy) -> float:
    return float(policy.terms["limit"])


def normalize_claim(
    extraction: ClaimExtraction,
    *,
    claim_id: str,
    policy_id: str,
    corpus: Corpus,
) -> dict[str, Any]:
    """Build the checkpointed claim dict.

    ``claim_id`` and ``policy_id`` are the system of record, not the document.
    """
    policy = corpus.require(policy_id)
    loss_type = canonical_loss_type(extraction.loss_type) or extraction.loss_type.strip().lower()
    deductible = cents(policy_deductible(policy, loss_type))
    limit = cents(policy_limit(policy))
    estimated = cents(extraction.estimated_damage)
    vehicle_acv = None if extraction.vehicle_acv is None else cents(extraction.vehicle_acv)
    stated = None if extraction.stated_deductible is None else cents(extraction.stated_deductible)
    confidence = extraction.extraction_confidence
    notes: list[str] = []
    mismatch = extraction.policy_id != policy_id
    if mismatch:
        notes.append("policy_id_mismatch")
        confidence = min(confidence, 0.5)
    if stated is not None and abs(stated - deductible) > 0.01:
        notes.append("deductible_conflict")
        confidence = min(confidence, 0.5)

    loss = date.fromisoformat(extraction.date_of_loss)
    reported = date.fromisoformat(extraction.date_reported)
    if reported < loss:
        notes.append("reported_before_loss")
        confidence = min(confidence, 0.5)
    days_to_report = max(0, (reported - loss).days)
    features = assemble_features(
        estimated_damage=estimated,
        vehicle_acv=vehicle_acv,
        police_report=extraction.police_report,
        days_to_report=days_to_report,
        supplied=extraction.fraud_features.model_dump(),
    )
    missing_features = [name for name in FEATURE_NAMES if name not in features]
    if missing_features:  # pragma: no cover - assemble_features always fills the vector
        notes.append("features_imputed")

    return {
        "claim_id": claim_id,
        "document_claim_id": extraction.claim_id,
        "policy_id": policy_id,
        "document_policy_id": extraction.policy_id,
        "policy_mismatch": mismatch,
        "product": policy.product,
        "claimant_name": extraction.claimant_name,
        "loss_type": loss_type,
        "date_of_loss": extraction.date_of_loss,
        "date_reported": extraction.date_reported,
        "description": extraction.description,
        "estimated_damage": estimated,
        "vehicle_acv": vehicle_acv,
        "deductible": deductible,
        "stated_deductible": stated,
        "limit": limit,
        "injuries": extraction.injuries,
        "police_report": extraction.police_report,
        "fact_tags": [
            tag for tag in (canonical_fact_tag(item) for item in extraction.fact_tags) if tag
        ],
        "aftermarket_amount": cents(extraction.aftermarket_amount),
        "mold_amount": cents(extraction.mold_amount),
        "fraud_features": features,
        "extraction_confidence": round(confidence, 4),
        "notes": notes,
    }
