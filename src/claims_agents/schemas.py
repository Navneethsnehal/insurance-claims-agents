"""Pydantic contracts shared by extraction, decisions, and the API.

Graph state stores ``model_dump()`` dictionaries so the LangGraph checkpointer
can serialize them. These models are the validation boundary.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

CoverageOutcome = Literal["covered", "excluded", "partial"]
Recommendation = Literal["pay", "deny", "partial_pay", "refer"]
FraudBand = Literal["low", "medium", "high"]


class FraudFeatureInput(BaseModel):
    """Internal-file features that do not come from the loss narrative."""

    policy_age_days: float = 400
    prior_claims_3y: float = 0
    late_night: float = 0
    attorney_involved: float = 0
    inconsistent_statements: float = 0
    prior_siu_referral: float = 0
    photo_count: float = 0
    witness_count: float = 0
    provider_repeat_count: float = 0
    repair_to_acv_ratio: float | None = None

    @field_validator(
        "policy_age_days",
        "prior_claims_3y",
        "late_night",
        "attorney_involved",
        "inconsistent_statements",
        "prior_siu_referral",
        "photo_count",
        "witness_count",
        "provider_repeat_count",
        "repair_to_acv_ratio",
    )
    @classmethod
    def _finite_feature(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not math.isfinite(value):
            raise ValueError("feature must be a finite number")
        return float(value)


class ClaimExtraction(BaseModel):
    """Structured notice of loss produced by the intake model."""

    claim_id: str
    policy_id: str
    claimant_name: str
    loss_type: str
    date_of_loss: str
    date_reported: str
    description: str
    estimated_damage: float
    vehicle_acv: float | None = None
    stated_deductible: float | None = None
    injuries: bool = False
    police_report: bool = False
    fact_tags: list[str] = Field(default_factory=list)
    aftermarket_amount: float = 0
    mold_amount: float = 0
    fraud_features: FraudFeatureInput = Field(default_factory=FraudFeatureInput)
    extraction_confidence: float = 1

    @field_validator("estimated_damage", "aftermarket_amount", "mold_amount")
    @classmethod
    def _non_negative_amount(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0:
            raise ValueError("amount must be a finite number >= 0")
        return float(value)

    @field_validator("vehicle_acv", "stated_deductible")
    @classmethod
    def _optional_amount(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not math.isfinite(value) or value < 0:
            raise ValueError("amount must be a finite number >= 0")
        return float(value)

    @field_validator("extraction_confidence")
    @classmethod
    def _unit_interval(cls, value: float) -> float:
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("confidence must be between 0 and 1")
        return float(value)

    @field_validator("date_of_loss", "date_reported")
    @classmethod
    def _iso_date(cls, value: str) -> str:
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError as exc:
            raise ValueError(f"invalid ISO date {value}") from exc


class Citation(BaseModel):
    clause_id: str
    title: str
    role: Literal["grant", "grant_overridden", "exclusion", "limit", "condition"]
    quote: str
    source: Literal["retrieval", "lookup"]


class CoverageDecision(BaseModel):
    outcome: CoverageOutcome
    citations: list[Citation]
    rationale: str
    covered_basis: float
    confidence: float
    retrieved_ids: list[str]


class RuleFlag(BaseModel):
    code: str
    weight: float
    detail: str


class FeatureContribution(BaseModel):
    feature: str
    value: float
    baseline: float
    delta: float
    direction: Literal["increases_risk", "decreases_risk", "neutral"]


class FraudAssessment(BaseModel):
    score: float
    model_score: float
    rule_score: float
    band: FraudBand
    flags: list[RuleFlag]
    explanations: list[FeatureContribution]


class PayoutEstimate(BaseModel):
    indemnity: float
    reserve: float
    deductible: float
    limit: float
    covered_basis: float
    rationale: str


class HumanDecision(BaseModel):
    decision: Literal["approve", "reject"]
    reviewer: str
    notes: str = ""


class DecisionMemo(BaseModel):
    claim_id: str
    recommendation: Recommendation
    outcome: str | None
    final_indemnity: float
    system_indemnity: float
    fraud_score: float | None
    fraud_band: str | None
    escalation_reasons: list[str]
    human_decision: HumanDecision | None
    citations: list[Citation]
    workflow_status: Literal["completed", "rejected", "needs_attention"]
    halt_reason: str | None
    narrative: str
