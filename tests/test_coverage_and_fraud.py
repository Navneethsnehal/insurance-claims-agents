from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier

from claims_agents.config import Settings
from claims_agents.coverage.engine import decide_coverage
from claims_agents.errors import FraudModelError
from claims_agents.extraction.normalize import normalize_claim
from claims_agents.extraction.parser import parse_fnol
from claims_agents.fraud.explain import explain_contributions
from claims_agents.fraud.features import FEATURE_NAMES, vectorize
from claims_agents.fraud.rules import apply_rules, rule_score
from claims_agents.fraud.score import FraudScorer, fraud_band
from claims_agents.fraud.train import load_bundle, precision_at_k, synthesize, train_and_save
from claims_agents.payout.estimator import estimate_payout
from claims_agents.retrieval.corpus import load_corpus
from claims_agents.retrieval.hybrid import HybridRetriever
from claims_agents.scenarios import scenarios


def _settings() -> Settings:
    return Settings(_env_file=None)


def _claim_for(claim_id: str, policy_id: str | None = None) -> dict[str, object]:
    scenario = next(item for item in scenarios() if item.claim_id == claim_id)
    parsed = parse_fnol(scenario.document())
    corpus = load_corpus(_settings().corpus_path)
    return normalize_claim(
        parsed,
        claim_id=scenario.claim_id,
        policy_id=policy_id or scenario.policy_id,
        corpus=corpus,
    )


def test_hybrid_search_ranks_the_racing_exclusion_first() -> None:
    corpus = load_corpus(_settings().corpus_path)
    retriever = HybridRetriever(corpus.clauses)
    hits = retriever.search(
        "informal street race speed contest collision",
        "POL-AUTO-STD",
        k=3,
    )
    assert hits[0].clause_id == "EXC-RACING"
    assert all(hit.policy_id == "POL-AUTO-STD" for hit in hits)


def test_search_does_not_cross_policies() -> None:
    corpus = load_corpus(_settings().corpus_path)
    retriever = HybridRetriever(corpus.clauses)
    hits = retriever.search("collision deductible", "POL-HO-STD", k=5)
    assert hits
    assert all(hit.policy_id == "POL-HO-STD" for hit in hits)
    assert "COV-COLL" not in {hit.clause_id for hit in hits}


def test_empty_query_returns_a_bounded_list() -> None:
    corpus = load_corpus(_settings().corpus_path)
    hits = HybridRetriever(corpus.clauses).search("...", "POL-AUTO-STD", k=2)
    assert len(hits) == 2


def test_coverage_outcomes_match_the_book() -> None:
    corpus = load_corpus(_settings().corpus_path)
    retriever = HybridRetriever(corpus.clauses)
    settings = _settings()
    for scenario in scenarios():
        claim = _claim_for(scenario.claim_id)
        decision = decide_coverage(claim, corpus, retriever, settings)
        assert decision["outcome"] == scenario.expected_outcome, scenario.claim_id
        cited = {item["clause_id"] for item in decision["citations"]}
        assert set(scenario.expected_citations).issubset(cited), scenario.claim_id
        for citation in decision["citations"]:
            clause = corpus.require(scenario.policy_id).clause(citation["clause_id"])
            assert clause is not None
            assert citation["quote"] in clause.text
        estimate = estimate_payout(claim, decision)
        assert estimate["indemnity"] == scenario.expected_indemnity


def test_indemnity_is_capped_by_the_limit_and_floored_at_zero() -> None:
    capped = estimate_payout(
        {"deductible": 500, "limit": 50000},
        {"outcome": "covered", "covered_basis": 80000, "confidence": 0.92},
    )
    assert capped["indemnity"] == 49500
    below = estimate_payout(
        {"deductible": 500, "limit": 50000},
        {"outcome": "covered", "covered_basis": 400, "confidence": 0.92},
    )
    assert below["indemnity"] == 0
    assert below["reserve"] == 0


def test_aftermarket_at_the_sublimit_stays_covered() -> None:
    claim = _claim_for("CLM-1008")
    claim["aftermarket_amount"] = 1000
    corpus = load_corpus(_settings().corpus_path)
    decision = decide_coverage(claim, corpus, HybridRetriever(corpus.clauses), _settings())
    assert decision["outcome"] == "covered"
    assert "EXC-AFTERMARKET" not in {item["clause_id"] for item in decision["citations"]}
    claim["aftermarket_amount"] = 1000.01
    partial = decide_coverage(claim, corpus, HybridRetriever(corpus.clauses), _settings())
    assert partial["outcome"] == "partial"
    assert partial["covered_basis"] == 7999.99


def test_mold_without_a_sudden_discharge_is_excluded() -> None:
    claim = _claim_for("CLM-1013")
    claim["fact_tags"] = ["mold"]
    corpus = load_corpus(_settings().corpus_path)
    decision = decide_coverage(claim, corpus, HybridRetriever(corpus.clauses), _settings())
    assert decision["outcome"] == "excluded"
    assert "EXC-MOLD" in {item["clause_id"] for item in decision["citations"]}


def test_mold_above_the_loss_does_not_make_a_negative_basis() -> None:
    claim = _claim_for("CLM-1013")
    claim["mold_amount"] = 20_000
    corpus = load_corpus(_settings().corpus_path)
    decision = decide_coverage(claim, corpus, HybridRetriever(corpus.clauses), _settings())
    assert decision["outcome"] == "partial"
    assert decision["covered_basis"] == 0
    assert estimate_payout(claim, decision)["indemnity"] == 0


def test_rule_boundaries() -> None:
    def features(**overrides: float) -> dict[str, float]:
        base = dict.fromkeys(FEATURE_NAMES, 0.0)
        base.update(overrides)
        return base

    quiet = apply_rules(features(policy_age_days=30, claim_amount=15000, days_to_report=45))
    assert {hit.code for hit in quiet}.isdisjoint({"early_high_value", "delayed_report"})
    fired = apply_rules(features(policy_age_days=29, claim_amount=15000, days_to_report=46))
    assert {hit.code for hit in fired} == {"early_high_value", "delayed_report"}

    assert "no_police_high_value" not in {
        hit.code for hit in apply_rules(features(police_report=0, claim_amount=19_999))
    }
    assert "no_police_high_value" in {
        hit.code for hit in apply_rules(features(police_report=0, claim_amount=20_000))
    }
    assert "no_police_high_value" not in {
        hit.code for hit in apply_rules(features(police_report=1, claim_amount=20_000))
    }

    low_damage = features(attorney_involved=1, repair_to_acv_ratio=0.249, claim_amount=10_000)
    assert "low_damage_attorney" in {hit.code for hit in apply_rules(low_damage)}
    at_ratio = features(attorney_involved=1, repair_to_acv_ratio=0.25, claim_amount=10_000)
    assert "low_damage_attorney" not in {hit.code for hit in apply_rules(at_ratio)}
    assert "repeat_provider" not in {
        hit.code for hit in apply_rules(features(provider_repeat_count=3))
    }
    assert "repeat_provider" in {hit.code for hit in apply_rules(features(provider_repeat_count=4))}


def test_liability_deductible_is_zero() -> None:
    from claims_agents.extraction.render import render_fnol

    document = render_fnol(
        claim_id="CLM-LIAB",
        policy_id="POL-AUTO-STD",
        claimant_name="Casey Brooks",
        loss_type="liability",
        date_of_loss="2024-06-12",
        date_reported="2024-06-12",
        estimated_damage=1800,
        description=(
            "The insured struck a mailbox while turning. No collision coverage is requested."
        ),
        fact_tags=(),
        features={"policy_age_days": 400},
        police_report=True,
    )
    parsed = parse_fnol(document)
    corpus = load_corpus(_settings().corpus_path)
    claim = normalize_claim(parsed, claim_id="CLM-LIAB", policy_id="POL-AUTO-STD", corpus=corpus)
    decision = decide_coverage(claim, corpus, HybridRetriever(corpus.clauses), _settings())
    estimate = estimate_payout(claim, decision)
    assert decision["outcome"] == "covered"
    assert claim["deductible"] == 0
    assert estimate["indemnity"] == 1800


def test_low_confidence_loads_the_reserve() -> None:
    estimate = estimate_payout(
        {"deductible": 500, "limit": 50000},
        {"outcome": "covered", "covered_basis": 2000, "confidence": 0.5},
    )
    assert estimate["indemnity"] == 1500
    assert estimate["reserve"] == 1725


def test_no_grant_for_homeowners_collision() -> None:
    claim = _claim_for("CLM-1001", policy_id="POL-HO-STD")
    corpus = load_corpus(_settings().corpus_path)
    decision = decide_coverage(claim, corpus, HybridRetriever(corpus.clauses), _settings())
    assert decision["outcome"] == "excluded"
    assert decision["confidence"] < 0.55


def test_rules_fire_on_prior_siu_and_stay_quiet_on_a_clean_file() -> None:
    noisy = _claim_for("CLM-1011")
    hits = apply_rules(noisy["fraud_features"])  # type: ignore[arg-type]
    assert rule_score(hits) >= 0.8
    assert "prior_siu" in {hit.code for hit in hits}
    clean = _claim_for("CLM-1001")
    assert apply_rules(clean["fraud_features"]) == []  # type: ignore[arg-type]


def test_notice_amounts_round_half_up() -> None:
    from claims_agents.extraction.render import render_fnol

    document = render_fnol(
        claim_id="CLM-CENT",
        policy_id="POL-AUTO-STD",
        claimant_name="Casey Brooks",
        loss_type="liability",
        date_of_loss="2024-06-12",
        date_reported="2024-06-12",
        estimated_damage=2.675,
        description="The insured struck a mailbox while turning out of a driveway.",
        fact_tags=(),
        features={"policy_age_days": 400},
        police_report=True,
    )
    parsed = parse_fnol(document)
    assert parsed.estimated_damage == 2.68
    corpus = load_corpus(_settings().corpus_path)
    claim = normalize_claim(parsed, claim_id="CLM-CENT", policy_id="POL-AUTO-STD", corpus=corpus)
    decision = decide_coverage(claim, corpus, HybridRetriever(corpus.clauses), _settings())
    estimate = estimate_payout(claim, decision)
    assert decision["outcome"] == "covered"
    assert claim["deductible"] == 0
    assert estimate["indemnity"] == 2.68
    assert estimate["reserve"] == 2.68


def test_non_finite_model_score_does_not_drop_the_rules() -> None:
    class _NanModel:
        def predict_proba(self, rows: np.ndarray) -> np.ndarray:
            del rows
            return np.array([[0.0, float("nan")]])

    features = dict.fromkeys(FEATURE_NAMES, 0.0)
    features["prior_siu_referral"] = 1.0
    features["claim_amount"] = 1_000.0
    scored = FraudScorer(_NanModel(), np.zeros(len(FEATURE_NAMES)), 0.65).assess(
        {"fraud_features": features}
    )
    assert scored["model_score"] == 1.0
    assert scored["score"] == 1.0
    assert scored["band"] == "high"
    assert "prior_siu" in {flag["code"] for flag in scored["flags"]}


def test_fraud_band_thresholds() -> None:
    assert fraud_band(0.2, 0.65) == "low"
    assert fraud_band(0.5, 0.65) == "medium"
    assert fraud_band(0.8, 0.65) == "high"


def test_precision_at_k_and_explanations() -> None:
    labels = np.array([1, 1, 0, 0], dtype=np.int64)
    scores = np.array([0.9, 0.2, 0.8, 0.1], dtype=np.float64)
    assert precision_at_k(labels, scores, 2) == 0.5
    features, target = synthesize(300, seed=7, fraud_rate=0.3, label_noise=0.0)
    model = GradientBoostingClassifier(random_state=0, n_estimators=20, max_depth=2)
    model.fit(features, target)
    baseline = np.median(features, axis=0)
    rows = explain_contributions(model, features[0], baseline, FEATURE_NAMES)
    assert {row["feature"] for row in rows} == set(FEATURE_NAMES)
    mapping = {name: float(features[0][index]) for index, name in enumerate(FEATURE_NAMES)}
    vector = vectorize(mapping)
    scored = FraudScorer(model, baseline, 0.65).assess(
        {"fraud_features": {name: float(vector[index]) for index, name in enumerate(FEATURE_NAMES)}}
    )
    assert 0 <= scored["score"] <= 1
    assert scored["explanations"]


def _saved_bundle(**overrides: object) -> dict[str, object]:
    bundle: dict[str, object] = {
        "model": object(),
        "feature_names": list(FEATURE_NAMES),
        "baseline": [0.0] * len(FEATURE_NAMES),
    }
    bundle.update(overrides)
    return bundle


def test_load_bundle_reads_without_writing(tmp_path: Path) -> None:
    model_path = tmp_path / "models" / "fraud_gbm.joblib"
    model_path.parent.mkdir()
    joblib.dump(_saved_bundle(metrics={"roc_auc": 0.9}), model_path)
    sentinel = tmp_path / "fraud" / "test.csv"
    sentinel.parent.mkdir()
    sentinel.write_text("do-not-touch\n", encoding="utf-8")

    bundle = load_bundle(model_path)

    assert bundle["feature_names"] == list(FEATURE_NAMES)
    assert sentinel.read_text(encoding="utf-8") == "do-not-touch\n"
    assert not model_path.with_suffix(".metrics.json").exists()
    assert not (tmp_path / "fraud" / "train.csv").exists()


def test_bad_fraud_model_is_not_retrained(tmp_path: Path) -> None:
    missing = tmp_path / "missing.joblib"
    with pytest.raises(FraudModelError, match="not found"):
        load_bundle(missing)
    assert list(tmp_path.iterdir()) == []

    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"not-a-joblib")
    with pytest.raises(FraudModelError, match="could not be read"):
        load_bundle(corrupt)
    assert corrupt.read_bytes() == b"not-a-joblib"

    not_a_dict = tmp_path / "list.joblib"
    joblib.dump(["nope"], not_a_dict)
    before = not_a_dict.read_bytes()
    with pytest.raises(FraudModelError, match="must be a dict"):
        load_bundle(not_a_dict)
    assert not_a_dict.read_bytes() == before

    mismatched = tmp_path / "features.joblib"
    joblib.dump(_saved_bundle(feature_names=["other"]), mismatched)
    before = mismatched.read_bytes()
    with pytest.raises(FraudModelError, match="feature list"):
        load_bundle(mismatched)
    assert mismatched.read_bytes() == before

    nameless = tmp_path / "names.joblib"
    joblib.dump(_saved_bundle(feature_names="claim_amount"), nameless)
    with pytest.raises(FraudModelError, match="feature list"):
        load_bundle(nameless)

    no_model = tmp_path / "no-model.joblib"
    joblib.dump(_saved_bundle(model=None), no_model)
    with pytest.raises(FraudModelError, match="baseline"):
        load_bundle(no_model)

    short_baseline = tmp_path / "short.joblib"
    joblib.dump(_saved_bundle(baseline=[0.0]), short_baseline)
    with pytest.raises(FraudModelError, match="baseline"):
        load_bundle(short_baseline)

    not_a_baseline = tmp_path / "text-baseline.joblib"
    joblib.dump(_saved_bundle(baseline="0,0"), not_a_baseline)
    with pytest.raises(FraudModelError, match="baseline"):
        load_bundle(not_a_baseline)

    written = [path.name for path in tmp_path.iterdir()]
    assert "train.csv" not in written
    assert "test.csv" not in written
    assert not any(name.endswith(".metrics.json") for name in written)


def test_training_is_deterministic(tmp_path: Path) -> None:
    first = train_and_save(
        tmp_path / "a.joblib",
        tmp_path / "train-a.csv",
        tmp_path / "test-a.csv",
        seed=11,
    )
    second = train_and_save(
        tmp_path / "b.joblib",
        tmp_path / "train-b.csv",
        tmp_path / "test-b.csv",
        seed=11,
    )
    assert first == second
    assert first["roc_auc"] >= 0.8
    assert (tmp_path / "a.metrics.json").exists()
