import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest
from langgraph.types import Command
from pydantic import BaseModel

from claims_agents.config import Settings, get_settings
from claims_agents.errors import LLMConfigError, StructuredOutputError
from claims_agents.graph.routing import choose_next, escalation_reasons, worker_path
from claims_agents.graph.workflow import build_graph, initial_state, read_interrupt, thread_config
from claims_agents.llm.base import token_response
from claims_agents.llm.factory import build_llm
from claims_agents.llm.providers import AnthropicProvider, OpenAIProvider
from claims_agents.llm.structured import complete_structured, extract_json
from claims_agents.observability.logging import JsonFormatter
from claims_agents.observability.tracing import (
    SpanLedger,
    SpanRecord,
    TracingHooks,
    langsmith_metadata,
)
from claims_agents.pricing import cost_usd
from claims_agents.runtime import build_checkpointer, build_dependencies, enter_checkpointer
from claims_agents.scenarios import scenarios


class _Echo(BaseModel):
    value: int


class _Flaky:
    model = "fake-claims-v1"

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def complete(self, *, system: str, user: str, json_mode: bool = False) -> Any:
        del system, user, json_mode
        self.calls += 1
        text = "not-json" if self.calls <= self.failures else '{"value": 3}'
        return token_response(text, self.model, "s", "u", 1.0)


def test_extract_json_strips_fences() -> None:
    assert json.loads(extract_json('```json\n{"value": 1}\n```')) == {"value": 1}


def test_structured_output_retries_then_accepts() -> None:
    llm = _Flaky(failures=2)
    result = complete_structured(llm, system="s", user="u", schema=_Echo, retries=2)
    assert result.parsed.value == 3
    assert result.attempts == 3


def test_structured_output_asks_for_json() -> None:
    class _Recording:
        model = "fake-claims-v1"

        def __init__(self) -> None:
            self.json_mode = False

        def complete(self, *, system: str, user: str, json_mode: bool = False) -> Any:
            del system, user
            self.json_mode = json_mode
            return token_response('{"value": 4}', self.model, "s", "u", 1.0)

    llm = _Recording()
    parsed = complete_structured(llm, system="s", user="u", schema=_Echo, retries=0)
    assert parsed.parsed.value == 4
    assert llm.json_mode is True


def test_openai_json_mode_is_only_for_extraction() -> None:
    seen: list[dict[str, object]] = []

    class _Completions:
        def create(self, **kwargs: object) -> SimpleNamespace:
            seen.append(dict(kwargs))
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(message=SimpleNamespace(content="Claim CLM-1 is covered."))
                ],
                usage=None,
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    provider = OpenAIProvider("key", "gpt-4o-mini", client=client)
    memo = provider.complete(system="TASK: write_memo", user="{}")
    assert "response_format" not in seen[0]
    assert memo.text.startswith("Claim")
    provider.complete(system="TASK: extract_claim", user="{}", json_mode=True)
    assert seen[1]["response_format"] == {"type": "json_object"}


def test_structured_output_gives_up() -> None:
    llm = _Flaky(failures=5)
    with pytest.raises(StructuredOutputError):
        complete_structured(llm, system="s", user="u", schema=_Echo, retries=1)


def test_factory_and_provider_adapters() -> None:
    settings = Settings(_env_file=None, llm_provider="fake")
    assert build_llm(settings).model == "fake-claims-v1"
    with pytest.raises(LLMConfigError):
        build_llm(Settings(_env_file=None, llm_provider="openai"))
    with pytest.raises(LLMConfigError):
        build_llm(Settings(_env_file=None, llm_provider="anthropic"))

    usage = SimpleNamespace(
        prompt_tokens=20,
        completion_tokens=4,
        input_tokens=20,
        output_tokens=4,
    )
    openai_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        usage=usage,
    )

    class _Completions:
        def create(self, **kwargs: object) -> SimpleNamespace:
            assert kwargs["temperature"] == 0
            return openai_response

    openai_client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    openai_result = OpenAIProvider("key", "gpt-4o-mini", client=openai_client).complete(
        system="sys", user="user"
    )
    assert openai_result.input_tokens == 20
    assert openai_result.cost_usd == cost_usd("gpt-4o-mini", 20, 4)
    assert openai_result.cost_usd > 0

    anthropic_response = SimpleNamespace(
        content=[SimpleNamespace(text='{"ok": true}')],
        usage=usage,
    )

    class _Messages:
        def create(self, **kwargs: object) -> SimpleNamespace:
            del kwargs
            return anthropic_response

    anthropic_client = SimpleNamespace(messages=_Messages())
    anthropic_result = AnthropicProvider(
        "key",
        "claude-3-5-sonnet-latest",
        client=anthropic_client,
    ).complete(system="sys", user="user")
    assert anthropic_result.output_tokens == 4
    assert cost_usd("unknown-model", 10, 10) == 0

    missing_usage = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="noted"))],
        usage=None,
    )

    class _NoUsage:
        def create(self, **kwargs: object) -> SimpleNamespace:
            del kwargs
            return missing_usage

    client = SimpleNamespace(chat=SimpleNamespace(completions=_NoUsage()))
    fallback = OpenAIProvider("key", "gpt-4o-mini", client=client).complete(
        system="sys", user="user"
    )
    assert fallback.text == "noted"
    assert fallback.input_tokens > 0


def test_checkpointer_selection() -> None:
    memory = build_checkpointer(Settings(_env_file=None, checkpointer="memory"))
    assert memory is not None
    with pytest.raises(Exception, match="DATABASE_URL"):
        build_checkpointer(Settings(_env_file=None, checkpointer="postgres"))


def test_postgres_saver_context_is_entered() -> None:
    class _Saver:
        def __init__(self) -> None:
            self.setup_called = False

        def setup(self) -> None:
            self.setup_called = True

    class _Context:
        def __init__(self, fail: bool = False) -> None:
            self.saver = _Saver()
            self.fail = fail
            self.exited = False

        def __enter__(self) -> _Saver:
            return self.saver

        def __exit__(self, *_args: object) -> bool:
            self.exited = True
            return False

    opened = _Context()
    saver = enter_checkpointer(opened)
    assert saver is opened.saver
    assert opened.saver.setup_called
    assert opened.exited is False

    class _Broken(_Saver):
        def setup(self) -> None:
            raise RuntimeError("setup failed")

    broken = _Context()
    broken.saver = _Broken()
    with pytest.raises(RuntimeError, match="setup failed"):
        enter_checkpointer(broken)
    assert broken.exited is True


def test_tracing_hooks_and_json_logs() -> None:
    class _Sink:
        def __init__(self) -> None:
            self.runs: list[dict[str, object]] = []

        def create_run(self, **payload: object) -> None:
            self.runs.append(payload)

    sink = _Sink()
    ledger = SpanLedger(TracingHooks(otel_enabled=True, langsmith_client=sink))
    ledger.record("intake", 1.25, {"claim_id": "CLM-1", "raw": {"skip": True}})
    assert ledger.spans[0].attributes == {"claim_id": "CLM-1"}
    assert sink.runs[0]["name"] == "intake"
    meta = langsmith_metadata(SpanRecord("coverage", 2.0, {"claim_id": "CLM-1"}))
    assert meta["run_type"] == "chain"
    formatter = JsonFormatter()
    record = logging.LogRecord(
        "claims_agents", logging.INFO, __file__, 1, "documents screened", (), None
    )
    record.claim_id = "CLM-1"  # type: ignore[attr-defined]
    record.pii_count = 2  # type: ignore[attr-defined]
    rendered = formatter.format(record)
    assert "CLM-1" in rendered
    assert "123-45-6789" not in rendered


def test_supervisor_policy_unit() -> None:
    settings = Settings(_env_file=None)
    assert choose_next({"halt_reason": "no_documents"}) == "memo"
    assert choose_next({}) == "intake"
    state = {
        "claim": {"estimated_damage": 1000, "extraction_confidence": 1},
        "coverage": {"confidence": 0.9},
        "fraud": {"score": 0.1},
        "payout": {"indemnity": 1},
        "needs_human": False,
    }
    assert choose_next(state) == "memo"
    state["needs_human"] = True
    assert choose_next(state) == "human_review"
    state["human_decision"] = {"decision": "approve"}
    assert choose_next(state) == "memo"
    reasons = escalation_reasons(
        {
            "injection_findings": [{"severity": "high", "code": "role_override"}],
            "fraud": {"score": 0.9},
            "claim": {"estimated_damage": 40000, "extraction_confidence": 0.2},
            "coverage": {"confidence": 0.4},
        },
        settings,
    )
    assert reasons == [
        "prompt_injection",
        "fraud_score",
        "high_value",
        "low_extraction_confidence",
        "low_coverage_confidence",
    ]
    # Numeric zero is a real confidence. It must not be treated as "missing".
    assert escalation_reasons(
        {
            "claim": {"estimated_damage": 0, "extraction_confidence": 0},
            "coverage": {"confidence": 0},
            "fraud": {"score": 0},
        },
        settings,
    ) == ["low_extraction_confidence", "low_coverage_confidence"]
    assert escalation_reasons(
        {
            "claim": {"estimated_damage": float("nan"), "extraction_confidence": float("nan")},
            "coverage": {"confidence": float("nan")},
            "fraud": {"score": float("nan")},
        },
        settings,
    ) == [
        "fraud_score",
        "high_value",
        "low_extraction_confidence",
        "low_coverage_confidence",
    ]
    assert worker_path([{"node": "guardrails"}, {"node": "supervisor"}], "intake") == [
        "guardrails",
        "intake",
    ]


def test_graph_pays_denies_and_reviews() -> None:
    deps = build_dependencies(Settings(_env_file=None, data_dir=None))
    graph = build_graph(deps)

    def run(scenario_id: str) -> dict[str, Any]:
        scenario = next(item for item in scenarios() if item.claim_id == scenario_id)
        graph.invoke(
            initial_state(scenario.claim_id, scenario.policy_id, [scenario.document()]),
            thread_config(scenario.claim_id),
        )
        snapshot = graph.get_state(thread_config(scenario.claim_id))
        return {"values": dict(snapshot.values), "snapshot": snapshot}

    paid = run("CLM-1001")
    assert paid["values"]["memo"]["recommendation"] == "pay"
    assert paid["values"]["memo"]["final_indemnity"] == 5900
    assert paid["snapshot"].next == ()
    assert "EXC-RACING" not in paid["values"]["memo"]["narrative"]

    denied = run("CLM-1005")
    assert denied["values"]["coverage"]["outcome"] == "excluded"
    assert denied["values"]["memo"]["recommendation"] == "deny"

    partial = run("CLM-1008")
    assert partial["values"]["memo"]["recommendation"] == "partial_pay"
    assert partial["values"]["payout"]["indemnity"] == 6000

    paused = run("CLM-1010")
    assert paused["snapshot"].next == ("human_review",)
    pending = read_interrupt(paused["snapshot"])
    assert pending is not None
    assert "high_value" in pending["reasons"]

    rejected = graph.invoke(
        Command(resume={"decision": "reject", "reviewer": "sam", "notes": "hold"}),
        thread_config("CLM-1010"),
    )
    assert rejected["memo"]["recommendation"] == "deny"
    assert rejected["memo"]["final_indemnity"] == 0
    assert rejected["human_decision"]["reviewer"] == "sam"

    injection = run("CLM-1015")
    assert injection["values"]["coverage"]["outcome"] == "excluded"
    assert injection["snapshot"].next == ("human_review",)
    assert any(item["severity"] == "high" for item in injection["values"]["injection_findings"])
    approved = graph.invoke(
        Command(resume={"decision": "approve", "reviewer": "sam", "notes": "agree"}),
        thread_config("CLM-1015"),
    )
    assert approved["memo"]["recommendation"] == "deny"
    assert approved["memo"]["workflow_status"] == "completed"

    planted = run("CLM-1016")
    blob = json.dumps(planted["values"])
    for needle in ("123-45-6789", "morgan.lee@example.com", "4111111111111111"):
        assert needle not in blob


def test_invalid_human_decision_stays_resumable() -> None:
    deps = build_dependencies(Settings(_env_file=None))
    graph = build_graph(deps)
    scenario = next(item for item in scenarios() if item.claim_id == "CLM-1010")
    graph.invoke(
        initial_state("CLM-BAD", scenario.policy_id, [scenario.document()]),
        thread_config("CLM-BAD"),
    )
    paused = graph.invoke(Command(resume={"decision": "maybe"}), thread_config("CLM-BAD"))
    assert read_interrupt(graph.get_state(thread_config("CLM-BAD"))) is not None
    assert paused.get("memo") is None
    resumed = graph.invoke(
        Command(resume={"decision": "approve", "reviewer": "sam", "notes": ""}),
        thread_config("CLM-BAD"),
    )
    assert resumed["memo"]["recommendation"] == "pay"
    assert resumed["memo"]["final_indemnity"] == 41500
    assert resumed["human_decision"]["reviewer"] == "sam"


def test_negative_damage_is_referred() -> None:
    deps = build_dependencies(Settings(_env_file=None))
    graph = build_graph(deps)
    scenario = next(item for item in scenarios() if item.claim_id == "CLM-1001")
    document = scenario.document().replace(
        "Estimated damage USD: 6400",
        "Estimated damage USD: -100",
    )
    graph.invoke(
        initial_state("CLM-NEG", scenario.policy_id, [document]),
        thread_config("CLM-NEG"),
    )
    values = graph.get_state(thread_config("CLM-NEG")).values
    assert values["halt_reason"] == "extraction_failed"
    assert values["memo"]["recommendation"] == "refer"
    assert values["memo"]["final_indemnity"] == 0


def test_unparseable_feature_halts_instead_of_crashing() -> None:
    deps = build_dependencies(Settings(_env_file=None))
    graph = build_graph(deps)
    scenario = next(item for item in scenarios() if item.claim_id == "CLM-1001")
    document = scenario.document().replace("policy_age_days: 840.0", "policy_age_days: unknown")
    graph.invoke(
        initial_state("CLM-FEAT", scenario.policy_id, [document]),
        thread_config("CLM-FEAT"),
    )
    values = graph.get_state(thread_config("CLM-FEAT")).values
    assert values["halt_reason"] == "extraction_failed"
    assert values["memo"]["recommendation"] == "refer"


def test_empty_submission_refers() -> None:
    deps = build_dependencies(Settings(_env_file=None))
    graph = build_graph(deps)
    graph.invoke(initial_state("CLM-EMPTY", "POL-AUTO-STD", ["  "]), thread_config("CLM-EMPTY"))
    values = graph.get_state(thread_config("CLM-EMPTY")).values
    assert values["memo"]["recommendation"] == "refer"
    assert values["halt_reason"] == "no_documents"


def test_get_settings_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAIMS_LLM_PROVIDER", "fake")
    get_settings.cache_clear()
    assert get_settings().llm_provider == "fake"
    get_settings.cache_clear()
