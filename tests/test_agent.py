"""Agent loop and fallback guardrails, with a scripted fake LLM and retriever."""

import json
import logging
from types import SimpleNamespace
from typing import Any

import pytest

from copilot.agent import DECLINE_MESSAGE, ResearchAgent, renumber_citations
from copilot.retrieval import Hit
from tests.conftest import SAMPLE_CHUNKS, FakeLLM, agent_response

NIKE = SAMPLE_CHUNKS[0]


class FakeRetriever:
    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits
        self.queries: list[str] = []

    def search(self, query: str, k: int = 5) -> list[Hit]:
        self.queries.append(query)
        return self.hits[:k]


def tool_use(name: str, tool_input: dict[str, Any], call_id: str = "tu_1") -> SimpleNamespace:
    return agent_response(calls=[(call_id, name, json.dumps(tool_input))])


def text_response(text: str) -> SimpleNamespace:
    return agent_response(text=text)


def last_tool_message(request: dict[str, Any]) -> dict[str, Any]:
    """The most recent function_call_output sent to the model."""
    output = [i for i in request["input"] if isinstance(i, dict) and i.get("type") == "function_call_output"][-1]
    return {"tool_call_id": output["call_id"], "content": output["output"]}


def make_agent(responses: list[Any], hits: list[Hit]) -> tuple[ResearchAgent, FakeLLM, FakeRetriever]:
    fake, retriever = FakeLLM(responses), FakeRetriever(hits)
    return ResearchAgent(retriever=retriever, client=fake, model="test", relevance_threshold=2.0), fake, retriever


def test_agent_retrieves_calculates_and_cites() -> None:
    agent, fake, retriever = make_agent(
        [
            tool_use("retrieve_documents", {"query": "Nike gross margin fiscal 2025"}),
            tool_use("calculate", {"expression": "pct_change(44.6, 42.7)"}, "tu_2"),
            text_response("Gross margin fell 190 bps to 42.7% [S1], a 4.3% relative decline."),
        ],
        [Hit(NIKE, 7.5)],
    )
    result = agent.run("How did Nike's gross margin change?")

    assert not result.fallback_triggered
    assert result.answer == "Gross margin fell 190 bps to 42.7% [1], a 4.3% relative decline."
    assert result.sources == ["Nike_FY2025_10K.pdf, p. 38"]
    assert result.tool_calls == {"retrieve_documents": 1, "calculate": 1}
    assert retriever.queries == ["Nike gross margin fiscal 2025"]
    # the calculator result went back to the model as a tool_result
    calc_result = last_tool_message(fake.requests[2])
    assert calc_result["tool_call_id"] == "tu_2" and '"result": -4.2601' in calc_result["content"]
    # passages are labelled with their report and fiscal-year end
    search_result = last_tool_message(fake.requests[1])["content"]
    assert "Nike FY2025 Form 10-K (fiscal year ended May 31, 2025)" in search_result


def test_fallback_when_no_passage_is_relevant() -> None:
    agent, fake, _ = make_agent(
        [tool_use("retrieve_documents", {"query": "World Cup winner"}), text_response("Argentina won [S1].")],
        [Hit(NIKE, -8.5)],
    )
    result = agent.run("Who won the 2022 World Cup?")
    assert result.fallback_triggered
    assert result.answer == DECLINE_MESSAGE
    assert result.sources == []
    assert "not relevant" in result.fallback_reason or "no retrieved passage" in result.fallback_reason
    assert "weakly related" in last_tool_message(fake.requests[1])["content"]


def test_fallback_when_model_reports_insufficient_context() -> None:
    agent, _, _ = make_agent(
        [
            tool_use("retrieve_documents", {"query": "Nike revenue fiscal 2030"}),
            text_response("INSUFFICIENT_CONTEXT: the reports cover fiscal 2025, not 2030."),
        ],
        [Hit(NIKE, 8.0)],
    )
    result = agent.run("What was Nike's revenue in fiscal 2030?")
    assert result.fallback_triggered
    assert result.fallback_reason == "the reports cover fiscal 2025, not 2030"


def test_fallback_when_answer_cites_nothing() -> None:
    agent, _, _ = make_agent(
        [tool_use("retrieve_documents", {"query": "Nike margin"}), text_response("Margins fell.")],
        [Hit(NIKE, 8.0)],
    )
    assert agent.run("Nike margin?").fallback_triggered


def test_fallback_when_step_limit_reached() -> None:
    agent, _, _ = make_agent(
        [tool_use("retrieve_documents", {"query": "q"}, f"tu_{i}") for i in range(6)], [Hit(NIKE, 8.0)]
    )
    result = agent.run("loop forever")
    assert result.fallback_triggered and "step limit" in result.fallback_reason


def test_fallback_when_answer_is_truncated() -> None:
    truncated = agent_response(text="Gross margin fell [S1] because", status="incomplete", reason="max_output_tokens")
    agent, _, _ = make_agent([tool_use("retrieve_documents", {"query": "q"}), truncated], [Hit(NIKE, 8.0)])
    result = agent.run("Nike margin?")
    assert result.fallback_triggered and "max_output_tokens" in result.fallback_reason


def test_tool_errors_are_reported_to_the_model() -> None:
    agent, fake, _ = make_agent(
        [tool_use("calculate", {"expression": "import os"}), text_response("INSUFFICIENT_CONTEXT")], [Hit(NIKE, 8.0)]
    )
    agent.run("?")
    assert last_tool_message(fake.requests[1])["content"].startswith("Error:")


def test_renumber_citations_merges_same_page_and_drops_unknown_ids() -> None:
    other_chunk_same_page = SAMPLE_CHUNKS[0].__class__("nike-p38-1", NIKE.source, NIKE.company, NIKE.page, "more")
    sources = {"S1": Hit(SAMPLE_CHUNKS[1], 5), "S2": Hit(NIKE, 5), "S3": Hit(other_chunk_same_page, 5)}
    text, cited = renumber_citations("A [S2]. B [S3][S2]. C [S1, S2]. D [S9].", sources)
    assert text == "A [1]. B [1]. C [2][1]. D ."
    assert cited == ["Nike_FY2025_10K.pdf, p. 38", "Lululemon_FY2024_10K.pdf, p. 31"]


@pytest.mark.parametrize(
    ("draft", "expected"),
    [
        ("Fell [S1; S2].", "Fell [1][2]."),
        ("Fell [S1 S2].", "Fell [1][2]."),
        ("Fell [S1 and S2].", "Fell [1][2]."),
        ("Fell (S1).", "Fell [1]."),
        ("Fell [S1-S3].", "Fell [1][2][3]."),
        ("Fell [S1–S2].", "Fell [1][2]."),
    ],
)
def test_renumber_citations_reads_other_citation_styles(draft: str, expected: str) -> None:
    pages = [SAMPLE_CHUNKS[0].__class__(f"nike-p{p}-0", NIKE.source, NIKE.company, p, "x") for p in (35, 38, 40)]
    sources = {f"S{i}": Hit(chunk, 5) for i, chunk in enumerate(pages, start=1)}
    text, cited = renumber_citations(draft, sources)
    assert text == expected
    assert cited == [c.citation for c in pages[: expected.count("[")]]


def test_renumber_citations_leaves_unrelated_brackets_alone() -> None:
    text, cited = renumber_citations("Sales (SKU count) rose [see note]. Fell [S1].", {"S1": Hit(NIKE, 5)})
    assert text == "Sales (SKU count) rose [see note]. Fell [1]."
    assert cited == [NIKE.citation]


def test_answer_with_semicolon_citations_is_not_declined() -> None:
    agent, _, _ = make_agent(
        [tool_use("retrieve_documents", {"query": "Nike margin"}), text_response("Gross margin was 42.7% [S1; S1].")],
        [Hit(NIKE, 8.0)],
    )
    result = agent.run("Nike margin?")
    assert not result.fallback_triggered
    assert result.answer == "Gross margin was 42.7% [1]."


def test_relevance_floor_only_applies_to_reranker_scores() -> None:
    # A plain retriever returns cosine-like scores (0-1); the 2.0 floor must not decline everything.
    fake = FakeLLM([tool_use("retrieve_documents", {"query": "Nike margin"}), text_response("Fell to 42.7% [S1].")])
    agent = ResearchAgent(retriever=FakeRetriever([Hit(NIKE, 0.8)]), client=fake, model="test")
    assert agent.relevance_threshold is None
    result = agent.run("Nike margin?")
    assert not result.fallback_triggered and result.sources == ["Nike_FY2025_10K.pdf, p. 38"]


def test_malformed_tool_arguments_are_reported_to_the_model() -> None:
    bad_call = agent_response(calls=[("tu_1", "calculate", "{not json")])
    agent, fake, _ = make_agent([bad_call, text_response("INSUFFICIENT_CONTEXT")], [Hit(NIKE, 8.0)])
    agent.run("?")
    assert "not valid JSON" in last_tool_message(fake.requests[1])["content"]


def test_fallback_when_answer_cites_only_weak_passages() -> None:
    # A strong passage was retrieved (so the retrieval floor passes) but the answer cites only a weak one.
    weak = SAMPLE_CHUNKS[1]
    agent, _, _ = make_agent(
        [tool_use("retrieve_documents", {"query": "Nike margin"}), text_response("Margins fell [S2].")],
        [Hit(NIKE, 8.0), Hit(weak, 0.5)],
    )
    result = agent.run("Nike margin?")
    assert result.fallback_triggered and "weakly related" in result.fallback_reason


def test_answer_citing_a_strong_passage_is_returned() -> None:
    weak = SAMPLE_CHUNKS[1]
    agent, _, _ = make_agent(
        [tool_use("retrieve_documents", {"query": "Nike margin"}), text_response("Fell to 42.7% [S1][S2].")],
        [Hit(NIKE, 8.0), Hit(weak, 0.5)],
    )
    result = agent.run("Nike margin?")
    assert not result.fallback_triggered and len(result.sources) == 2


def test_fallback_when_time_budget_is_spent() -> None:
    fake, retriever = FakeLLM([text_response("unused")]), FakeRetriever([Hit(NIKE, 8.0)])
    agent = ResearchAgent(retriever=retriever, client=fake, model="test", time_budget=-1)
    result = agent.run("Nike margin?")
    assert result.fallback_triggered and "out of time" in result.fallback_reason
    assert fake.requests == []  # no LLM call once the budget is gone


def test_usage_is_recorded_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    agent, _, _ = make_agent(
        [
            tool_use("retrieve_documents", {"query": "Nike gross margin"}),
            tool_use("calculate", {"expression": "pct_change(44.6, 42.7)"}, "tu_2"),
            text_response("Gross margin fell to 42.7% [S1]."),
        ],
        [Hit(NIKE, 7.5)],
    )
    with caplog.at_level(logging.INFO, logger="copilot.agent"):
        result = agent.run("How did Nike's gross margin change?")

    assert (result.usage.llm_calls, result.usage.input_tokens, result.usage.output_tokens) == (3, 300, 60)
    assert result.usage.cost_usd is None  # no prices configured
    line = json.loads(caplog.records[-1].getMessage())
    assert line["event"] == "agent_run" and line["llm_calls"] == 3 and line["fallback"] is False
    assert line["tool_calls"] == {"retrieve_documents": 1, "calculate": 1}


def test_cost_estimate_uses_configured_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    from copilot import config
    from copilot.agent import Usage

    monkeypatch.setattr(config, "PRICE_INPUT_PER_MTOK", 2.0)
    monkeypatch.setattr(config, "PRICE_OUTPUT_PER_MTOK", 8.0)
    usage = Usage(llm_calls=3, input_tokens=300, output_tokens=60)
    assert usage.cost_usd == pytest.approx((300 * 2.0 + 60 * 8.0) / 1_000_000)
