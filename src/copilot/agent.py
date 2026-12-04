"""Stage 3: a tool-calling research agent with a fallback guardrail.

Loop: the model decides which tools to call (retrieve_documents, calculate), we run
them and return the results, until the model produces a final answer. Three
guardrails decide whether that answer is returned or replaced by a decline:

1. Relevance floor: if no retrieved passage ever scored above
   RELEVANCE_THRESHOLD, the reports do not cover the question.
2. Model judgement: the model replies INSUFFICIENT_CONTEXT when the passages are
   on-topic but do not contain the answer (e.g. a future fiscal year).
3. Citations: an answer must cite at least one retrieved passage, and (with a
   relevance floor) at least one cited passage must clear it, so an answer
   resting only on weakly related passages is not returned.
"""

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from copilot import config
from copilot.generate import make_client
from copilot.retrieval import Hit, Retriever, build_retriever
from copilot.tools import TOOL_SCHEMAS, ToolError, calculate, retrieve_documents

logger = logging.getLogger(__name__)

DECLINE_MESSAGE = "The available reports do not contain this information."
INSUFFICIENT_MARKER = "INSUFFICIENT_CONTEXT"

SYSTEM_PROMPT = f"""You are a research assistant for management consultants. You answer questions \
about five athletic apparel and footwear companies using only their annual reports, which you \
search with the retrieve_documents tool.

How to work:
- Always search before answering. Use specific queries that name the company.
- If the passages do not answer the question, search again with different wording (at most 3 searches).
- Use the calculate tool for any growth rate, margin, share or other derived figure.
- Cite every factual claim with the source IDs of the passages it comes from, e.g. [S2] or [S1][S4].
- Quote figures exactly, with units and fiscal year. Each passage names its report and when that
  company's fiscal year ended; fiscal years differ between companies, so say which one a figure belongs to.
- Answer in a few sentences: the direct answer first, then the supporting detail or drivers.

If the passages do not contain enough information to answer, reply with exactly \
{INSUFFICIENT_MARKER} followed by one sentence on what is missing. Never guess or use outside knowledge."""


# A citation group: source IDs in square brackets or parentheses, separated by commas,
# semicolons, spaces or "and", or written as a range: [S1, S2], [S1; S2], [S1 S2], (S1), [S1-S3].
CITATION_GROUP = re.compile(r"[\[(]\s*S\d+(?:\s*(?:[,;]|and|[-–])?\s*S\d+)*\s*[\])]")
MAX_CITATION_RANGE = 20  # longest range [S1-S20] expanded; longer ones keep only their endpoints


def source_ids(group: str) -> list[str]:
    """Source IDs in one citation group, in order, with ranges such as S1-S3 expanded."""
    ids: list[str] = []
    for start, end in re.findall(r"S(\d+)(?:\s*[-–]\s*S(\d+))?", group):
        first, last = int(start), int(end or start)
        if first <= last <= first + MAX_CITATION_RANGE:
            ids += [f"S{n}" for n in range(first, last + 1)]
        else:
            ids += [f"S{first}", f"S{last}"]
    return list(dict.fromkeys(ids))


def cited_source_ids(text: str) -> list[str]:
    """Every source ID the text cites, in order of first use."""
    return list(dict.fromkeys(sid for group in CITATION_GROUP.findall(text) for sid in source_ids(group)))


def renumber_citations(text: str, sources: dict[str, Hit]) -> tuple[str, list[str]]:
    """Replace [S7]-style source IDs with [1], [2]... in order of first use and
    return the matching list of 'file, p. N' citations. Chunks from the same page
    share a number; IDs that were never retrieved are dropped. Groups written as
    [S1; S2], (S1) or [S1-S3] are read too, so a correctly sourced answer is not
    declined for its citation style."""
    citations: list[str] = []

    def numbers_for(match: re.Match[str]) -> str:
        out = []
        for sid in source_ids(match.group(0)):
            hit = sources.get(sid)
            if hit is None:
                continue
            if hit.chunk.citation not in citations:
                citations.append(hit.chunk.citation)
            out.append(f"[{citations.index(hit.chunk.citation) + 1}]")
        return "".join(dict.fromkeys(out))

    renumbered = CITATION_GROUP.sub(numbers_for, text)
    return re.sub(r"(\[\d+\])(\1)+", r"\1", renumbered), citations


@dataclass
class Usage:
    """LLM usage for one question: calls, tokens, wall-clock time and estimated cost."""

    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0  # includes reasoning tokens
    seconds: float = 0.0

    def record(self, response: Any) -> None:
        """Add one LLM response's token counts."""
        self.llm_calls += 1
        tokens = getattr(response, "usage", None)
        if tokens is not None:
            self.input_tokens += getattr(tokens, "input_tokens", 0) or 0
            self.output_tokens += getattr(tokens, "output_tokens", 0) or 0

    @property
    def cost_usd(self) -> float | None:
        """Estimated cost, or None when token prices are not configured."""
        if config.PRICE_INPUT_PER_MTOK is None or config.PRICE_OUTPUT_PER_MTOK is None:
            return None
        dollars = self.input_tokens * config.PRICE_INPUT_PER_MTOK + self.output_tokens * config.PRICE_OUTPUT_PER_MTOK
        return round(dollars / 1_000_000, 6)

    def as_dict(self) -> dict[str, Any]:
        """Plain-dict form for logs and API responses."""
        return {
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "seconds": self.seconds,
            "cost_usd": self.cost_usd,
        }


@dataclass
class AgentResult:
    """Outcome of one agent run: answer, citations, tool usage, fallback status and LLM usage."""

    answer: str
    sources: list[str] = field(default_factory=list)
    tool_calls: dict[str, int] = field(default_factory=dict)
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    contexts: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)


class ResearchAgent:
    """Answers questions by letting the LLM call retrieval and calculator tools, then applies the guardrails."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        client: OpenAI | None = None,
        model: str = config.LLM_MODEL,
        relevance_threshold: float | None = None,
        max_turns: int = config.MAX_AGENT_TURNS,
        time_budget: float = config.AGENT_TIME_BUDGET_SECONDS,
    ) -> None:
        """`relevance_threshold` defaults to config.RELEVANCE_THRESHOLD when the
        retriever returns cross-encoder scores (the scale it was calibrated on) and
        is disabled for other retrievers, whose scores use different scales."""
        self.retriever = retriever or build_retriever()
        if relevance_threshold is None and getattr(self.retriever, "cross_encoder_scores", False):
            relevance_threshold = config.RELEVANCE_THRESHOLD
        self.client = client or make_client()
        self.model = model
        self.relevance_threshold = relevance_threshold
        self.max_turns = max_turns
        self.time_budget = time_budget

    def run(self, question: str) -> AgentResult:
        """Answer `question`, or return a decline if any guardrail fails.

        Records token usage and time on the result and logs one JSON line per run."""
        usage = Usage()
        started = time.monotonic()
        result = self._answer(question, usage, started)
        usage.seconds = round(time.monotonic() - started, 2)
        result.usage = usage
        logger.info(
            json.dumps(
                {
                    "event": "agent_run",
                    "model": self.model,
                    "question": question[:200],
                    "fallback": result.fallback_triggered,
                    "fallback_reason": result.fallback_reason,
                    "sources": len(result.sources),
                    "tool_calls": result.tool_calls,
                    **usage.as_dict(),
                }
            )
        )
        return result

    def _answer(self, question: str, usage: Usage, started: float) -> AgentResult:
        """The tool-calling loop and guardrails behind run()."""
        sources: dict[str, Hit] = {}  # source ID (S1, S2...) -> passage, across all searches
        tool_calls: dict[str, int] = {}
        best_score = float("-inf")
        # Responses API: function tools work together with reasoning on GPT-5.6
        # models (Chat Completions rejects that combination).
        items: list[Any] = [{"role": "user", "content": question}]
        final_text = ""

        for _ in range(self.max_turns):
            if time.monotonic() - started > self.time_budget:
                return self._decline("the agent ran out of time", tool_calls, sources)
            response = self.client.responses.create(
                model=self.model, instructions=SYSTEM_PROMPT, input=items, tools=TOOL_SCHEMAS, max_output_tokens=4096
            )
            usage.record(response)
            if response.status == "incomplete":
                reason = getattr(response.incomplete_details, "reason", None) or "unknown"
                return self._decline(f"the model stopped early ({reason})", tool_calls, sources)
            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                final_text = (response.output_text or "").strip()
                break

            # Send back everything the model produced (reasoning and calls), then one output per call.
            items.extend(item.model_dump(exclude_none=True) for item in response.output)
            for call in calls:
                tool_calls[call.name] = tool_calls.get(call.name, 0) + 1
                hits: list[Hit]
                try:
                    arguments = json.loads(call.arguments or "{}")
                except json.JSONDecodeError:
                    content, hits = "Error: arguments were not valid JSON", []
                else:
                    content, hits = self._execute(call.name, arguments, sources)
                for hit in hits:
                    best_score = max(best_score, hit.score)
                items.append({"type": "function_call_output", "call_id": call.call_id, "output": content})
        else:
            return self._decline("the agent reached its step limit without answering", tool_calls, sources)

        # Guardrails, cheapest and most certain first.
        if self.relevance_threshold is not None and best_score < self.relevance_threshold:
            return self._decline("no retrieved passage was relevant to the question", tool_calls, sources)
        if INSUFFICIENT_MARKER in final_text:
            reason = (
                final_text.replace(INSUFFICIENT_MARKER, "").strip(" :.-\n")
                or "the model judged the context insufficient"
            )
            return self._decline(reason, tool_calls, sources)
        answer, cited = renumber_citations(final_text, sources)
        if not cited:
            return self._decline("the draft answer cited no retrieved source", tool_calls, sources)
        cited_scores = [sources[sid].score for sid in cited_source_ids(final_text) if sid in sources]
        if self.relevance_threshold is not None and max(cited_scores) < self.relevance_threshold:
            return self._decline("the answer cited only weakly related passages", tool_calls, sources)
        return AgentResult(answer, cited, tool_calls, False, None, [h.chunk.text for h in sources.values()])

    def _execute(self, name: str, tool_input: dict[str, Any], sources: dict[str, Hit]) -> tuple[str, list[Hit]]:
        """Run one tool call. Returns (content for the model, retrieved hits)."""
        try:
            if name == "retrieve_documents":
                hits = retrieve_documents(self.retriever, str(tool_input.get("query", "")))
                lines = []
                for hit in hits:
                    sid = next((k for k, v in sources.items() if v.chunk.chunk_id == hit.chunk.chunk_id), None)
                    if sid is None:
                        sid = f"S{len(sources) + 1}"
                        sources[sid] = hit
                    label = f"[{sid}] {hit.chunk.citation} | {hit.chunk.report} | relevance={hit.score:.2f}"
                    lines.append(f"{label}\n{hit.chunk.text}")
                if not hits or (
                    self.relevance_threshold is not None and max(h.score for h in hits) < self.relevance_threshold
                ):
                    lines.append("NOTE: these results look weakly related to the query. Try different wording.")
                return "\n\n".join(lines) or "No passages found.", hits
            if name == "calculate":
                value = calculate(str(tool_input.get("expression", "")))
                return json.dumps({"expression": tool_input.get("expression"), "result": round(value, 4)}), []
            return f"Error: unknown tool {name!r}", []
        except ToolError as exc:
            return f"Error: {exc}", []

    @staticmethod
    def _decline(reason: str, tool_calls: dict[str, int], sources: dict[str, Hit]) -> AgentResult:
        return AgentResult(DECLINE_MESSAGE, [], tool_calls, True, reason, [h.chunk.text for h in sources.values()])
