"""Agent loop: route -> (decompose) -> act with tools -> reflect -> answer, under a hard budget."""

from dataclasses import dataclass, field

from enterprise_rag.agentic.decomposer import QuestionDecomposer
from enterprise_rag.agentic.reflection import ReflectionTokens, SelfReflector
from enterprise_rag.agentic.router import QueryRouter, RoutePlan
from enterprise_rag.agentic.tools import (
    CalculatorTool,
    GraphLookupTool,
    SearchKnowledgeTool,
    ToolRegistry,
)
from enterprise_rag.constants import (
    AGENT_CHITCHAT_REPLY,
    AGENT_MAX_TOOL_CALLS,
    AGENT_TOOL_CALCULATOR,
    AGENT_TOOL_GRAPH,
    AGENT_TOOL_SEARCH,
    INSUFFICIENT_CONTEXT_FALLBACK_MESSAGE,
    ROUTE_CALCULATE,
    ROUTE_CHITCHAT,
    ROUTE_DECOMPOSE,
    ROUTE_RELATIONSHIP,
    STOP_BUDGET_EXHAUSTED,
    STOP_COMPLETED,
    STOP_NO_EVIDENCE,
    STOP_NO_RETRIEVAL,
    UNVERIFIED_NOTE_PREFIX,
)
from enterprise_rag.context import split_cited_sentences
from enterprise_rag.domain.models import Citation, UserPrincipal
from enterprise_rag.engine import EnterpriseRAGOrchestrator


@dataclass
class AgentStep:
    index: int
    tool: str
    argument: str
    observation: str
    ok: bool
    reflection: ReflectionTokens | None = None


@dataclass
class AgentRun:
    question: str
    plan: RoutePlan
    sub_questions: list[str]
    steps: list[AgentStep] = field(default_factory=list)
    answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    stop_reason: str = STOP_COMPLETED

    @property
    def tool_calls(self) -> int:
        return len(self.steps)


def _unique_sentences(answers: list[str]) -> list[str]:
    """Sub-answers often retrieve the same chunk; say each cited sentence once."""
    seen: set[str] = set()
    ordered: list[str] = []
    for answer in answers:
        for sentence in split_cited_sentences(answer):
            if sentence not in seen:
                seen.add(sentence)
                ordered.append(sentence)
    return ordered


class AgenticRAGController:
    """Spends retrieval effort in proportion to question difficulty and never runs unbounded.

    Every answer must pass the reflection gate (supported by its sources AND useful for the
    question) before it is shown; otherwise that part is reported as unverified.

    Safety properties (each is tested):
    * every tool call runs as the *caller*, so an agent can never read more than its user;
    * the loop has a hard tool-call budget, so a confused agent cannot spin or run up cost;
    * unanswerable parts are reported, not invented.
    """

    def __init__(
        self,
        engine: EnterpriseRAGOrchestrator,
        router: QueryRouter | None = None,
        decomposer: QuestionDecomposer | None = None,
        reflector: SelfReflector | None = None,
        max_tool_calls: int = AGENT_MAX_TOOL_CALLS,
    ) -> None:
        self._router = router or QueryRouter()
        self._decomposer = decomposer or QuestionDecomposer()
        self._reflector = reflector or SelfReflector(self._router)
        self._tools = ToolRegistry(
            [SearchKnowledgeTool(engine), GraphLookupTool(engine), CalculatorTool()]
        )
        self._max_calls = max_tool_calls

    def run(self, question: str, principal: UserPrincipal) -> AgentRun:
        plan = self._router.route(question)
        run = AgentRun(question, plan, [question])

        if plan.route == ROUTE_CHITCHAT:
            run.answer, run.stop_reason = AGENT_CHITCHAT_REPLY, STOP_NO_RETRIEVAL
            return run
        if plan.route == ROUTE_CALCULATE:
            return self._calculate(run, principal)

        if plan.route == ROUTE_DECOMPOSE:
            run.sub_questions = self._decomposer.decompose(question)
        answers: list[str] = []
        unanswered: list[str] = []
        seen: set[str] = set()
        calls_per_question = 2 if plan.route == ROUTE_RELATIONSHIP else 1

        for sub_question in run.sub_questions:
            if run.tool_calls + calls_per_question > self._max_calls:
                run.stop_reason = STOP_BUDGET_EXHAUSTED
                unanswered.append(sub_question)
                continue
            if plan.route == ROUTE_RELATIONSHIP:
                graph = self._tools.get(AGENT_TOOL_GRAPH).run(sub_question, principal)
                self._record(run, AGENT_TOOL_GRAPH, sub_question, graph.output, graph.ok)
            result = self._tools.get(AGENT_TOOL_SEARCH).run(sub_question, principal)
            reflection = self._reflector.reflect(sub_question, result.output, result.chunks)
            self._record(run, AGENT_TOOL_SEARCH, sub_question, result.output, result.ok, reflection)
            if not (result.ok and reflection.accepted):
                # Faithful-but-useless answers (support ok, utility low) are rejected here.
                unanswered.append(sub_question)
                continue
            answers.append(result.output)
            for citation in result.citations:
                if citation.chunk_id not in seen:
                    seen.add(citation.chunk_id)
                    run.citations.append(citation)

        return self._finish(run, answers, unanswered)

    def _calculate(self, run: AgentRun, principal: UserPrincipal) -> AgentRun:
        result = self._tools.get(AGENT_TOOL_CALCULATOR).run(run.question, principal)
        self._record(run, AGENT_TOOL_CALCULATOR, run.question, result.output, result.ok)
        run.answer, run.stop_reason = result.output, STOP_NO_RETRIEVAL
        return run

    @staticmethod
    def _record(
        run: AgentRun,
        tool: str,
        argument: str,
        observation: str,
        ok: bool,
        reflection: ReflectionTokens | None = None,
    ) -> None:
        run.steps.append(AgentStep(run.tool_calls + 1, tool, argument, observation, ok, reflection))

    @staticmethod
    def _finish(run: AgentRun, answers: list[str], unanswered: list[str]) -> AgentRun:
        budget_hit = run.stop_reason == STOP_BUDGET_EXHAUSTED
        if not answers:
            run.answer = INSUFFICIENT_CONTEXT_FALLBACK_MESSAGE
            run.stop_reason = STOP_BUDGET_EXHAUSTED if budget_hit else STOP_NO_EVIDENCE
            return run
        run.answer = " ".join(_unique_sentences(answers))
        if unanswered:
            run.answer += f" {UNVERIFIED_NOTE_PREFIX} " + "; ".join(unanswered)
        if not budget_hit:
            run.stop_reason = STOP_COMPLETED
        return run
