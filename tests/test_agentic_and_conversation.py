"""Agentic RAG (routing, decomposition, tools, reflection, budget) and conversation memory."""

import pytest

from enterprise_rag.agentic import (
    AgenticRAGController,
    CalculatorTool,
    QueryRouter,
    QuestionDecomposer,
    SelfReflector,
)
from enterprise_rag.constants import (
    CONVERSATION_MAX_TURNS,
    ROUTE_CALCULATE,
    ROUTE_CHITCHAT,
    ROUTE_DECOMPOSE,
    ROUTE_RELATIONSHIP,
    ROUTE_SEARCH,
    STOP_BUDGET_EXHAUSTED,
    STOP_COMPLETED,
    STOP_NO_EVIDENCE,
    STOP_NO_RETRIEVAL,
    SUPPORT_FULLY,
)
from enterprise_rag.context import split_cited_sentences
from enterprise_rag.conversation import ConversationalRAG, HistoryAwareRewriter, SessionStore, Turn
from enterprise_rag.retrieval.entities import (
    extract_entities,
    has_plural_pronoun,
    has_pronoun,
    resolve_plural_pronouns,
    resolve_pronouns,
)
from tests.conftest import make_principal

MULTI_PART = (
    "Which team owns IndexCoordinator, what does it depend on, "
    "and which PagerDuty policy handles its escalations?"
)


class TestRouter:
    @pytest.mark.parametrize(
        ("question", "route"),
        [
            ("Hello there", ROUTE_CHITCHAT),
            ("thanks!", ROUTE_CHITCHAT),
            ("What is 12 * (3 + 4)?", ROUTE_CALCULATE),
            ("17 / 4", ROUTE_CALCULATE),
            ("Who owns AuthGateway?", ROUTE_RELATIONSHIP),
            (MULTI_PART, ROUTE_DECOMPOSE),
            ("How long are logs retained in cold storage?", ROUTE_SEARCH),
            ("What changed on 2026-01-15 in the release policy?", ROUTE_SEARCH),
        ],
    )
    def test_routes_by_intent(self, question: str, route: str) -> None:
        assert QueryRouter().route(question).route == route

    def test_every_route_explains_itself(self) -> None:
        assert QueryRouter().route(MULTI_PART).reason


class TestDecomposer:
    def test_splits_and_resolves_pronouns_against_the_subject(self) -> None:
        parts = QuestionDecomposer().decompose(MULTI_PART)
        assert parts == [
            "Which team owns IndexCoordinator?",
            "what does IndexCoordinator depend on?",
            "which PagerDuty policy handles IndexCoordinator's escalations?",
        ]

    def test_single_question_is_returned_unchanged(self) -> None:
        assert QuestionDecomposer().decompose("Who owns AuthGateway?") == ["Who owns AuthGateway?"]


class TestEntitiesAndPronouns:
    def test_extracts_services_ids_codes_and_acronyms(self) -> None:
        found = extract_entities("BillingGateway pages PD-FIN-01 on ERR_SHARD_QUORUM_429 over VPN")
        assert found == ["BillingGateway", "PD-FIN-01", "ERR_SHARD_QUORUM_429", "VPN"]

    def test_pronoun_resolution(self) -> None:
        assert has_pronoun("what does it depend on")
        assert not has_pronoun("what does AuthGateway depend on")
        assert resolve_pronouns("who is paged for its failures", "AuthGateway") == (
            "who is paged for AuthGateway's failures"
        )


    def test_plural_pronouns_need_two_entities_and_never_guess_with_one(self) -> None:
        assert has_plural_pronoun("how do they compare") and not has_plural_pronoun("how does it compare")
        assert resolve_plural_pronouns("how do they compare?", ["AuthGateway", "ShardRouter"]) == (
            "how do AuthGateway and ShardRouter compare?"
        )
        assert resolve_plural_pronouns("who owns their pager?", ["A1", "B2"]) == "who owns A1 and B2's pager?"
        assert resolve_plural_pronouns("how do they compare?", ["AuthGateway"]) == "how do they compare?"


class TestCalculatorTool:
    @pytest.mark.parametrize(
        ("expression", "expected"), [("12 * (3 + 4)", "84"), ("2 ** 10", "1024"), ("10 / 4", "2.5")]
    )
    def test_exact_arithmetic(self, expression: str, expected: str, engineer) -> None:
        assert CalculatorTool().run(expression, engineer).output.endswith(f"= {expected}")

    @pytest.mark.parametrize(
        "hostile", ["__import__('os').system('id')", "9 ** 9 ** 9", "1 / 0", "(" * 80 + "1" + ")" * 80]
    )
    def test_refuses_hostile_input_without_executing_it(self, hostile: str, engineer) -> None:
        result = CalculatorTool().run(hostile, engineer)
        assert result.ok is False


class TestController:
    def test_chitchat_and_arithmetic_use_no_retrieval(self, handbook_engine, engineer) -> None:
        agent = AgenticRAGController(handbook_engine)
        hello = agent.run("hello", engineer)
        assert hello.stop_reason == STOP_NO_RETRIEVAL and hello.tool_calls == 0
        maths = agent.run("What is 6 * 7?", engineer)
        assert maths.answer.endswith("= 42") and maths.tool_calls == 1

    def test_multi_part_question_is_answered_part_by_part(self, handbook_engine, engineer) -> None:
        run = AgenticRAGController(handbook_engine).run(MULTI_PART, engineer)
        assert run.plan.route == ROUTE_DECOMPOSE and len(run.sub_questions) == 3
        assert "PD-SRE-02" in run.answer and "ShardRouter" in run.answer
        assert run.stop_reason == STOP_COMPLETED
        assert run.citations and len({c.chunk_id for c in run.citations}) == len(run.citations)
        sentences = split_cited_sentences(run.answer)
        assert len(sentences) == len(set(sentences))  # overlapping sub-answers are not repeated

    def test_relationship_route_consults_the_graph_first(self, handbook_engine, engineer) -> None:
        run = AgenticRAGController(handbook_engine).run("Who owns AuthGateway?", engineer)
        assert [s.tool for s in run.steps] == ["graph_lookup", "search_knowledge"]
        assert "IdentityTeam" in run.answer

    def test_tool_call_budget_is_a_hard_limit(self, handbook_engine, engineer) -> None:
        run = AgenticRAGController(handbook_engine, max_tool_calls=2).run(MULTI_PART, engineer)
        assert run.tool_calls == 2 < len(run.sub_questions)
        assert run.stop_reason == STOP_BUDGET_EXHAUSTED
        assert "Could not verify" in run.answer
        assert "which PagerDuty policy handles IndexCoordinator's escalations?" in run.answer.split("Could not verify")[1]

    def test_agent_cannot_read_more_than_its_user(self, handbook_engine, engineer, admin) -> None:
        question = "What is the base salary band for L5 engineers?"
        agent = AgenticRAGController(handbook_engine)
        denied = agent.run(question, engineer)
        assert "215000" not in denied.answer and "175000" not in denied.answer
        assert denied.stop_reason == STOP_NO_EVIDENCE
        allowed = agent.run(question, admin)
        assert "175000" in allowed.answer

    def test_reflection_gate_rejects_faithful_but_useless_answers(self, handbook_engine, engineer) -> None:
        run = AgenticRAGController(handbook_engine).run(
            "What is the quantum coherence time of qubits on Mars?", engineer
        )
        assert run.stop_reason == STOP_NO_EVIDENCE
        assert "SECURITY" not in run.answer


class TestReflection:
    def test_good_answer_is_accepted_irrelevant_one_is_not(self, handbook_engine, engineer) -> None:
        reflector = SelfReflector()
        question = "How long are logs retained in cold storage?"
        good = handbook_engine.query(question, principal=engineer, use_cache=False)
        tokens = reflector.reflect(question, good.answer, good.retrieved_chunks)
        assert tokens.retrieve and tokens.support == SUPPORT_FULLY and tokens.accepted

        off_topic = handbook_engine.query(
            "What is the quantum coherence time of qubits on Mars?", principal=engineer, use_cache=False
        )
        assert not reflector.reflect("Mars qubit coherence", off_topic.answer, off_topic.retrieved_chunks).accepted

    def test_should_retrieve_follows_the_router(self) -> None:
        reflector = SelfReflector()
        assert not reflector.should_retrieve("hello") and not reflector.should_retrieve("2 + 2")
        assert reflector.should_retrieve("How long are logs retained?")


class TestConversation:
    def test_rewriter_resolves_followups(self) -> None:
        history = [Turn("Who owns IndexCoordinator?", "Who owns IndexCoordinator?", "PlatformSRE owns it.")]
        rewriter = HistoryAwareRewriter()
        assert rewriter.rewrite("What does it depend on?", history) == "What does IndexCoordinator depend on?"
        assert rewriter.rewrite("And its pager policy?", history) == "And IndexCoordinator's pager policy?"
        assert rewriter.rewrite("What about the VPN setup?", history) == "What about the VPN setup?"
        assert rewriter.rewrite("Who owns AuthGateway?", history) == "Who owns AuthGateway?"
        assert rewriter.rewrite("hello", []) == "hello"

    def test_plural_follow_up_names_both_recent_entities(self) -> None:
        history = [
            Turn("Who owns IndexCoordinator?", "Who owns IndexCoordinator?", "PlatformSRE."),
            Turn("What does AuthGateway depend on?", "What does AuthGateway depend on?", "IdentityStore."),
        ]
        assert HistoryAwareRewriter().rewrite("How do they compare?", history) == (
            "How do IndexCoordinator and AuthGateway compare?"
        )
        assert HistoryAwareRewriter().rewrite("How do they compare?", history[:1]) == "How do they compare?"

    def test_follow_up_questions_work_end_to_end(self, handbook_engine, engineer) -> None:
        chat = ConversationalRAG(handbook_engine)
        sid = chat.start(engineer)
        chat.ask(sid, "Who owns IndexCoordinator?", engineer)
        turn = chat.ask(sid, "What does it depend on?", engineer)
        assert turn.standalone_question == "What does IndexCoordinator depend on?"
        assert "ShardRouter" in turn.response.answer

    def test_sessions_are_bound_to_their_owner(self, handbook_engine, engineer) -> None:
        chat = ConversationalRAG(handbook_engine)
        sid = chat.start(engineer)
        intruders = [
            make_principal("engineer", name="someone_else"),
            make_principal("engineer", tenant="globex_inc", name=engineer.principal_id),
        ]
        for intruder in intruders:
            with pytest.raises(KeyError):
                chat.ask(sid, "What did we discuss?", intruder)
        with pytest.raises(KeyError):  # an unknown id looks identical: no existence oracle
            chat.ask("does-not-exist", "hi", engineer)

    def test_memory_window_is_bounded_and_sessions_can_be_deleted(self, engineer) -> None:
        store = SessionStore()
        session = store.create(engineer)
        for i in range(CONVERSATION_MAX_TURNS + 4):
            session.add(Turn(f"q{i}", f"q{i}", "a"))
        assert len(session.turns) == CONVERSATION_MAX_TURNS
        store.delete(session.session_id, engineer)
        with pytest.raises(KeyError):
            store.get(session.session_id, engineer)
