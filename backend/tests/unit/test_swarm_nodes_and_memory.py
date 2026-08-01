"""
Comprehensive Automated PyTest Suite for 5-Agent Swarm Nodes, Cache, and Memory.

Covers:
- Planner Node (`planner_node`)
- Supervisor Node (`supervisor_verification_node`)
- Retriever Node (`retriever_agent_node`)
- Web Search Node (`web_search_agent_node`)
- Writer Node (`writer_agent_node`)
- Critic Node (`critic_agent_node`)
- Semantic Cache (`SemanticCache`)
- Conversation Memory (`SQLAlchemyConversationManager`)

Test Scenarios Matrix:
- Normal Input
- Empty Input
- Invalid Input
- Missing Documents
- Long Context
- Multiple Files
"""

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage

from src.agents.state import AgentState
from src.agents.planner import planner_node
from src.agents.supervisor import supervisor_verification_node, is_explicit_approval_message
from src.agents.retriever_agent import retriever_agent_node
from src.agents.web_search_agent import web_search_agent_node, _extract_real_user_question
from src.agents.writer_agent import writer_agent_node
from src.agents.critic_agent import critic_agent_node
from src.memory.semantic_cache import SemanticCache
from src.memory.chat_history import SQLAlchemyConversationManager
from src.models.schemas import RAGResponse, RetrievalResult, ChatResponse


# ==============================================================================
# FIXTURES
# ==============================================================================

@pytest.fixture
def mock_retrieval_pipeline():
    """Mock RetrievalPipeline returning predictable selected chunks."""
    pipeline = MagicMock()
    doc1 = Document(
        page_content="Soumyadip Maji is an AI Engineer specializing in LLMs and RAG systems.",
        metadata={"document_id": "doc-uuid-1", "chunk_id": "c1", "source_type": "pdf", "title": "Resume.pdf"}
    )
    doc2 = Document(
        page_content="Brainware University major in Artificial Intelligence and Machine Learning.",
        metadata={"document_id": "doc-uuid-2", "chunk_id": "c2", "source_type": "pdf", "title": "Education.pdf"}
    )
    res = RetrievalResult(
        original_question="What are Soumyadip's skills?",
        rewritten_question="What are Soumyadip's skills?",
        generated_queries=["What are Soumyadip's skills?"],
        selected_chunks=[doc1, doc2],
        relevance_scores=[0.92, 0.85],
        source_metadata=[doc1.metadata, doc2.metadata],
    )
    pipeline.run.return_value = res
    return pipeline


@pytest.fixture
def mock_generator():
    """Mock StructuredGenerator returning valid RAGResponse."""
    generator = MagicMock()
    generator.generate.return_value = RAGResponse(
        answer="### **Soumyadip Maji's Skills**\nSoumyadip Maji is an AI Engineer specializing in LLMs.",
        summary="Overview of Soumyadip Maji's technical expertise.",
        key_points=["AI Engineer", "LLMs & RAG"],
        sources=["Resume.pdf"],
        confidence=0.95,
        follow_up_questions=["What projects has he built?"],
    )
    return generator


# ==============================================================================
# 1. PLANNER NODE TESTS
# ==============================================================================

class TestPlannerNode:
    """Test Suite for Planner Agent (`planner_node`)."""

    @patch("src.config.settings.get_groq_smart_llm")
    def test_normal_input(self, mock_llm_getter):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = '{"plan_steps": ["Analyze query", "Retrieve docs"], "rewritten_query": "Clean query"}'
        mock_llm_getter.return_value = mock_llm

        state: AgentState = {
            "question": "Tell me about RAG architecture",
            "messages": [HumanMessage(content="Tell me about RAG architecture")],
            "planning_attempts": 0,
        }
        res = planner_node(state)
        assert len(res["plan_steps"]) == 2
        assert res["rewritten_query"] == "Clean query"
        assert res["planning_attempts"] == 1

    @patch("src.config.settings.get_groq_smart_llm")
    def test_empty_input(self, mock_llm_getter):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = '{"plan_steps": ["Default step"], "rewritten_query": ""}'
        mock_llm_getter.return_value = mock_llm

        state: AgentState = {"question": "", "planning_attempts": 0}
        res = planner_node(state)
        assert len(res["plan_steps"]) >= 1

    @patch("src.config.settings.get_groq_smart_llm")
    def test_invalid_input_json_parse_fallback(self, mock_llm_getter):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = "INVALID NON-JSON RESPONSE"
        mock_llm_getter.return_value = mock_llm

        state: AgentState = {"question": "Invalid JSON test", "planning_attempts": 0}
        res = planner_node(state)
        assert "plan_steps" in res
        assert res["rewritten_query"] == "Invalid JSON test"

    @patch("src.config.settings.get_groq_smart_llm")
    def test_long_context_input(self, mock_llm_getter):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = '{"plan_steps": ["Process long context"], "rewritten_query": "Long question"}'
        mock_llm_getter.return_value = mock_llm

        long_q = "Explain " + "very long text " * 200
        state: AgentState = {"question": long_q, "planning_attempts": 0}
        res = planner_node(state)
        assert "plan_steps" in res


# ==============================================================================
# 2. SUPERVISOR NODE TESTS
# ==============================================================================

class TestSupervisorNode:
    """Test Suite for Supervisor Agent (`supervisor_verification_node`)."""

    @patch("src.config.settings.get_groq_fast_llm")
    def test_normal_input_with_docs(self, mock_llm_getter):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = '{"is_plan_valid": true, "supervisor_critique": "Good", "route": "RETRIEVER_AGENT", "rationale": "Docs exist"}'
        mock_llm_getter.return_value = mock_llm

        state: AgentState = {
            "question": "What is in the document?",
            "plan_steps": ["Step 1"],
            "has_uploaded_docs": True,
            "planning_attempts": 1,
        }
        res = supervisor_verification_node(state)
        assert res["is_plan_valid"] is True
        assert res["route"] == "RETRIEVER_AGENT"
        assert res["web_search_approved"] is False

    @patch("src.config.settings.get_groq_fast_llm")
    def test_web_search_approval_detection(self, mock_llm_getter):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = '{"is_plan_valid": true, "supervisor_critique": "User approved", "route": "WEB_SEARCH_AGENT", "rationale": "Web search requested"}'
        mock_llm_getter.return_value = mock_llm

        state: AgentState = {
            "question": "yes, search the web",
            "plan_steps": [],
            "has_uploaded_docs": False,
            "planning_attempts": 1,
        }
        res = supervisor_verification_node(state)
        assert res["route"] == "WEB_SEARCH_AGENT"
        assert res["web_search_approved"] is True

    @patch("src.config.settings.get_groq_fast_llm")
    def test_missing_documents_fallback(self, mock_llm_getter):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = '{"is_plan_valid": true, "supervisor_critique": "No docs", "route": "WEB_SEARCH_AGENT", "rationale": "No docs"}'
        mock_llm_getter.return_value = mock_llm

        state: AgentState = {
            "question": "Tell me recent news",
            "plan_steps": [],
            "has_uploaded_docs": False,
            "planning_attempts": 1,
        }
        res = supervisor_verification_node(state)
        assert res["route"] == "WEB_SEARCH_AGENT"

    def test_is_explicit_approval_phrases(self):
        assert is_explicit_approval_message("yes") is True
        assert is_explicit_approval_message("search the web") is True
        assert is_explicit_approval_message("what is AI?") is False


# ==============================================================================
# 3. RETRIEVER NODE TESTS
# ==============================================================================

class TestRetrieverNode:
    """Test Suite for Retriever Agent (`retriever_agent_node`)."""

    def test_normal_input(self, mock_retrieval_pipeline):
        state: AgentState = {
            "question": "What are Soumyadip's skills?",
            "rewritten_query": "What are Soumyadip's skills?",
        }
        res = retriever_agent_node(state, mock_retrieval_pipeline, active_ids=["doc-uuid-1"])
        assert len(res["retrieved_chunks"]) == 2
        assert res["out_of_context"] is False

    def test_missing_documents_fallback_search(self):
        empty_pipeline = MagicMock()
        empty_res = RetrievalResult(
            original_question="Unknown topic",
            rewritten_question="Unknown topic",
            generated_queries=["Unknown topic"],
            selected_chunks=[],
            relevance_scores=[],
            source_metadata=[],
        )
        empty_pipeline.run.return_value = empty_res

        state: AgentState = {"question": "Unknown topic"}
        res = retriever_agent_node(state, empty_pipeline, active_ids=["missing-doc"])
        assert len(res["retrieved_chunks"]) == 0
        assert res["out_of_context"] is True

    def test_multiple_files_filter_conditions(self, mock_retrieval_pipeline):
        state: AgentState = {"question": "Compare docs"}
        active_ids = ["doc-1", "doc-2", "doc-3"]
        res = retriever_agent_node(state, mock_retrieval_pipeline, active_ids=active_ids)
        mock_retrieval_pipeline.run.assert_called_with(
            question="Compare docs",
            top_k=5,
            filter_conditions={"document_id": active_ids},
        )
        assert len(res["retrieved_chunks"]) > 0


# ==============================================================================
# 4. WEB SEARCH NODE TESTS
# ==============================================================================

class TestWebSearchNode:
    """Test Suite for Web Search Agent (`web_search_agent_node`)."""

    @patch("src.agents.web_search_agent._execute_web_search")
    def test_user_approved_forced_web_search(self, mock_search):
        mock_search.return_value = [{"title": "Web Hit", "snippet": "Result text", "url": "https://example.com"}]
        state: AgentState = {
            "question": "yes",
            "web_search_approved": True,
            "messages": [HumanMessage(content="Who won the 2026 World Cup?"), HumanMessage(content="yes")],
        }
        res = web_search_agent_node(state)
        assert len(res["web_evidence"]) == 1
        assert res["web_evidence"][0]["title"] == "Web Hit"

    def test_extract_real_user_question_helper(self):
        msgs = [HumanMessage(content="Who is the president of France?"), AIMessage(content="Would you like me to search?")]
        extracted = _extract_real_user_question(msgs, "yes")
        assert extracted == "Who is the president of France?"


# ==============================================================================
# 5. WRITER NODE TESTS
# ==============================================================================

class TestWriterNode:
    """Test Suite for Writer Agent (`writer_agent_node`)."""

    def test_normal_input_with_chunks(self, mock_generator):
        doc1 = Document(page_content="Text chunk 1", metadata={"title": "Doc1"})
        state: AgentState = {
            "question": "What is AI?",
            "retrieved_chunks": [doc1],
            "web_evidence": [],
            "messages": [],
            "writer_attempts": 0,
            "out_of_context": False,
            "web_search_approved": False,
        }
        res = writer_agent_node(state, mock_generator)
        assert "draft_answer" in res
        assert "final_response" in res
        assert res["writer_attempts"] == 1

    def test_zero_chunks_renders_hitl_prompt(self, mock_generator):
        state: AgentState = {
            "question": "Unknowable topic",
            "retrieved_chunks": [],
            "web_evidence": [],
            "messages": [],
            "writer_attempts": 0,
            "out_of_context": True,
            "web_search_approved": False,
        }
        res = writer_agent_node(state, mock_generator)
        assert "couldn't find this information in your uploaded documents" in res["draft_answer"]
        assert "Would you like me to search the web" in res["draft_answer"]



# ==============================================================================
# 6. CRITIC NODE TESTS
# ==============================================================================

class TestCriticNode:
    """Test Suite for Critic Agent (`critic_agent_node`)."""

    @patch("src.config.settings.get_groq_smart_llm")
    def test_valid_draft_audit(self, mock_llm_getter):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = '{"is_answer_valid": true, "retrieval_needed": false, "suggested_search_query": "", "critic_notes": "Grounding verified."}'
        mock_llm_getter.return_value = mock_llm

        doc1 = Document(page_content="Soumyadip is an AI engineer.")
        state: AgentState = {
            "question": "Who is Soumyadip?",
            "draft_answer": "Soumyadip is an AI engineer.",
            "retrieved_chunks": [doc1],
            "writer_attempts": 1,
            "retrieval_attempts": 0,
        }
        res = critic_agent_node(state)
        assert res["is_answer_valid"] is True
        assert res["retrieval_needed"] is False

    @patch("src.config.settings.get_groq_smart_llm")
    def test_max_attempts_auto_approval(self, mock_llm_getter):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value.content = '{"is_answer_valid": true, "retrieval_needed": false, "suggested_search_query": "", "critic_notes": "Max attempts reached; auto-approving draft."}'
        mock_llm_getter.return_value = mock_llm

        state: AgentState = {
            "question": "Hard query",
            "draft_answer": "Draft",
            "writer_attempts": 3,
            "retrieval_attempts": 3,
        }
        res = critic_agent_node(state)
        assert res["is_answer_valid"] is True
        assert "Max attempts reached" in res["critic_notes"]


# ==============================================================================
# 7. CACHE & MEMORY TESTS
# ==============================================================================

class TestSemanticCacheAndMemory:
    """Test Suite for SemanticCache and SQLAlchemyConversationManager."""

    def test_cache_set_and_get(self):
        cache = SemanticCache(max_entries=100)
        cache.clear()
        rag_res = RAGResponse(
            answer="Cached answer text",
            summary="Summary",
            key_points=["Key 1"],
            sources=["Source 1"],
            confidence=0.9,
            follow_up_questions=[],
        )
        ret_res = RetrievalResult(
            original_question="What is RAG?",
            rewritten_question="What is RAG?",
            generated_queries=["What is RAG?"],
            selected_chunks=[],
            relevance_scores=[],
            source_metadata=[],
        )
        res_data = ChatResponse(
            conversation_id="test-session",
            question="What is RAG?",
            answer="Cached answer text",
            summary="Summary",
            retrieval_result=ret_res,
            rag_response=rag_res,
        )
        cache.put("What is RAG?", [1.0, 0.0, 0.0], res_data)

        cached_val = cache.get([1.0, 0.0, 0.0])
        assert cached_val is not None
        assert cached_val.answer == "Cached answer text"

    def test_cache_miss(self):
        cache = SemanticCache(max_entries=100)
        assert cache.get([0.0, 0.0, 0.0]) is None


    @patch("src.memory.chat_history.create_engine")
    def test_conversation_manager_initialization(self, mock_engine):
        mgr = SQLAlchemyConversationManager(engine_url="sqlite:///:memory:")
        assert mgr is not None
