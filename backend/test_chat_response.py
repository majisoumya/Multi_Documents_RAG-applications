import json
from src.models.schemas import RetrievalResult, ChatResponse, RAGResponse
from langchain_core.documents import Document

doc = Document(page_content='hello')
rr = RetrievalResult(original_question='q', rewritten_question='q', generated_queries=[], selected_chunks=[doc], relevance_scores=[1.0], source_metadata=[{}])
rag = RAGResponse(answer='a', summary='s', key_points=[], sources=[], confidence=1.0, follow_up_questions=[])
cr = ChatResponse(conversation_id='1', question='q', answer='a', summary='s', key_points=[], sources=[], confidence=1.0, follow_up_questions=[], retrieval_result=rr, rag_response=rag)

print(json.dumps(cr.model_dump(mode="json")))
