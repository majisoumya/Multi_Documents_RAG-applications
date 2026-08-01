"""
Verification script to measure Parallel 5-Agent Swarm execution speed and agent events.
"""

import sys
import time
import logging

if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

from src.orchestrator.chat_service import ChatService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def verify_parallel_performance():
    print("=" * 60)
    print("TESTING PARALLEL 5-AGENT SWARM EXECUTION SPEED")
    print("=" * 60)

    service = ChatService()
    question = "What is the core topic of the document?"

    start_time = time.time()
    response = service.chat(question=question, top_k=5)
    elapsed = time.time() - start_time

    print(f"\nExecution Completed in: {elapsed:.2f} seconds!")
    print(f"Session ID: {response.conversation_id}")
    print(f"Answer Preview: {response.answer[:150]}...")
    print(f"Route: {response.retrieval_result.retrieval_metadata.get('supervisor_route')}")
    print(f"Trace: {response.retrieval_result.retrieval_metadata.get('trace')}")
    print("=" * 60)

if __name__ == "__main__":
    verify_parallel_performance()

