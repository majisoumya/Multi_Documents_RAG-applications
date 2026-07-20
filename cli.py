"""
Interactive Terminal CLI for the Production Multi-Source RAG Application (`cli.py`).

Allows you to ingest documents/web pages/YouTube videos and interactively chat
with the end-to-end RAG system right from your terminal.

Usage:
    uv run python cli.py
    # or if activated in virtualenv:
    python cli.py
"""

import logging
import os
import sys
from typing import Optional

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.config.settings import get_settings
from src.orchestrator.chat_service import ChatService
from src.orchestrator.pipeline import IngestionOrchestrator


def setup_logging():
    """Configure clean console logging."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Silence chatty third-party logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("qdrant_client").setLevel(logging.WARNING)


def print_header():
    print("\n" + "=" * 75)
    print(" 🚀 PRODUCTION MULTI-SOURCE RAG INTERACTIVE TERMINAL")
    print("=" * 75)
    print("Commands:")
    print("  /ingest <path_or_url>  - Ingest a local PDF, DOCX, TXT, Website URL, or YouTube link")
    print("  /history               - Show conversation history")
    print("  /new                   - Start a fresh conversation session")
    print("  /help                  - Display this help message")
    print("  /quit or /exit         - Exit the application")
    print("=" * 75 + "\n")


def main():
    setup_logging()
    print_header()

    print("Checking configuration & initializing components...")
    try:
        settings = get_settings()
        ingestor = IngestionOrchestrator()
        chat_service = ChatService()
    except Exception as exc:
        print(f"\n❌ Initialization failed: {exc}")
        print("💡 Hint: Make sure you have created a `.env` file from `.env.example` and set your API keys.")
        sys.exit(1)

    conversation_id: Optional[str] = None
    print("✅ Components loaded successfully! You can now ask questions or ingest sources.\n")

    while True:
        try:
            prompt = input(f"\n[Session: {conversation_id or 'New'}] You > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Goodbye!")
            break

        if not prompt:
            continue

        # Handle CLI commands
        if prompt.lower() in ("/quit", "/exit", "exit", "quit"):
            print("Exiting RAG Terminal. Goodbye!")
            break

        if prompt.lower() == "/help":
            print_header()
            continue

        if prompt.lower() == "/new":
            conversation_id = None
            print("🔄 Started a fresh conversation session.")
            continue

        if prompt.lower().startswith("/ingest"):
            parts = prompt.split(maxsplit=1)
            if len(parts) < 2:
                print("❌ Please specify a file path or URL to ingest. Example: `/ingest data/sample.pdf` or `/ingest https://example.com`")
                continue
            target_uri = parts[1].strip()
            print(f"⏳ Ingesting source: '{target_uri}'...")
            try:
                stats = ingestor.ingest(target_uri)
                doc_id = getattr(stats, "document_id", None) or (stats.get("document_id") if isinstance(stats, dict) else None)
                src_type = getattr(stats, "source_type", None) or (stats.get("source_type") if isinstance(stats, dict) else None)
                chunks_cnt = getattr(stats, "chunks_created", None) or (stats.get("chunks_created") if isinstance(stats, dict) else None)
                status_val = getattr(stats, "status", None) or (stats.get("status") if isinstance(stats, dict) else None)
                err_msg = getattr(stats, "error_message", None) or (stats.get("error_message") if isinstance(stats, dict) else None)
                print(f"\n📊 Ingestion Complete!")
                print(f"   • Document ID:    {doc_id}")
                print(f"   • Source Type:    {src_type}")
                print(f"   • Chunks Created: {chunks_cnt}")
                print(f"   • Status:         {status_val}")
                if err_msg:
                    print(f"   • Note/Warning:   {err_msg}")
            except Exception as exc:
                print(f"❌ Ingestion error: {exc}")
            continue

        if prompt.lower() == "/history":
            if not conversation_id:
                print("No active conversation session yet. Ask a question to start!")
                continue
            history = chat_service.memory_manager.get_conversation_history(conversation_id)
            print(f"\n📜 History for Session [{conversation_id}]:")
            for msg in history:
                prefix = "User" if msg.role == "user" else "Assistant"
                print(f"  [{prefix}]: {msg.content[:100]}{'...' if len(msg.content) > 100 else ''}")
            continue

        # Process standard chat query
        print("⏳ Retrieving context and generating structured response...")
        try:
            response = chat_service.chat(
                question=prompt,
                conversation_id=conversation_id,
            )
            conversation_id = response.conversation_id

            # Display rich formatted response
            print("\n" + "-" * 75)
            print(f"🤖 Assistant (Confidence: {response.confidence})")
            print("-" * 75)
            print(f"📌 Summary: {response.summary}\n")
            print(f"{response.answer}\n")

            if response.key_points:
                print("🎯 Key Takeaways:")
                for kp in response.key_points:
                    print(f"   • {kp}")
                print()

            if response.sources:
                print("📚 Sources Cited:")
                for src in response.sources:
                    print(f"   🔗 {src}")
                print()

            if response.follow_up_questions:
                print("💡 Suggested Follow-ups:")
                for fq in response.follow_up_questions:
                    print(f"   ❓ {fq}")
            print("-" * 75)

        except Exception as exc:
            print(f"\n❌ Error during chat turn: {exc}")
            print("💡 Check your API keys and connection settings in `.env`.")


if __name__ == "__main__":
    main()
