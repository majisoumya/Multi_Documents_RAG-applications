'use client';

import React, { useRef, useEffect } from 'react';
import { Sparkles, MessageSquare, ArrowDown, FolderOpen, Terminal, Activity } from 'lucide-react';
import { AnimatePresence } from 'framer-motion';
import { ChatMessage } from '@/types/chat';
import ChatMessageItem from './ChatMessageItem';
import LoadingIndicator from './LoadingIndicator';
import ErrorAlert from './ErrorAlert';

interface ChatAreaProps {
  messages: ChatMessage[];
  loading: boolean;
  error: string | null;
  onSendMessage: (text: string, isStreaming: boolean) => void;
  onRetryLast?: () => void;
  onDismissError?: () => void;
  onOpenSourceModal: () => void;
  onToggleTraceSidebar?: () => void;
  onInspectTraceMessage?: (msg: ChatMessage) => void;
  sessionTitle?: string;
}

export default function ChatArea({
  messages,
  loading,
  error,
  onSendMessage,
  onRetryLast,
  onDismissError,
  onOpenSourceModal,
  onToggleTraceSidebar,
  onInspectTraceMessage,
  sessionTitle,
}: ChatAreaProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, loading, error]);

  const starterQuestions = [
    "What is a Large Language Model (LLM) according to GeeksForGeeks?",
    "Explain Qdrant payload filtering and indexing features.",
    "Summarize the key takeaways from the ingested sources.",
    "Compare dense semantic vectors with BM25 sparse keyword search."
  ];

  return (
    <div className="flex-1 flex flex-col h-screen overflow-hidden bg-white dark:bg-[#0c0c0f] relative">
      {/* Top Header Bar */}
      <header className="h-14 shrink-0 px-6 border-b border-neutral-200 dark:border-neutral-800/80 bg-white/80 dark:bg-[#0f0f13]/80 backdrop-blur-md flex items-center justify-between z-30">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-neutral-800 dark:text-white">
            <MessageSquare className="w-4 h-4 text-violet-600 dark:text-violet-400" />
            <span>{sessionTitle || 'Interactive RAG Assistant'}</span>
          </div>
          <span className="hidden md:inline-block px-2.5 py-0.5 rounded-full bg-emerald-100 dark:bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border border-emerald-300 dark:border-emerald-500/20 text-xs font-mono">
            Hybrid RRF + Re-Ranker Active
          </span>
        </div>

        <div className="flex items-center gap-3">
          {onToggleTraceSidebar && (
            <button
              onClick={onToggleTraceSidebar}
              className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-violet-500/10 hover:bg-violet-500/20 border border-violet-500/30 text-violet-600 dark:text-violet-300 transition-all text-xs font-medium shadow-sm active:scale-95"
            >
              <Activity className="w-3.5 h-3.5 text-violet-500 animate-pulse" />
              <span>Execution Trace & Evidence</span>
            </button>
          )}

          <button
            onClick={onOpenSourceModal}
            className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-violet-600/15 hover:bg-violet-600/25 border border-violet-500/30 text-violet-300 hover:text-white transition-all text-xs font-medium"
          >
            <FolderOpen className="w-3.5 h-3.5" />
            <span>Ingest Sources</span>
          </button>
        </div>
      </header>

      {/* Main Messages Scrollable Area */}
      <div
        ref={scrollRef}
        className="flex-1 overflow-y-auto overflow-x-hidden scrollbar-thin scrollbar-thumb-neutral-800"
      >
        {messages.length === 0 && !loading ? (
          /* Empty State / Welcome Screen */
          <div className="h-full flex flex-col items-center justify-center p-6 text-center max-w-2xl mx-auto animate-in fade-in duration-300">
            <div className="w-16 h-16 rounded-3xl bg-gradient-to-tr from-violet-600 via-purple-600 to-indigo-600 flex items-center justify-center shadow-2xl shadow-violet-500/25 mb-6">
              <Sparkles className="w-8 h-8 text-white animate-pulse" />
            </div>

            <h1 className="text-2xl font-bold text-neutral-900 dark:text-white tracking-tight mb-2">
              Welcome to OmniDoc AI
            </h1>
            <p className="text-sm text-neutral-500 dark:text-neutral-400 leading-relaxed mb-8 max-w-lg">
              Your production-grade, multi-source Retrieval-Augmented Generation assistant. Ask questions grounded across your local PDFs, DOCX files, websites, and YouTube video transcripts.
            </p>

            <div className="w-full grid grid-cols-1 sm:grid-cols-2 gap-3 text-left">
              {starterQuestions.map((q, idx) => (
                <button
                  key={idx}
                  onClick={() => onSendMessage(q, true)}
                  className="p-3.5 rounded-xl bg-neutral-100 dark:bg-neutral-900/60 hover:bg-neutral-200 dark:hover:bg-neutral-900 border border-neutral-200 dark:border-neutral-800/80 hover:border-violet-400 dark:hover:border-violet-500/50 text-xs text-neutral-700 dark:text-neutral-300 hover:text-neutral-900 dark:hover:text-white transition-all group flex flex-col justify-between shadow-sm dark:shadow-none"
                >
                  <span className="line-clamp-2 leading-relaxed mb-2 font-medium">"{q}"</span>
                  <span className="text-[10px] text-violet-600 dark:text-violet-400 font-semibold group-hover:translate-x-1 transition-transform flex items-center gap-1">
                    <span>Ask instantly</span> →
                  </span>
                </button>
              ))}
            </div>

            <div className="mt-8 pt-6 border-t border-neutral-200 dark:border-neutral-800/60 flex items-center gap-6 text-xs text-neutral-400 dark:text-neutral-500">
              <span className="flex items-center gap-1.5">
                <Terminal className="w-3.5 h-3.5 text-neutral-400" />
                <span>Supports `/ingest` CLI commands</span>
              </span>
              <span>•</span>
              <span>Cross-Encoder Re-Ranking</span>
              <span>•</span>
              <span>No Hallucination Enforced</span>
            </div>
          </div>
        ) : (
          /* Conversation Messages List */
          <div className="divide-y divide-neutral-200/50 dark:divide-neutral-800/40 pb-6">
            <AnimatePresence initial={false}>
              {messages.map((msg, idx) => (
                <ChatMessageItem
                  key={msg.id || (msg as any).message_id || `msg-${idx}`}
                  message={msg}
                  onFollowUpClick={(q) => onSendMessage(q, true)}
                />
              ))}

              {/* Loading Indicator */}
              {loading && (
                <div key="loading-indicator" className="max-w-4xl mx-auto px-4 md:px-6 py-6">
                  <LoadingIndicator />
                </div>
              )}

              {/* Error State */}
              {error && (
                <div key="error-indicator" className="max-w-4xl mx-auto px-4 md:px-6 py-6">
                  <ErrorAlert
                    error={error}
                    onRetry={onRetryLast}
                    onDismiss={onDismissError}
                  />
                </div>
              )}
            </AnimatePresence>
          </div>
        )}

        <div ref={bottomRef} className="h-4" />
      </div>

      {/* Floating Scroll to Bottom if needed */}
      {messages.length > 3 && (
        <button
          onClick={scrollToBottom}
          className="absolute bottom-24 right-8 p-2.5 rounded-full bg-white dark:bg-neutral-900/90 hover:bg-neutral-100 dark:hover:bg-neutral-800 border border-neutral-200 dark:border-neutral-700 text-neutral-500 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-white shadow-xl shadow-black/5 dark:shadow-none transition-all z-20"
          title="Scroll to Bottom"
        >
          <ArrowDown className="w-4 h-4" />
        </button>
      )}
    </div>
  );
}
