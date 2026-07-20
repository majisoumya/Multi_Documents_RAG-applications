'use client';

import React, { useState, useRef, useEffect } from 'react';
import { Send, StopCircle, Sparkles, FolderPlus, Zap } from 'lucide-react';

interface ChatInputProps {
  onSendMessage: (text: string, isStreaming: boolean) => void;
  onStopStreaming?: () => void;
  onOpenSourceModal: () => void;
  disabled?: boolean;
  isStreamingActive?: boolean;
}

export default function ChatInput({
  onSendMessage,
  onStopStreaming,
  onOpenSourceModal,
  disabled = false,
  isStreamingActive = false,
}: ChatInputProps) {
  const [text, setText] = useState('');
  const [useStreaming, setUseStreaming] = useState(true);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 180)}px`;
    }
  }, [text]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!text.trim() || disabled) return;
    onSendMessage(text.trim(), useStreaming);
    setText('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  return (
    <div className="w-full max-w-4xl mx-auto px-4 pb-6 pt-2">
      <form
        onSubmit={handleSubmit}
        className="relative flex flex-col bg-[#14141a] border border-neutral-800/90 rounded-2xl shadow-xl shadow-black/50 focus-within:border-violet-500/60 transition-all overflow-hidden"
      >
        {/* Top toolbar actions */}
        <div className="flex items-center justify-between px-4 pt-2.5 pb-1 border-b border-neutral-800/50 text-xs">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onOpenSourceModal}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-neutral-900 hover:bg-neutral-800 text-neutral-300 hover:text-white border border-neutral-800 transition-all font-medium"
              title="Add PDF, DOCX, URL, or YouTube Source"
            >
              <FolderPlus className="w-3.5 h-3.5 text-violet-400" />
              <span>+ Ingest Source</span>
            </button>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setUseStreaming(!useStreaming)}
              className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg border transition-all text-xs font-medium ${
                useStreaming
                  ? 'bg-violet-950/40 border-violet-500/40 text-violet-300'
                  : 'bg-neutral-900 border-neutral-800 text-neutral-400 hover:text-neutral-200'
              }`}
              title="Toggle Real-Time SSE Streaming Output"
            >
              <Zap className={`w-3 h-3 ${useStreaming ? 'text-violet-400 animate-pulse' : 'text-neutral-500'}`} />
              <span>{useStreaming ? 'Streaming Mode' : 'Standard JSON'}</span>
            </button>
          </div>
        </div>

        {/* Textarea Area */}
        <div className="flex items-end gap-3 p-3">
          <textarea
            ref={textareaRef}
            rows={1}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={disabled}
            placeholder="Ask anything across your Qdrant vector database (or type /ingest)..."
            className="flex-1 max-h-48 bg-transparent text-sm text-white placeholder-neutral-500 focus:outline-none resize-none leading-relaxed py-1.5 pl-2 scrollbar-thin scrollbar-thumb-neutral-800"
          />

          {isStreamingActive ? (
            <button
              type="button"
              onClick={onStopStreaming}
              className="p-3 rounded-xl bg-red-600 hover:bg-red-500 text-white shadow-lg shadow-red-600/30 transition-all shrink-0 animate-pulse"
              title="Stop Generation"
            >
              <StopCircle className="w-5 h-5" />
            </button>
          ) : (
            <button
              type="submit"
              disabled={disabled || !text.trim()}
              className="p-3 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 hover:from-violet-500 hover:to-indigo-500 text-white shadow-lg shadow-violet-600/25 disabled:opacity-40 disabled:cursor-not-allowed transition-all shrink-0 active:scale-95"
              title="Send Message (Enter)"
            >
              <Send className="w-5 h-5" />
            </button>
          )}
        </div>

        {/* Footer info note */}
        <div className="px-4 pb-2 text-[11px] text-neutral-500 flex items-center justify-between">
          <span>Press <kbd className="px-1 py-0.5 rounded bg-neutral-900 text-neutral-400 border border-neutral-800">Enter</kbd> to send, <kbd className="px-1 py-0.5 rounded bg-neutral-900 text-neutral-400 border border-neutral-800">Shift + Enter</kbd> for newline</span>
          <span className="flex items-center gap-1 text-violet-400/80">
            <Sparkles className="w-3 h-3" />
            <span>Mistral Large + Qdrant RAG</span>
          </span>
        </div>
      </form>
    </div>
  );
}
