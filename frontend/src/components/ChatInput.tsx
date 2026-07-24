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
        className="relative flex flex-col bg-chat-input-bg border border-chat-input-border rounded-3xl focus-within:border-neutral-300 dark:focus-within:border-violet-500/60 transition-all overflow-hidden shadow-sm"
      >
        {/* Top toolbar actions */}
        <div className="flex items-center justify-between px-4 pt-2.5 pb-1 text-xs">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onOpenSourceModal}
              className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-violet-100 dark:bg-violet-500/20 border border-violet-200 dark:border-violet-500/30 hover:bg-violet-200 dark:hover:bg-violet-500/30 text-violet-700 dark:text-violet-300 transition-all shadow-sm font-medium"
            >
              <FolderPlus className="w-3.5 h-3.5" />
              <span>Add Context</span>
            </button>
            <span className="text-neutral-400 dark:text-neutral-600">|</span>
            <span className="flex items-center gap-1.5 text-emerald-600 dark:text-emerald-400">
              <Zap className="w-3.5 h-3.5" />
              <span>Deep Search Active</span>
            </span>
          </div>
          <div className="flex items-center gap-2 text-neutral-500">
            <label className="flex items-center gap-1.5 cursor-pointer hover:text-neutral-700 dark:hover:text-neutral-300">
              <input
                type="checkbox"
                checked={useStreaming}
                onChange={(e) => setUseStreaming(e.target.checked)}
                className="w-3 h-3 rounded-sm border-neutral-300 dark:border-neutral-700 bg-neutral-100 dark:bg-neutral-800 text-violet-500 focus:ring-violet-500/30"
              />
              <span>Stream</span>
            </label>
          </div>
        </div>

        {/* Input Area */}
        <div className="relative flex items-end p-2">
          <textarea
            ref={textareaRef}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={disabled || isStreamingActive}
            placeholder={isStreamingActive ? "Generating response..." : "Ask a question about your documents..."}
            className="w-full max-h-48 px-3 py-2.5 bg-transparent text-neutral-800 dark:text-neutral-100 placeholder:text-neutral-400 dark:placeholder:text-neutral-500 focus:outline-none resize-none font-medium text-[15px] scrollbar-thin scrollbar-thumb-neutral-200 dark:scrollbar-thumb-neutral-800 disabled:opacity-50"
            rows={1}
          />
          
          <div className="absolute right-3 bottom-3 flex items-center gap-2">
            {isStreamingActive ? (
              <button
                type="button"
                onClick={onStopStreaming}
                className="p-2 rounded-xl bg-red-50 hover:bg-red-100 dark:bg-red-500/20 dark:hover:bg-red-500/30 text-red-600 dark:text-red-400 transition-all group"
                title="Stop Generating"
              >
                <StopCircle className="w-5 h-5 group-hover:scale-110 transition-transform" />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!text.trim() || disabled}
                className="p-2 rounded-xl bg-violet-600 hover:bg-violet-500 text-white disabled:bg-neutral-200 dark:disabled:bg-neutral-800 disabled:text-neutral-400 dark:disabled:text-neutral-500 transition-all group shadow-md"
                title="Send Message"
              >
                <Send className={`w-5 h-5 ${text.trim() && !disabled ? 'group-hover:translate-x-0.5 group-hover:-translate-y-0.5 transition-transform' : ''}`} />
              </button>
            )}
          </div>
        </div>
      </form>
      
      <div className="mt-3 flex items-center justify-center gap-1.5 text-[10px] text-neutral-400 font-medium">
        <Sparkles className="w-3 h-3 text-violet-400" />
        <span>AI models can make mistakes. Verify critical information with provided source citations.</span>
      </div>
    </div>
  );
}
