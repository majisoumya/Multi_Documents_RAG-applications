'use client';

import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { motion } from 'framer-motion';
import { User, Sparkles, CheckCircle2, HelpCircle, ArrowRight, Activity } from 'lucide-react';
import { ChatMessage } from '@/types/chat';
import CodeBlock from './CodeBlock';
import SourceCollapsible from './SourceCollapsible';

interface ChatMessageItemProps {
  message: ChatMessage;
  onFollowUpClick?: (question: string) => void;
  onInspectTrace?: (msg: ChatMessage) => void;
}

export default function ChatMessageItem({ message, onFollowUpClick, onInspectTrace }: ChatMessageItemProps) {
  const isUser = message.role === 'user';
  const meta = message.metadata || {};

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, ease: 'easeOut' }}
      className="w-full transition-colors bg-transparent py-5 md:py-6"
    >
      <div className="max-w-4xl mx-auto px-4 md:px-6 flex gap-4 md:gap-6">
        {/* User Message - Right aligned sleek ChatGPT pill */}
        {isUser ? (
          <div className="ml-auto flex items-start gap-3 max-w-[85%] sm:max-w-[75%]">
            <div className="bg-neutral-100 dark:bg-[#212126] text-neutral-900 dark:text-neutral-100 px-5 py-3.5 rounded-3xl text-sm leading-relaxed font-normal break-words">
              {message.content}
            </div>
          </div>
        ) : (
          /* Assistant Message - Centered ChatGPT style layout with rich formatting */
          <>
            {/* Avatar */}
            <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-violet-600 via-purple-600 to-indigo-600 text-white flex items-center justify-center shrink-0 shadow-md shadow-violet-500/20 mt-1">
              <Sparkles className="w-4 h-4" />
            </div>

            {/* Message Body */}
            <div className="flex-1 space-y-4 overflow-hidden min-w-0">
              {/* Header */}
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-neutral-700 dark:text-neutral-300 tracking-wide">
                  OmniDoc AI
                </span>
                <div className="flex items-center gap-2">
                  {onInspectTrace && (
                    <button
                      onClick={() => onInspectTrace(message)}
                      className="px-2 py-0.5 rounded-full bg-violet-500/10 hover:bg-violet-500/20 text-violet-600 dark:text-violet-300 border border-violet-500/30 text-[10px] font-medium flex items-center gap-1 transition-all active:scale-95"
                    >
                      <Activity className="w-3 h-3 text-violet-500 animate-pulse" />
                      <span>Inspect Trace</span>
                    </button>
                  )}
                  {typeof meta.confidence === 'number' && !isNaN(meta.confidence) && (
                    <span className="px-2.5 py-0.5 rounded-full bg-violet-100 dark:bg-violet-500/10 text-violet-700 dark:text-violet-300 border border-violet-200 dark:border-violet-500/20 font-mono text-[10px] flex items-center gap-1 shadow-sm">
                      <CheckCircle2 className="w-3 h-3 text-violet-600 dark:text-violet-400" />
                      <span>{(meta.confidence * 100).toFixed(0)}% Confidence</span>
                    </span>
                  )}
                </div>
              </div>

              {/* Structured Executive Summary if available */}
              {meta.summary && (
                <div className="p-4 rounded-2xl bg-violet-50 dark:bg-transparent dark:bg-gradient-to-r dark:from-violet-950/40 dark:to-indigo-950/30 border border-violet-200 dark:border-violet-500/30 text-xs text-violet-900 dark:text-violet-200/90 leading-relaxed shadow-sm dark:shadow-inner">
                  <span className="font-semibold uppercase tracking-wider text-[10px] text-violet-600 dark:text-violet-400 block mb-1 flex items-center gap-1.5">
                    <Sparkles className="w-3 h-3" /> Executive Summary
                  </span>
                  {meta.summary}
                </div>
              )}

              {/* Rich Markdown Content using Tailwind Typography */}
              <div className="prose prose-sm md:prose-base max-w-none prose-pre:p-0 prose-pre:bg-transparent w-full">
                {!message.content ? (
                  <div className="flex-1 space-y-4 pt-3 pb-2 w-full max-w-2xl">
                    <div className="h-2.5 bg-neutral-200 dark:bg-neutral-800 rounded-full w-full animate-pulse" />
                    <div className="h-2.5 bg-neutral-200 dark:bg-neutral-800 rounded-full w-[90%] animate-pulse" />
                    <div className="h-2.5 bg-neutral-200 dark:bg-neutral-800 rounded-full w-[95%] animate-pulse" />
                    <div className="h-2.5 bg-neutral-200 dark:bg-neutral-800 rounded-full w-[70%] animate-pulse" />
                  </div>
                ) : (
                  <ReactMarkdown
                    remarkPlugins={[remarkGfm]}
                    components={{
                      code({ node, inline, className, children, ...props }: any) {
                        const match = /language-(\w+)/.exec(className || '');
                        const codeString = String(children).replace(/\n$/, '');
                        if (!inline && match) {
                          return <CodeBlock language={match[1]} value={codeString} />;
                        }
                        if (!inline && codeString.includes('\n')) {
                          return <CodeBlock language="text" value={codeString} />;
                        }
                        return (
                          <code className="px-1.5 py-0.5 rounded-md bg-neutral-100 dark:bg-neutral-800 text-violet-600 dark:text-violet-300 font-mono text-xs border border-neutral-200 dark:border-neutral-700 font-semibold" {...props}>
                            {children}
                          </code>
                        );
                      },
                      table({ children }) {
                        return (
                          <div className="overflow-x-auto my-5 border border-neutral-200 dark:border-neutral-800 rounded-xl shadow-sm dark:shadow-lg">
                            <table className="w-full text-left text-sm border-collapse">{children}</table>
                          </div>
                        );
                      }
                    }}
                  >
                    {message.content}
                  </ReactMarkdown>
                )}
              </div>

              {/* Structured Key Points if available */}
              {meta.key_points && meta.key_points.length > 0 && (
                <div className="space-y-2 pt-3">
                  <span className="font-semibold text-neutral-500 dark:text-neutral-400 uppercase tracking-wider text-[10px] flex items-center gap-1.5">
                    <Sparkles className="w-3 h-3 text-violet-500 dark:text-violet-400" /> Key Takeaways
                  </span>
                  <ul className="grid grid-cols-1 gap-2">
                    {meta.key_points.map((pt: string, idx: number) => (
                      <li key={idx} className="flex items-start gap-2.5 text-xs text-neutral-700 dark:text-neutral-300 bg-neutral-100 dark:bg-neutral-900/60 p-3 rounded-xl border border-neutral-200 dark:border-neutral-800/80 shadow-sm">
                        <span className="w-2 h-2 rounded-full bg-violet-500 dark:bg-violet-400 mt-1 shrink-0 shadow-sm shadow-violet-400/50"></span>
                        <span className="leading-relaxed">{pt}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Expandable Source References & Citations */}
              <SourceCollapsible
                retrievalResult={meta.retrieval_result}
                sources={meta.sources}
              />

              {/* Interactive Follow-up Questions */}
              {meta.follow_up_questions && meta.follow_up_questions.length > 0 && (
                <div className="pt-3 border-t border-neutral-200 dark:border-neutral-800/60 space-y-2">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-neutral-500 dark:text-neutral-400 uppercase tracking-wider">
                    <HelpCircle className="w-3.5 h-3.5 text-violet-500 dark:text-violet-400" />
                    <span>Suggested Follow-ups</span>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {meta.follow_up_questions.map((q: string, idx: number) => (
                      <button
                        key={idx}
                        onClick={() => onFollowUpClick && onFollowUpClick(q)}
                        className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-neutral-50 hover:bg-violet-50 dark:bg-neutral-900/80 dark:hover:bg-violet-950/40 border border-neutral-200 hover:border-violet-300 dark:border-neutral-800 dark:hover:border-violet-500/50 text-xs text-neutral-700 dark:text-neutral-300 hover:text-violet-700 dark:hover:text-violet-200 transition-all text-left active:scale-95 group"
                      >
                        <span>"{q}"</span>
                        <ArrowRight className="w-3 h-3 text-neutral-400 dark:text-neutral-500 group-hover:text-violet-600 dark:group-hover:text-violet-400 group-hover:translate-x-0.5 transition-all" />
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </motion.div>
  );
}
