'use client';

import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { User, Sparkles, CheckCircle2, HelpCircle, ArrowRight } from 'lucide-react';
import { ChatMessage } from '@/types/chat';
import CodeBlock from './CodeBlock';
import SourceCollapsible from './SourceCollapsible';

interface ChatMessageItemProps {
  message: ChatMessage;
  onFollowUpClick?: (question: string) => void;
}

export default function ChatMessageItem({ message, onFollowUpClick }: ChatMessageItemProps) {
  const isUser = message.role === 'user';
  const meta = message.metadata || {};

  return (
    <div className={`w-full transition-colors ${
      isUser ? 'bg-[#0a0a0d] py-5' : 'bg-[#121217]/80 border-y border-neutral-800/40 py-6'
    }`}>
      <div className="max-w-4xl mx-auto px-4 md:px-6 flex gap-4 md:gap-6">
        {/* User Message - Right aligned sleek ChatGPT pill */}
        {isUser ? (
          <div className="ml-auto flex items-start gap-3 max-w-[85%] sm:max-w-[75%]">
            <div className="bg-[#212126] text-neutral-100 px-5 py-3.5 rounded-3xl text-sm leading-relaxed shadow-md border border-neutral-800/60 font-normal break-words">
              {message.content}
            </div>
            <div className="w-8 h-8 rounded-full bg-neutral-800 text-neutral-300 border border-neutral-700 flex items-center justify-center shrink-0 shadow-md">
              <User className="w-4 h-4" />
            </div>
          </div>
        ) : (
          /* Assistant Message - Centered ChatGPT style layout with rich formatting */
          <>
            {/* Avatar */}
            <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-violet-600 via-purple-600 to-indigo-600 text-white flex items-center justify-center shrink-0 shadow-lg shadow-violet-500/20 mt-1">
              <Sparkles className="w-4 h-4" />
            </div>

            {/* Message Body */}
            <div className="flex-1 space-y-4 overflow-hidden min-w-0">
              {/* Header */}
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-neutral-300 tracking-wide">
                  Antigravity RAG Assistant
                </span>
                {meta.confidence !== undefined && (
                  <span className="px-2.5 py-0.5 rounded-full bg-violet-500/10 text-violet-300 border border-violet-500/20 font-mono text-[10px] flex items-center gap-1 shadow-sm">
                    <CheckCircle2 className="w-3 h-3 text-violet-400" />
                    <span>{(meta.confidence * 100).toFixed(0)}% Confidence</span>
                  </span>
                )}
              </div>

              {/* Structured Executive Summary if available */}
              {meta.summary && (
                <div className="p-4 rounded-2xl bg-gradient-to-r from-violet-950/30 to-indigo-950/20 border border-violet-500/30 text-xs text-violet-200/90 leading-relaxed shadow-inner">
                  <span className="font-semibold uppercase tracking-wider text-[10px] text-violet-400 block mb-1 flex items-center gap-1.5">
                    <Sparkles className="w-3 h-3" /> Executive Summary
                  </span>
                  {meta.summary}
                </div>
              )}

              {/* Rich Markdown Content */}
              <div className="text-sm text-neutral-200 leading-relaxed prose prose-invert max-w-none prose-p:leading-relaxed prose-pre:p-0 prose-pre:bg-transparent">
                <ReactMarkdown
                  remarkPlugins={[remarkGfm]}
                  components={{
                    h1({ children }) {
                      return <h1 className="text-base md:text-lg font-bold text-white tracking-tight mt-6 mb-3 pb-2 border-b border-neutral-800/80 flex items-center gap-2">{children}</h1>;
                    },
                    h2({ children }) {
                      return <h2 className="text-base md:text-lg font-bold text-white tracking-tight mt-6 mb-3 pb-2 border-b border-neutral-800/80 flex items-center gap-2">{children}</h2>;
                    },
                    h3({ children }) {
                      return <h3 className="text-sm font-bold text-violet-300 mt-5 mb-2">{children}</h3>;
                    },
                    h4({ children }) {
                      return <h4 className="text-xs font-bold text-neutral-300 mt-4 mb-2 uppercase tracking-wider">{children}</h4>;
                    },
                    ul({ children }) {
                      return <ul className="list-disc list-outside ml-6 space-y-2.5 my-3.5 text-neutral-200 marker:text-violet-400">{children}</ul>;
                    },
                    ol({ children }) {
                      return <ol className="list-decimal list-outside ml-6 space-y-2.5 my-3.5 text-neutral-200 marker:text-violet-400 font-medium">{children}</ol>;
                    },
                    li({ children }) {
                      return <li className="leading-relaxed pl-1">{children}</li>;
                    },
                    p({ children }) {
                      return <p className="leading-relaxed mb-3 text-neutral-200">{children}</p>;
                    },
                    blockquote({ children }) {
                      return (
                        <blockquote className="p-4 my-4 rounded-xl bg-violet-950/20 border-l-4 border-violet-500 text-violet-200/90 italic flex flex-col gap-1 shadow-inner">
                          {children}
                        </blockquote>
                      );
                    },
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
                        <code className="px-1.5 py-0.5 rounded-md bg-neutral-800/90 text-violet-300 font-mono text-xs border border-neutral-700/60 font-semibold" {...props}>
                          {children}
                        </code>
                      );
                    },
                    table({ children }) {
                      return (
                        <div className="overflow-x-auto my-5 border border-neutral-800 rounded-xl shadow-lg">
                          <table className="w-full text-left text-xs border-collapse">{children}</table>
                        </div>
                      );
                    },
                    th({ children }) {
                      return <th className="bg-neutral-900 px-4 py-3 font-semibold text-neutral-300 border-b border-neutral-800 uppercase tracking-wider text-[11px]">{children}</th>;
                    },
                    td({ children }) {
                      return <td className="px-4 py-2.5 border-b border-neutral-800/60 text-neutral-300">{children}</td>;
                    },
                    a({ href, children }) {
                      return (
                        <a href={href} target="_blank" rel="noopener noreferrer" className="text-violet-400 hover:text-violet-300 underline underline-offset-4 font-medium transition-colors">
                          {children}
                        </a>
                      );
                    },
                  }}
                >
                  {message.content}
                </ReactMarkdown>
              </div>

              {/* Structured Key Points if available */}
              {meta.key_points && meta.key_points.length > 0 && (
                <div className="space-y-2 pt-3">
                  <span className="font-semibold text-neutral-400 uppercase tracking-wider text-[10px] flex items-center gap-1.5">
                    <Sparkles className="w-3 h-3 text-violet-400" /> Key Takeaways & Highlights
                  </span>
                  <ul className="grid grid-cols-1 gap-2">
                    {meta.key_points.map((pt: string, idx: number) => (
                      <li key={idx} className="flex items-start gap-2.5 text-xs text-neutral-300 bg-neutral-900/60 p-3 rounded-xl border border-neutral-800/80 shadow-sm">
                        <span className="w-2 h-2 rounded-full bg-violet-400 mt-1 shrink-0 shadow-sm shadow-violet-400/50"></span>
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
                <div className="pt-3 border-t border-neutral-800/60 space-y-2">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-neutral-400 uppercase tracking-wider">
                    <HelpCircle className="w-3.5 h-3.5 text-violet-400" />
                    <span>Suggested Follow-ups</span>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {meta.follow_up_questions.map((q: string, idx: number) => (
                      <button
                        key={idx}
                        onClick={() => onFollowUpClick && onFollowUpClick(q)}
                        className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-neutral-900/80 hover:bg-violet-950/40 border border-neutral-800 hover:border-violet-500/50 text-xs text-neutral-300 hover:text-violet-200 transition-all text-left active:scale-95 group"
                      >
                        <span>"{q}"</span>
                        <ArrowRight className="w-3 h-3 text-neutral-500 group-hover:text-violet-400 group-hover:translate-x-0.5 transition-all" />
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
