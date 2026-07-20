'use client';

import React, { useState } from 'react';
import { Check, Copy, Terminal } from 'lucide-react';

interface CodeBlockProps {
  language?: string;
  value: string;
}

export default function CodeBlock({ language = 'code', value }: CodeBlockProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch (err) {
      console.error('Failed to copy text: ', err);
    }
  };

  const isDiagram = language.toLowerCase() === 'mermaid' || language.toLowerCase() === 'diagram';
  const displayTitle = isDiagram ? 'Architecture & Workflow Diagram' : language;

  return (
    <div className="my-5 rounded-2xl overflow-hidden border border-neutral-800/90 bg-[#0c0c0f] shadow-xl text-sm font-mono">
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-2.5 bg-[#1a1a22] border-b border-neutral-800/80 text-xs text-neutral-400">
        <div className="flex items-center gap-2">
          <Terminal className="w-3.5 h-3.5 text-violet-400" />
          <span className="font-semibold uppercase tracking-wider text-neutral-200">{displayTitle}</span>
        </div>
        <button
          onClick={handleCopy}
          className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg hover:bg-neutral-800 text-neutral-300 hover:text-white transition-all text-xs font-sans font-medium"
        >
          {copied ? (
            <>
              <Check className="w-3.5 h-3.5 text-emerald-400" />
              <span className="text-emerald-400 font-semibold">Copied!</span>
            </>
          ) : (
            <>
              <Copy className="w-3.5 h-3.5" />
              <span>Copy code</span>
            </>
          )}
        </button>
      </div>

      {/* Code / Diagram Area */}
      <div className="p-4 md:p-5 overflow-x-auto text-neutral-200 leading-relaxed scrollbar-thin scrollbar-thumb-neutral-800 bg-[#0e0e13]">
        <pre className="m-0 font-mono text-xs md:text-sm">
          <code>{value}</code>
        </pre>
      </div>
    </div>
  );
}
