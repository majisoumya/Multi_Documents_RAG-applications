'use client';

import React, { useState, useEffect } from 'react';
import { Sparkles, Database, Layers, Bot, Loader2 } from 'lucide-react';

export default function LoadingIndicator() {
  const [step, setStep] = useState(0);

  const steps = [
    { icon: <Database className="w-4 h-4 text-sky-400" />, label: 'Rewriting query & searching Qdrant vector store...' },
    { icon: <Layers className="w-4 h-4 text-violet-400" />, label: 'Re-ranking retrieved candidates with Cross-Encoder...' },
    { icon: <Bot className="w-4 h-4 text-emerald-400" />, label: 'Generating structured response with Mistral AI...' },
  ];

  useEffect(() => {
    const timer1 = setTimeout(() => setStep(1), 1500);
    const timer2 = setTimeout(() => setStep(2), 3200);
    return () => {
      clearTimeout(timer1);
      clearTimeout(timer2);
    };
  }, []);

  const current = steps[step] || steps[2];

  return (
    <div className="flex gap-4 p-5 rounded-2xl bg-[#111116] border border-neutral-800/80 max-w-3xl animate-in fade-in duration-300 shadow-md">
      {/* Bot Avatar */}
      <div className="w-8 h-8 rounded-xl bg-gradient-to-tr from-violet-600 to-indigo-600 flex items-center justify-center shrink-0 shadow-lg shadow-violet-500/20">
        <Sparkles className="w-4 h-4 text-white animate-spin" style={{ animationDuration: '3s' }} />
      </div>

      {/* Thinking Status & Skeleton */}
      <div className="flex-1 space-y-3 pt-1">
        <div className="flex items-center gap-2.5 text-xs font-medium text-neutral-300">
          <Loader2 className="w-3.5 h-3.5 text-violet-400 animate-spin" />
          <span className="flex items-center gap-2 animate-pulse">
            {current.icon}
            <span>{current.label}</span>
          </span>
        </div>

        {/* Skeleton text bars */}
        <div className="space-y-2 pt-1">
          <div className="h-3 bg-neutral-800/60 rounded-full w-3/4 animate-pulse"></div>
          <div className="h-3 bg-neutral-800/40 rounded-full w-1/2 animate-pulse"></div>
        </div>
      </div>
    </div>
  );
}
