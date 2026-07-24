'use client';

import React, { useState } from 'react';
import { 
  ChevronDown, 
  ChevronUp, 
  BookOpen, 
  Link as LinkIcon, 
  Video, 
  FileText, 
  CheckCircle,
  ExternalLink,
  Sparkles
} from 'lucide-react';
import { RetrievalResult, SourceCitation, SelectedChunk } from '@/types/chat';

interface SourceCollapsibleProps {
  retrievalResult?: RetrievalResult;
  sources?: SourceCitation[];
}

export default function SourceCollapsible({ retrievalResult, sources }: SourceCollapsibleProps) {
  const [isExpanded, setIsExpanded] = useState(false);
  const [activeChunkIndex, setActiveChunkIndex] = useState<number | null>(null);

  const chunks: SelectedChunk[] = retrievalResult?.selected_chunks || [];
  const citationList: SourceCitation[] = sources || [];

  if (chunks.length === 0 && citationList.length === 0) {
    return null;
  }

  const getSourceIcon = (type?: string) => {
    const t = (type || '').toLowerCase();
    if (t === 'youtube') return <Video className="w-4 h-4 text-red-500 dark:text-red-400 shrink-0" />;
    if (t === 'website' || t === 'url') return <LinkIcon className="w-4 h-4 text-sky-500 dark:text-sky-400 shrink-0" />;
    if (t === 'pdf') return <FileText className="w-4 h-4 text-emerald-500 dark:text-emerald-400 shrink-0" />;
    return <BookOpen className="w-4 h-4 text-violet-500 dark:text-violet-400 shrink-0" />;
  };

  return (
    <div className="mt-4 pt-3 border-t border-neutral-200 dark:border-neutral-800/80 w-full select-text">
      {/* Collapsible Header Button */}
      <button
        onClick={() => setIsExpanded(!isExpanded)}
        className="flex items-center justify-between w-full px-3 py-2 rounded-xl bg-neutral-50 dark:bg-neutral-900/60 hover:bg-neutral-100 dark:hover:bg-neutral-900 border border-neutral-200 dark:border-neutral-800/80 text-xs font-medium text-neutral-600 dark:text-neutral-300 hover:text-neutral-900 dark:hover:text-white transition-all group"
      >
        <div className="flex items-center gap-2.5">
          <div className="p-1 rounded bg-violet-100 dark:bg-violet-500/10 text-violet-600 dark:text-violet-400 border border-violet-200 dark:border-violet-500/20 group-hover:scale-105 transition-transform">
            <Sparkles className="w-3.5 h-3.5" />
          </div>
          <span>
            {chunks.length > 0
              ? `Retrieved ${chunks.length} Context Passage${chunks.length > 1 ? 's' : ''}`
              : `Referenced ${citationList.length} Source Citation${citationList.length > 1 ? 's' : ''}`}
          </span>
          {retrievalResult?.rewritten_question && retrievalResult.rewritten_question !== retrievalResult.original_question && (
            <span className="hidden sm:inline-block px-2 py-0.5 rounded-full bg-violet-100 dark:bg-violet-950/60 text-violet-600 dark:text-violet-300 border border-violet-200 dark:border-violet-800/60 text-[10px]">
              Query Rewritten
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          {retrievalResult?.hybrid_search_used && (
            <span className="hidden sm:flex items-center gap-1 text-[10px] text-emerald-600 dark:text-emerald-400 bg-emerald-50 dark:bg-emerald-950/40 px-1.5 py-0.5 rounded border border-emerald-200 dark:border-emerald-800/40">
              <CheckCircle className="w-3 h-3" /> Hybrid
            </span>
          )}
          {isExpanded ? <ChevronUp className="w-4 h-4 text-neutral-400 dark:text-neutral-500" /> : <ChevronDown className="w-4 h-4 text-neutral-400 dark:text-neutral-500 group-hover:text-neutral-600 dark:group-hover:text-neutral-300" />}
        </div>
      </button>

      {/* Expanded Content Area */}
      {isExpanded && (
        <div className="mt-3 space-y-4 animate-in slide-in-from-top-2 fade-in duration-200">
          
          {/* Query Rewrite Trace (Optional) */}
          {retrievalResult?.rewritten_question && retrievalResult.rewritten_question !== retrievalResult.original_question && (
            <div className="px-3 py-2 rounded-lg bg-neutral-50 dark:bg-neutral-900/40 border border-neutral-200 dark:border-neutral-800/60 text-[11px]">
              <span className="text-neutral-500 dark:text-neutral-500 font-semibold uppercase tracking-wider mr-2">Search Query:</span>
              <span className="text-neutral-700 dark:text-neutral-300 font-mono">"{retrievalResult.rewritten_question}"</span>
            </div>
          )}

          {/* Query expansion breakdown if available */}
          {retrievalResult?.generated_queries && retrievalResult.generated_queries.length > 0 && (
            <div className="p-2.5 rounded-lg bg-neutral-50 dark:bg-neutral-950/80 border border-neutral-200 dark:border-neutral-800/60 text-xs space-y-1">
              <span className="font-semibold text-neutral-500 dark:text-neutral-400 uppercase tracking-wider text-[10px] block">
                Multi-Query Expansion Variations
              </span>
              <div className="flex flex-wrap gap-1.5 pt-1">
                {retrievalResult.generated_queries.map((q, idx) => (
                  <span key={idx} className="px-2 py-1 rounded bg-white dark:bg-neutral-900 border border-neutral-200 dark:border-neutral-800 text-neutral-600 dark:text-neutral-300 text-[11px]">
                    "{q}"
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* Render Actual Chunks if available (Development / Debug trace) */}
          {chunks.length > 0 ? (
            <div className="space-y-2.5">
              {chunks.map((chunk, idx) => {
                const isActive = activeChunkIndex === idx;
                const score = chunk.score ? (chunk.score * 100).toFixed(1) : null;
                
                return (
                  <div 
                    key={idx} 
                    className={`rounded-xl border transition-all ${
                      isActive 
                        ? 'bg-neutral-50 dark:bg-neutral-900 border-violet-300 dark:border-violet-500/40 shadow-sm' 
                        : 'bg-white dark:bg-neutral-950/50 border-neutral-200 dark:border-neutral-800/60 hover:border-neutral-300 dark:hover:border-neutral-700'
                    }`}
                  >
                    {/* Chunk Header */}
                    <div 
                      onClick={() => setActiveChunkIndex(isActive ? null : idx)}
                      className="flex items-center justify-between px-3 py-2 cursor-pointer"
                    >
                      <div className="flex items-center gap-2 overflow-hidden">
                        {getSourceIcon(chunk.metadata?.source_type)}
                        <span className="text-xs font-semibold text-neutral-700 dark:text-neutral-300 truncate">
                          {chunk.metadata?.title || chunk.metadata?.source || `Document ${chunk.metadata?.document_id?.slice(0,6)}`}
                        </span>
                        {chunk.metadata?.page && (
                          <span className="px-1.5 py-0.5 rounded bg-neutral-200 dark:bg-neutral-800 text-[9px] text-neutral-600 dark:text-neutral-400 font-mono">
                            Page {chunk.metadata.page}
                          </span>
                        )}
                        {chunk.metadata?.start_index !== undefined && (
                          <span className="px-1.5 py-0.5 rounded bg-neutral-200 dark:bg-neutral-800 text-[9px] text-neutral-600 dark:text-neutral-400 font-mono">
                            Chunk {chunk.metadata.start_index}
                          </span>
                        )}
                      </div>
                      
                      <div className="flex items-center gap-2 shrink-0 ml-2">
                        {score && (
                          <span className={`text-[10px] font-mono px-1.5 py-0.5 rounded-full border ${
                            Number(score) > 75 
                              ? 'bg-emerald-50 dark:bg-emerald-950/30 text-emerald-600 dark:text-emerald-400 border-emerald-200 dark:border-emerald-800/50' 
                              : 'bg-amber-50 dark:bg-amber-950/30 text-amber-600 dark:text-amber-400 border-amber-200 dark:border-amber-800/50'
                          }`}>
                            Score: {score}
                          </span>
                        )}
                        {isActive ? <ChevronUp className="w-3.5 h-3.5 text-neutral-400 dark:text-neutral-500" /> : <ChevronDown className="w-3.5 h-3.5 text-neutral-400 dark:text-neutral-500" />}
                      </div>
                    </div>

                    {/* Content snippet preview (Always visible, but truncated if not active) */}
                    <div className="px-3 pb-2 pt-1 border-t border-transparent" onClick={() => !isActive && setActiveChunkIndex(idx)}>
                      <p className={`text-[11px] leading-relaxed font-mono ${
                        isActive 
                          ? 'text-neutral-600 dark:text-neutral-400 bg-neutral-100 dark:bg-[#0a0a0d] p-2 rounded-lg border border-neutral-200 dark:border-neutral-900 shadow-inner' 
                          : 'text-neutral-500 dark:text-neutral-500 line-clamp-2 cursor-pointer'
                      }`}>
                        {chunk.page_content}
                      </p>
                      
                      {isActive && chunk.metadata?.url && (
                        <a 
                          href={chunk.metadata.url} 
                          target="_blank" 
                          rel="noopener noreferrer"
                          className="mt-2 inline-flex items-center gap-1 text-[10px] text-sky-600 dark:text-sky-400 hover:text-sky-500 dark:hover:text-sky-300 font-medium transition-colors"
                        >
                          <ExternalLink className="w-3 h-3" /> View Source
                        </a>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            /* Fallback to simple Citation list if detailed chunks are not provided */
            <div className="space-y-1.5">
              {citationList.map((source, idx) => (
                <div key={idx} className="flex items-center gap-2.5 px-3 py-2 rounded-lg bg-neutral-100 dark:bg-neutral-900/60 hover:bg-neutral-200 dark:hover:bg-neutral-800 transition-colors cursor-pointer group">
                  {getSourceIcon(source.type || 'url')}
                  <div className="flex flex-col overflow-hidden">
                    <span className="text-xs font-semibold text-neutral-700 dark:text-neutral-300 truncate">
                      {source.title || (source as any).source}
                    </span>
                    {source.type === 'youtube' && (source as any).metadata?.author && (
                      <span className="text-[10px] text-neutral-500 dark:text-neutral-500 truncate">
                        {(source as any).metadata.author}
                      </span>
                    )}
                  </div>
                  {(source as any).source && (
                    <a 
                      href={(source as any).source} 
                      target="_blank" 
                      rel="noopener noreferrer"
                      className="ml-auto p-1.5 rounded bg-neutral-100 dark:bg-neutral-800 hover:bg-neutral-200 dark:hover:bg-neutral-700 text-neutral-600 dark:text-neutral-300 transition-colors"
                      title="Open Link"
                    >
                      <ExternalLink className="w-3.5 h-3.5" />
                    </a>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
