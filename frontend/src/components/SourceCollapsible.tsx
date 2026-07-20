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
    if (t === 'youtube') return <Video className="w-4 h-4 text-red-400 shrink-0" />;
    if (t === 'website' || t === 'url') return <LinkIcon className="w-4 h-4 text-sky-400 shrink-0" />;
    if (t === 'pdf') return <FileText className="w-4 h-4 text-emerald-400 shrink-0" />;
    return <BookOpen className="w-4 h-4 text-violet-400 shrink-0" />;
  };

  return (
    <div className="mt-4 pt-3 border-t border-neutral-800/80 w-full select-text">
      {/* Collapsible Header Button */}
      <button
        onClick={() => setIsExpanded(!isExpanded)}
        className="flex items-center justify-between w-full px-3 py-2 rounded-xl bg-neutral-900/60 hover:bg-neutral-900 border border-neutral-800/80 text-xs font-medium text-neutral-300 hover:text-white transition-all group"
      >
        <div className="flex items-center gap-2.5">
          <div className="p-1 rounded bg-violet-500/10 text-violet-400 border border-violet-500/20 group-hover:scale-105 transition-transform">
            <Sparkles className="w-3.5 h-3.5" />
          </div>
          <span>
            {chunks.length > 0
              ? `Retrieved ${chunks.length} Context Passage${chunks.length > 1 ? 's' : ''}`
              : `Referenced ${citationList.length} Source Citation${citationList.length > 1 ? 's' : ''}`}
          </span>
          {retrievalResult?.rewritten_question && retrievalResult.rewritten_question !== retrievalResult.original_question && (
            <span className="hidden sm:inline-block px-2 py-0.5 rounded-full bg-violet-950/60 text-violet-300 border border-violet-800/60 text-[10px]">
              Query Rewritten
            </span>
          )}
        </div>
        
        <div className="flex items-center gap-2">
          <span className="text-[11px] text-neutral-500 group-hover:text-neutral-400">
            {isExpanded ? 'Hide Details' : 'View Passages'}
          </span>
          {isExpanded ? (
            <ChevronUp className="w-4 h-4 text-neutral-400" />
          ) : (
            <ChevronDown className="w-4 h-4 text-neutral-400" />
          )}
        </div>
      </button>

      {/* Expanded Accordion Drawer */}
      {isExpanded && (
        <div className="mt-2 space-y-3 p-3 rounded-xl bg-[#0f0f13] border border-neutral-800/90 animate-in fade-in slide-in-from-top-2 duration-200">
          
          {/* Query expansion breakdown if available */}
          {retrievalResult?.generated_queries && retrievalResult.generated_queries.length > 0 && (
            <div className="p-2.5 rounded-lg bg-neutral-950/80 border border-neutral-800/60 text-xs space-y-1">
              <span className="font-semibold text-neutral-400 uppercase tracking-wider text-[10px] block">
                Multi-Query Expansion Variations
              </span>
              <div className="flex flex-wrap gap-1.5 pt-1">
                {retrievalResult.generated_queries.map((q, idx) => (
                  <span key={idx} className="px-2 py-1 rounded bg-neutral-900 border border-neutral-800 text-neutral-300 text-[11px]">
                    "{q}"
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* List of Retrieved Chunks / Citations */}
          <div className="space-y-2">
            <span className="font-semibold text-neutral-400 uppercase tracking-wider text-[10px] block px-1">
              {chunks.length > 0 ? 'Exact Retrieved Passages from Qdrant' : 'Sources'}
            </span>

            {chunks.length > 0 ? (
              chunks.map((chunk, idx) => {
                const meta = chunk.metadata || {};
                const srcType = meta.source_type || 'unknown';
                const docId = meta.document_id || meta.id || `Doc #${idx + 1}`;
                const score = meta.retrieval_score || (retrievalResult?.relevance_scores ? retrievalResult.relevance_scores[idx] : undefined);
                const isSelected = activeChunkIndex === idx;

                return (
                  <div
                    key={idx}
                    onClick={() => setActiveChunkIndex(isSelected ? null : idx)}
                    className={`p-3 rounded-xl border transition-all cursor-pointer ${
                      isSelected
                        ? 'bg-neutral-900/90 border-violet-500/50 shadow-md'
                        : 'bg-neutral-950/60 border-neutral-800/80 hover:bg-neutral-900/40 hover:border-neutral-700'
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs mb-1.5">
                      <div className="flex items-center gap-2">
                        {getSourceIcon(srcType)}
                        <span className="font-semibold text-neutral-200">
                          {docId}
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-neutral-800 text-[10px] uppercase font-mono text-neutral-400">
                          {srcType}
                        </span>
                      </div>
                      
                      {score !== undefined && (
                        <span className="px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-300 border border-emerald-500/20 font-mono text-[10px] font-medium">
                          {(score * 100).toFixed(1)}% Relevance
                        </span>
                      )}
                    </div>

                    {/* Content snippet */}
                    <p className={`text-xs text-neutral-300 font-mono leading-relaxed bg-black/40 p-2.5 rounded-lg border border-neutral-800/60 ${
                      isSelected ? '' : 'line-clamp-2'
                    }`}>
                      {chunk.page_content}
                    </p>

                    {meta.source_uri && (
                      <div className="mt-2 flex justify-end">
                        <a
                          href={meta.source_uri}
                          target="_blank"
                          rel="noopener noreferrer"
                          onClick={(e) => e.stopPropagation()}
                          className="flex items-center gap-1 text-[11px] text-violet-400 hover:text-violet-300 hover:underline"
                        >
                          <span>Open original source link</span>
                          <ExternalLink className="w-3 h-3" />
                        </a>
                      </div>
                    )}
                  </div>
                );
              })
            ) : (
              citationList.map((cite, idx) => (
                <div key={idx} className="p-3 rounded-xl bg-neutral-950/60 border border-neutral-800/80 text-xs">
                  <div className="flex items-center gap-2 font-semibold text-neutral-200 mb-1">
                    {getSourceIcon(cite.type)}
                    <span>[{cite.id}] {cite.title}</span>
                  </div>
                  {cite.snippet && <p className="text-neutral-400 italic text-[11px]">"{cite.snippet}"</p>}
                </div>
              ))
            )}
          </div>

        </div>
      )}
    </div>
  );
}
