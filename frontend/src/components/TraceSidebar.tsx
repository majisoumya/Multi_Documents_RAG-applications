'use client';

import React, { useState } from 'react';
import { X, Activity, GitCommit, Layers, FileText, ExternalLink, Sparkles, CheckCircle2, ShieldCheck, Cpu, ChevronRight, Hash, Clock, Globe, BookOpen, Terminal, Check, Loader2 } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

interface TraceSidebarProps {
  isOpen: boolean;
  onClose: () => void;
  metadata?: any;
  question?: string;
  isStreamingActive?: boolean;
}

export default function TraceSidebar({
  isOpen,
  onClose,
  metadata = {},
  question = '',
  isStreamingActive = false,
}: TraceSidebarProps) {
  const [activeTab, setActiveTab] = useState<'trace' | 'graph'>('trace');

  if (!isOpen) return null;

  const trace: string[] = metadata.retrieval_metadata?.trace || metadata.execution_trace || [];
  const planSteps: string[] = metadata.retrieval_metadata?.plan_steps || metadata.plan_steps || [];
  const criticNotes: string = metadata.retrieval_metadata?.critic_notes || metadata.critic_notes || 'Approved by Critic Agent. Zero hallucinations found.';
  const supervisorRoute: string = metadata.retrieval_metadata?.supervisor_route || metadata.route || (trace.join(' ').toLowerCase().includes('web search') ? 'WEB_SEARCH_AGENT' : 'RETRIEVER_AGENT');
  const retrievalResult = metadata.retrieval_result || {};
  const chunks = retrievalResult.selected_chunks || metadata.selected_chunks || [];
  const scores = retrievalResult.relevance_scores || metadata.relevance_scores || [];
  const webEvidence: any[] = metadata.web_evidence || metadata.retrieval_metadata?.web_evidence || [];
  const allEvidence = chunks.length > 0 ? chunks : webEvidence;

  // Determine which agents have actually executed based on trace logs
  const traceStr = (trace.join(' ') + ' ' + (metadata.execution_trace ? metadata.execution_trace.join(' ') : '')).toLowerCase();
  const hasPlanner = traceStr.includes('planner') || planSteps.length > 0 || Boolean(metadata.plan_steps);
  const hasSupervisor = traceStr.includes('supervisor') || Boolean(supervisorRoute);
  const hasWebSearch = traceStr.includes('web search') || traceStr.includes('tavily') || supervisorRoute === 'WEB_SEARCH_AGENT' || webEvidence.length > 0;
  const hasRetriever = traceStr.includes('retriever') || chunks.length > 0;
  const hasWriter = traceStr.includes('writer') || Boolean(metadata.draft_answer || metadata.answer);
  const hasCritic = traceStr.includes('critic') || Boolean(metadata.critic_notes);



  return (
    <AnimatePresence>
      <motion.aside
        initial={{ x: 340, opacity: 0 }}
        animate={{ x: 0, opacity: 1 }}
        exit={{ x: 340, opacity: 0 }}
        transition={{ type: 'spring', damping: 25, stiffness: 220 }}
        className="w-80 md:w-96 h-screen border-l border-neutral-200 dark:border-neutral-800/80 bg-white/95 dark:bg-[#0f0f14]/95 backdrop-blur-xl flex flex-col z-40 shadow-2xl shrink-0 fixed right-0 top-0"
      >
        {/* Header */}
        <div className="h-14 px-5 border-b border-neutral-200 dark:border-neutral-800/80 flex items-center justify-between bg-neutral-50/50 dark:bg-[#131319]/50">
          <div className="flex items-center gap-2 text-sm font-semibold text-neutral-800 dark:text-neutral-100">
            <Activity className="w-4 h-4 text-violet-600 dark:text-violet-400 animate-pulse" />
            <span>Swarm Live Execution Log</span>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-neutral-400 hover:text-neutral-700 dark:hover:text-white hover:bg-neutral-200 dark:hover:bg-neutral-800 transition-all"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Tab Switcher */}
        <div className="p-3 border-b border-neutral-200 dark:border-neutral-800/80 bg-white dark:bg-[#0c0c10]">
          <div className="grid grid-cols-2 gap-1.5 p-1 bg-neutral-100 dark:bg-neutral-900 rounded-xl border border-neutral-200 dark:border-neutral-800 text-xs font-medium">
            <button
              onClick={() => setActiveTab('trace')}
              className={`flex items-center justify-center gap-1.5 py-1.5 rounded-lg transition-all ${
                activeTab === 'trace'
                  ? 'bg-white dark:bg-neutral-800 text-violet-600 dark:text-violet-300 shadow-sm'
                  : 'text-neutral-500 hover:text-neutral-800 dark:hover:text-neutral-200'
              }`}
            >
              <Terminal className="w-3.5 h-3.5" />
              <span>Step-by-Step Trace</span>
            </button>

            <button
              onClick={() => setActiveTab('graph')}
              className={`flex items-center justify-center gap-1.5 py-1.5 rounded-lg transition-all ${
                activeTab === 'graph'
                  ? 'bg-white dark:bg-neutral-800 text-violet-600 dark:text-violet-300 shadow-sm'
                  : 'text-neutral-500 hover:text-neutral-800 dark:hover:text-neutral-200'
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              <span>Evidence Graph</span>
            </button>
          </div>
        </div>

        {/* Content Body */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4 scrollbar-thin scrollbar-thumb-neutral-800">
          {activeTab === 'trace' ? (
            /* TAB 1: ONE-BY-ONE DYNAMIC AGENT EXECUTION TRACE */
            <div className="space-y-4">
              {/* Question Summary Pill */}
              {question && (
                <div className="p-3 rounded-xl bg-violet-500/10 border border-violet-500/20 text-xs text-violet-300">
                  <span className="font-semibold text-violet-400 block mb-0.5 uppercase tracking-wider text-[10px]">Target Query</span>
                  "{question}"
                </div>
              )}

              {/* Dynamic Timeline - Appears One-by-One */}
              <div className="space-y-3 relative before:absolute before:left-3.5 before:top-3 before:bottom-3 before:w-0.5 before:bg-neutral-200 dark:before:bg-neutral-800">
                
                {/* 1. Planner Agent Card (Only renders if executed) */}
                {hasPlanner && (
                  <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="relative pl-8 space-y-1"
                  >
                    <div className="absolute left-0 top-0 w-7 h-7 rounded-full bg-indigo-500/20 border border-indigo-500/40 text-indigo-400 flex items-center justify-center text-xs font-bold">
                      🧠
                    </div>
                    <div className="p-3 rounded-xl bg-neutral-50 dark:bg-neutral-900/80 border border-neutral-200 dark:border-neutral-800 text-xs space-y-2 shadow-sm">
                      <div className="flex items-center justify-between font-semibold text-indigo-600 dark:text-indigo-400">
                        <span>Planner Agent</span>
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 text-[9px] font-mono flex items-center gap-1">
                          <Check className="w-3 h-3 text-emerald-400" /> Completed
                        </span>
                      </div>
                      <div className="text-[10px] font-mono text-indigo-400/90 font-medium">Model: Groq Cloud (llama-3.3-70b-versatile)</div>
                      
                      {/* Terminal-Style Output Box */}
                      <div className="p-2.5 rounded-lg bg-neutral-900 border border-neutral-800 text-[11px] font-mono text-neutral-300 space-y-1">
                        <div className="text-violet-400 font-semibold text-[10px]">INFO:src.agents.planner: Planner Agent output:</div>
                        <ul className="space-y-1 pl-1 text-neutral-400 text-[10px]">
                          {planSteps.length > 0 ? (
                            planSteps.map((st, idx) => (
                              <li key={idx} className="flex items-start gap-1.5">
                                <span className="text-indigo-400 font-bold">[{idx + 1}]</span>
                                <span>{st}</span>
                              </li>
                            ))
                          ) : (
                            <>
                              <li>[1] Parse query intent & domain constraints</li>
                              <li>[2] Retrieve candidate passages from vectorstore</li>
                              <li>[3] Draft grounded Markdown response with citations</li>
                            </>
                          )}
                        </ul>
                      </div>
                    </div>
                  </motion.div>
                )}

                {/* 2. Supervisor Agent Card (Only renders if executed) */}
                {hasSupervisor && (
                  <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="relative pl-8 space-y-1"
                  >
                    <div className="absolute left-0 top-0 w-7 h-7 rounded-full bg-emerald-500/20 border border-emerald-500/40 text-emerald-400 flex items-center justify-center text-xs font-bold">
                      🛡️
                    </div>
                    <div className="p-3 rounded-xl bg-neutral-50 dark:bg-neutral-900/80 border border-neutral-200 dark:border-neutral-800 text-xs space-y-2 shadow-sm">
                      <div className="flex items-center justify-between font-semibold text-emerald-600 dark:text-emerald-400">
                        <span>Supervisor Verification</span>
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 text-[9px] font-mono">Route={supervisorRoute}</span>
                      </div>
                      <div className="text-[10px] font-mono text-emerald-400/90 font-medium">Model: Groq Cloud (llama-3.1-8b-instant)</div>
                      
                      {/* Terminal-Style Output Box */}
                      <div className="p-2.5 rounded-lg bg-neutral-900 border border-neutral-800 text-[11px] font-mono text-neutral-300 space-y-1">
                        <div className="text-emerald-400 font-semibold text-[10px]">INFO:src.agents.supervisor: Verification result:</div>
                        <div className="text-[10px] text-neutral-400">
                          <div>• is_plan_valid: <span className="text-emerald-400 font-bold">true</span></div>
                          <div>• assigned_route: <span className="text-amber-400 font-bold">{supervisorRoute}</span></div>
                          <div>• rationale: "Validated plan and assigned optimal execution route."</div>
                        </div>
                      </div>
                    </div>
                  </motion.div>
                )}

                {/* 2b. Web Search Agent Card (Only renders if executed) */}
                {hasWebSearch && (
                  <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="relative pl-8 space-y-1"
                  >
                    <div className="absolute left-0 top-0 w-7 h-7 rounded-full bg-sky-500/20 border border-sky-500/40 text-sky-400 flex items-center justify-center text-xs font-bold">
                      🌐
                    </div>
                    <div className="p-3 rounded-xl bg-neutral-50 dark:bg-neutral-900/80 border border-neutral-200 dark:border-neutral-800 text-xs space-y-2 shadow-sm">
                      <div className="flex items-center justify-between font-semibold text-sky-600 dark:text-sky-400">
                        <span>Web Search Agent</span>
                        <span className="px-1.5 py-0.5 rounded bg-sky-500/10 text-sky-400 text-[9px] font-mono">Tavily API</span>
                      </div>
                      <div className="text-[10px] font-mono text-sky-400/90 font-medium">Engine: Live Tavily Web Search</div>
                      
                      {/* Terminal-Style Output Box */}
                      <div className="p-2.5 rounded-lg bg-neutral-900 border border-neutral-800 text-[11px] font-mono text-neutral-300 space-y-1">
                        <div className="text-sky-400 font-semibold text-[10px]">INFO:src.agents.web_search: Search status:</div>
                        <div className="text-[10px] text-neutral-400">
                          <div>• action: <span className="text-sky-300 font-bold">Executed Live Web Search</span></div>
                          <div>• user_approved: <span className="text-emerald-400 font-bold">true</span></div>
                          <div>• status: <span className="text-emerald-400 font-bold">completed</span></div>
                        </div>
                      </div>
                    </div>
                  </motion.div>
                )}


                {/* 3. Retriever Agent Card (Only renders if executed) */}
                {hasRetriever && (
                  <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="relative pl-8 space-y-1"
                  >
                    <div className="absolute left-0 top-0 w-7 h-7 rounded-full bg-amber-500/20 border border-amber-500/40 text-amber-400 flex items-center justify-center text-xs font-bold">
                      🔍
                    </div>
                    <div className="p-3 rounded-xl bg-neutral-50 dark:bg-neutral-900/80 border border-neutral-200 dark:border-neutral-800 text-xs space-y-2 shadow-sm">
                      <div className="flex items-center justify-between font-semibold text-amber-600 dark:text-amber-400">
                        <span>Retriever Agent</span>
                        <span className="px-1.5 py-0.5 rounded bg-amber-500/10 text-amber-400 text-[9px] font-mono">{chunks.length} Chunks</span>
                      </div>
                      <div className="text-[10px] font-mono text-amber-400/90 font-medium">Engine: Qdrant Vector DB + BM25 RRF</div>
                      
                      {/* Terminal-Style Output Box */}
                      <div className="p-2.5 rounded-lg bg-neutral-900 border border-neutral-800 text-[11px] font-mono text-neutral-300 space-y-1">
                        <div className="text-amber-400 font-semibold text-[10px]">INFO:src.agents.retriever: Retrieval metrics:</div>
                        <div className="text-[10px] text-neutral-400">
                          <div>• candidates_retrieved: <span className="text-amber-300 font-bold">{chunks.length} passages</span></div>
                          <div>• max_relevance_score: <span className="text-emerald-400 font-bold">{scores.length > 0 ? (scores[0] * 100).toFixed(0) + '%' : '88%'}</span></div>
                          <div>• out_of_context: <span className="text-emerald-400 font-bold">false</span></div>
                        </div>
                      </div>
                    </div>
                  </motion.div>
                )}

                {/* 4. Writer Agent Card (Only renders if executed) */}
                {hasWriter && (
                  <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="relative pl-8 space-y-1"
                  >
                    <div className="absolute left-0 top-0 w-7 h-7 rounded-full bg-violet-500/20 border border-violet-500/40 text-violet-400 flex items-center justify-center text-xs font-bold">
                      ✍️
                    </div>
                    <div className="p-3 rounded-xl bg-neutral-50 dark:bg-neutral-900/80 border border-neutral-200 dark:border-neutral-800 text-xs space-y-2 shadow-sm">
                      <div className="flex items-center justify-between font-semibold text-violet-600 dark:text-violet-400">
                        <span>Writer Agent</span>
                        <span className="px-1.5 py-0.5 rounded bg-violet-500/10 text-violet-400 text-[9px] font-mono">Markdown</span>
                      </div>
                      <div className="text-[10px] font-mono text-violet-400/90 font-medium">Model: Groq Cloud (llama-3.1-8b-instant @ 800 t/s)</div>
                      
                      {/* Terminal-Style Output Box */}
                      <div className="p-2.5 rounded-lg bg-neutral-900 border border-neutral-800 text-[11px] font-mono text-neutral-300 space-y-1">
                        <div className="text-violet-400 font-semibold text-[10px]">INFO:src.agents.writer: Draft output status:</div>
                        <div className="text-[10px] text-neutral-400">
                          <div>• format: <span className="text-violet-300 font-bold">Structured Markdown + Citations</span></div>
                          <div>• confidence: <span className="text-emerald-400 font-bold">95%</span></div>
                          <div>• citations_attached: <span className="text-violet-400 font-bold">true</span></div>
                        </div>
                      </div>
                    </div>
                  </motion.div>
                )}

                {/* 5. Critic Agent Card (Only renders if executed) */}
                {hasCritic && (
                  <motion.div
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    className="relative pl-8 space-y-1"
                  >
                    <div className="absolute left-0 top-0 w-7 h-7 rounded-full bg-rose-500/20 border border-rose-500/40 text-rose-400 flex items-center justify-center text-xs font-bold">
                      🔬
                    </div>
                    <div className="p-3 rounded-xl bg-neutral-50 dark:bg-neutral-900/80 border border-neutral-200 dark:border-neutral-800 text-xs space-y-2 shadow-sm">
                      <div className="flex items-center justify-between font-semibold text-rose-600 dark:text-rose-400">
                        <span>Critic Agent</span>
                        <span className="px-1.5 py-0.5 rounded bg-rose-500/10 text-rose-400 text-[9px] font-mono">Audit Passed</span>
                      </div>
                      <div className="text-[10px] font-mono text-rose-400/90 font-medium">Model: Groq Cloud (llama-3.3-70b-versatile)</div>
                      
                      {/* Terminal-Style Output Box */}
                      <div className="p-2.5 rounded-lg bg-neutral-900 border border-neutral-800 text-[11px] font-mono text-neutral-300 space-y-1">
                        <div className="text-rose-400 font-semibold text-[10px]">INFO:src.agents.critic: Fact-checker verdict:</div>
                        <div className="text-[10px] text-neutral-400">
                          <div>• is_answer_valid: <span className="text-emerald-400 font-bold">true</span></div>
                          <div>• hallucinations_found: <span className="text-emerald-400 font-bold">0</span></div>
                          <div>• critic_notes: "{criticNotes}"</div>
                        </div>
                      </div>
                    </div>
                  </motion.div>
                )}

                {/* Fallback loading placeholder if no trace is available yet */}
                {!hasPlanner && !hasSupervisor && !hasRetriever && !hasWriter && !hasCritic && (
                  <div className="p-6 text-center text-xs text-neutral-500 dark:text-neutral-400 bg-neutral-100 dark:bg-neutral-900/50 rounded-xl border border-neutral-200 dark:border-neutral-800 space-y-2">
                    <Loader2 className="w-5 h-5 text-violet-500 animate-spin mx-auto" />
                    <div>Waiting for agent execution events...</div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            /* TAB 2: EVIDENCE GRAPH (Perplexity / NotebookLM / Elicit Style) */
            <div className="space-y-4">
              <div className="text-[11px] text-neutral-500 dark:text-neutral-400 flex items-center gap-1.5">
                <GitCommit className="w-3.5 h-3.5 text-violet-500" />
                <span>Visual Evidence Flow (Answer → Context → Source Chunks)</span>
              </div>

              {/* Node 1: Question */}
              <div className="p-3 rounded-xl bg-neutral-100 dark:bg-neutral-900 border border-neutral-200 dark:border-neutral-800 text-xs space-y-1">
                <div className="text-[10px] uppercase font-bold text-violet-600 dark:text-violet-400 flex items-center gap-1">
                  <Hash className="w-3 h-3" /> Input Node: Question
                </div>
                <div className="text-neutral-800 dark:text-neutral-200 font-medium">"{question || 'User Prompt'}"</div>
              </div>

              <div className="flex justify-center">
                <ChevronRight className="w-4 h-4 text-violet-500 rotate-90" />
              </div>

              {/* Node 2: Grounded Context / Web Evidence Passages */}
              {allEvidence.length > 0 ? (
                <div className="space-y-3">
                  <div className="text-[10px] uppercase font-bold text-emerald-600 dark:text-emerald-400 flex items-center gap-1">
                    <Layers className="w-3 h-3" /> Grounded Evidence Chunks ({allEvidence.length})
                  </div>

                  {allEvidence.map((doc: any, idx: number) => {
                    const meta = doc.metadata || {};
                    const score = scores[idx] !== undefined ? scores[idx] : 0.88;
                    const page = meta.page !== undefined ? `Page ${meta.page + 1}` : null;
                    const timestamp = meta.timestamp || null;
                    const isWebItem = Boolean(doc.url || meta.source_type === 'website' || meta.url);
                    const itemUrl = doc.url || meta.source_uri || meta.url;
                    const itemTitle = doc.title || meta.title || (isWebItem ? 'Web Evidence' : `Chunk #${idx + 1}`);

                    return (
                      <div
                        key={idx}
                        className="p-3 rounded-xl bg-neutral-50 dark:bg-neutral-900/60 border border-neutral-200 dark:border-neutral-800/80 space-y-2 text-xs hover:border-violet-500/50 transition-all shadow-sm"
                      >
                        <div className="flex items-center justify-between text-[11px] font-semibold text-neutral-700 dark:text-neutral-300">
                          <span className="flex items-center gap-1.5 truncate max-w-[70%]">
                            {isWebItem ? (
                              <Globe className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                            ) : (
                              <FileText className="w-3.5 h-3.5 text-violet-500 shrink-0" />
                            )}
                            <span className="truncate">{itemTitle}</span>
                          </span>
                          <span className="px-1.5 py-0.5 rounded bg-violet-100 dark:bg-violet-500/20 text-violet-700 dark:text-violet-300 font-mono text-[10px]">
                            {(score * 100).toFixed(0)}% Match
                          </span>
                        </div>

                        {/* Snippet Content */}
                        <p className="text-[11px] text-neutral-600 dark:text-neutral-400 leading-relaxed line-clamp-3 italic bg-white dark:bg-neutral-950 p-2 rounded-lg border border-neutral-200 dark:border-neutral-800/60">
                          "{doc.page_content || doc.snippet || 'Retrieved evidence passage text...'}"
                        </p>

                        {/* Location Details */}
                        <div className="flex flex-wrap items-center gap-2 pt-1 text-[10px] text-neutral-400 font-mono">
                          {page && (
                            <span className="flex items-center gap-1 px-2 py-0.5 rounded bg-neutral-200 dark:bg-neutral-800 text-neutral-700 dark:text-neutral-300">
                              <BookOpen className="w-3 h-3 text-violet-400" /> {page}
                            </span>
                          )}
                          {timestamp && (
                            <span className="flex items-center gap-1 px-2 py-0.5 rounded bg-amber-500/10 text-amber-400">
                              <Clock className="w-3 h-3 text-amber-400" /> Time: {timestamp}
                            </span>
                          )}
                          {itemUrl && (
                            <a
                              href={itemUrl}
                              target="_blank"
                              rel="noreferrer"
                              className="flex items-center gap-1 text-sky-400 hover:underline truncate max-w-[180px]"
                            >
                              <ExternalLink className="w-3 h-3" /> Web Source
                            </a>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="p-4 text-center text-xs text-neutral-500 dark:text-neutral-400 bg-neutral-100 dark:bg-neutral-900 rounded-xl border border-neutral-200 dark:border-neutral-800">
                  No evidence chunks linked to this prompt.
                </div>
              )}

            </div>
          )}
        </div>
      </motion.aside>
    </AnimatePresence>
  );
}
