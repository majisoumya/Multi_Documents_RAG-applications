'use client';

import React, { useState } from 'react';
import { 
  X, 
  Upload, 
  Link as LinkIcon, 
  Video, 
  FileText, 
  CheckCircle2, 
  AlertCircle, 
  Loader2,
  Sparkles,
  HelpCircle
} from 'lucide-react';
import { apiClient, ApiError } from '@/lib/api';
import { IngestionResult } from '@/types/chat';

interface SourceModalProps {
  isOpen: boolean;
  onClose: () => void;
  onSuccess?: (result: IngestionResult) => void;
  conversationId?: string;
}

type TabType = 'local' | 'url' | 'youtube';

export default function SourceModal({ isOpen, onClose, onSuccess, conversationId }: SourceModalProps) {
  const [activeTab, setActiveTab] = useState<TabType>('url');
  const [inputUri, setInputUri] = useState('');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [customDocId, setCustomDocId] = useState('');
  const [reIngest, setReIngest] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<IngestionResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!isOpen) return null;

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (activeTab === 'local' && !selectedFile) {
      setError('Please select a file from your device to upload.');
      return;
    }
    if (activeTab !== 'local' && !inputUri.trim()) {
      setError('Please provide a file path or web URL.');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      let res: IngestionResult;
      if (activeTab === 'local' && selectedFile) {
        res = await apiClient.ingestFile(
          selectedFile,
          reIngest,
          customDocId.trim() || undefined,
          conversationId
        );
      } else {
        res = await apiClient.ingest(
          inputUri.trim(),
          reIngest,
          customDocId.trim() || undefined,
          conversationId
        );
      }
      setResult(res);
      if (onSuccess) {
        onSuccess(res);
      }
    } catch (err: any) {
      if (err instanceof ApiError) {
        setError(`Ingestion Failed (${err.status}): ${err.message}`);
      } else {
        setError(`Ingestion Error: ${err.message || 'Unknown error occurred'}`);
      }
    } finally {
      setLoading(false);
    }
  };

  const handleTabChange = (tab: TabType) => {
    setActiveTab(tab);
    setError(null);
    setResult(null);
    setSelectedFile(null);
    if (tab === 'youtube') {
      setInputUri('https://www.youtube.com/watch?v=');
    } else if (tab === 'url') {
      setInputUri('https://');
    } else {
      setInputUri('');
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-sm animate-in fade-in duration-200">
      <div className="w-full max-w-xl bg-[#141419] border border-neutral-800 rounded-2xl shadow-2xl overflow-hidden flex flex-col text-neutral-200">
        
        {/* Header */}
        <div className="px-6 py-5 border-b border-neutral-800/80 flex items-center justify-between bg-neutral-900/40">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-xl bg-violet-600/20 text-violet-400 border border-violet-500/30">
              <Sparkles className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-semibold text-white tracking-tight">Ingest Knowledge Source</h2>
              <p className="text-xs text-neutral-400">Add documents, websites, or YouTube videos to your Qdrant vector store</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-2 rounded-lg hover:bg-neutral-800 text-neutral-400 hover:text-white transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Navigation Tabs */}
        <div className="flex border-b border-neutral-800/80 bg-neutral-950/60 p-1.5 gap-1">
          <button
            type="button"
            onClick={() => handleTabChange('url')}
            className={`flex-1 py-2 px-3 rounded-xl flex items-center justify-center gap-2 text-sm font-medium transition-all ${
              activeTab === 'url'
                ? 'bg-neutral-800 text-white shadow-sm border border-neutral-700/80'
                : 'text-neutral-400 hover:text-neutral-200 hover:bg-neutral-900/50'
            }`}
          >
            <LinkIcon className="w-4 h-4 text-sky-400" />
            <span>Website URL</span>
          </button>

          <button
            type="button"
            onClick={() => handleTabChange('youtube')}
            className={`flex-1 py-2 px-3 rounded-xl flex items-center justify-center gap-2 text-sm font-medium transition-all ${
              activeTab === 'youtube'
                ? 'bg-neutral-800 text-white shadow-sm border border-neutral-700/80'
                : 'text-neutral-400 hover:text-neutral-200 hover:bg-neutral-900/50'
            }`}
          >
            <Video className="w-4 h-4 text-red-500" />
            <span>YouTube Video</span>
          </button>

          <button
            type="button"
            onClick={() => handleTabChange('local')}
            className={`flex-1 py-2 px-3 rounded-xl flex items-center justify-center gap-2 text-sm font-medium transition-all ${
              activeTab === 'local'
                ? 'bg-neutral-800 text-white shadow-sm border border-neutral-700/80'
                : 'text-neutral-400 hover:text-neutral-200 hover:bg-neutral-900/50'
            }`}
          >
            <FileText className="w-4 h-4 text-emerald-400" />
            <span>Local File</span>
          </button>
        </div>

        {/* Form Content */}
        <form onSubmit={handleIngest} className="p-6 space-y-5">
          {activeTab === 'url' && (
            <div className="space-y-2">
              <label className="block text-xs font-semibold text-neutral-300 uppercase tracking-wider">
                Website URL to Extract & Embed
              </label>
              <div className="relative">
                <LinkIcon className="absolute left-3.5 top-3.5 w-4 h-4 text-neutral-500" />
                <input
                  type="url"
                  value={inputUri}
                  onChange={(e) => setInputUri(e.target.value)}
                  placeholder="https://www.geeksforgeeks.org/..."
                  required
                  className="w-full pl-10 pr-4 py-3 bg-neutral-950 border border-neutral-800 rounded-xl text-sm text-white placeholder-neutral-500 focus:outline-none focus:border-violet-500 transition-colors"
                />
              </div>
              <p className="text-xs text-neutral-500 flex items-center gap-1.5">
                <HelpCircle className="w-3.5 h-3.5" />
                <span>Cleans HTML, removes navigation junk, and chunks into semantic passages.</span>
              </p>
            </div>
          )}

          {activeTab === 'youtube' && (
            <div className="space-y-2">
              <label className="block text-xs font-semibold text-neutral-300 uppercase tracking-wider">
                YouTube Video URL (Extracts Transcript)
              </label>
              <div className="relative">
                <Video className="absolute left-3.5 top-3.5 w-4 h-4 text-red-500" />
                <input
                  type="url"
                  value={inputUri}
                  onChange={(e) => setInputUri(e.target.value)}
                  placeholder="https://www.youtube.com/watch?v=..."
                  required
                  className="w-full pl-10 pr-4 py-3 bg-neutral-950 border border-neutral-800 rounded-xl text-sm text-white placeholder-neutral-500 focus:outline-none focus:border-red-500 transition-colors"
                />
              </div>
              <p className="text-xs text-neutral-500 flex items-center gap-1.5">
                <HelpCircle className="w-3.5 h-3.5" />
                <span>Automatically downloads and groups video transcripts with timestamps.</span>
              </p>
            </div>
          )}

          {activeTab === 'local' && (
            <div className="space-y-2">
              <label className="block text-xs font-semibold text-neutral-300 uppercase tracking-wider">
                Upload Document from Device (.PDF, .DOCX, .TXT, .MD)
              </label>
              
              {!selectedFile ? (
                <label className="flex flex-col items-center justify-center border-2 border-dashed border-neutral-800 hover:border-emerald-500/60 rounded-2xl p-8 bg-neutral-950/60 hover:bg-neutral-900/40 cursor-pointer transition-all group">
                  <input
                    type="file"
                    accept=".pdf,.docx,.txt,.md"
                    onChange={(e) => {
                      if (e.target.files && e.target.files[0]) {
                        setSelectedFile(e.target.files[0]);
                        setError(null);
                      }
                    }}
                    className="hidden"
                  />
                  <div className="w-12 h-12 rounded-2xl bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center mb-3 group-hover:scale-110 transition-transform">
                    <Upload className="w-6 h-6 text-emerald-400" />
                  </div>
                  <p className="text-sm font-medium text-white mb-1">
                    Click to upload or drag & drop file
                  </p>
                  <p className="text-xs text-neutral-500">
                    Supports PDF, DOCX, TXT, and Markdown files up to 50MB
                  </p>
                </label>
              ) : (
                <div className="flex items-center justify-between p-4 bg-emerald-950/20 border border-emerald-500/30 rounded-xl">
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="p-2.5 rounded-lg bg-emerald-500/20 text-emerald-400 shrink-0">
                      <FileText className="w-6 h-6" />
                    </div>
                    <div className="min-w-0">
                      <p className="text-sm font-medium text-white truncate">{selectedFile.name}</p>
                      <p className="text-xs text-emerald-400/80">
                        {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB • Ready to upload & ingest
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setSelectedFile(null)}
                    className="p-1.5 rounded-lg bg-neutral-900 hover:bg-neutral-800 text-neutral-400 hover:text-white transition-colors ml-3 shrink-0"
                    title="Remove file"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
              )}
              <p className="text-xs text-neutral-500 flex items-center gap-1.5 pt-1">
                <HelpCircle className="w-3.5 h-3.5 shrink-0" />
                <span>Uploads directly from your device to the server, extracts text, chunks, and embeds vectors into Qdrant.</span>
              </p>
            </div>
          )}

          {/* Advanced Options */}
          <div className="pt-2 border-t border-neutral-800/60 grid grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-neutral-400 mb-1">
                Custom Document ID (Optional)
              </label>
              <input
                type="text"
                value={customDocId}
                onChange={(e) => setCustomDocId(e.target.value)}
                placeholder="Auto-derived UUID"
                className="w-full px-3 py-2 bg-neutral-950 border border-neutral-800 rounded-lg text-xs text-white placeholder-neutral-600 focus:outline-none focus:border-violet-500"
              />
            </div>

            <div className="flex items-center pt-5">
              <label className="flex items-center gap-2.5 cursor-pointer text-xs text-neutral-300">
                <input
                  type="checkbox"
                  checked={reIngest}
                  onChange={(e) => setReIngest(e.target.checked)}
                  className="w-4 h-4 rounded border-neutral-700 bg-neutral-900 text-violet-600 focus:ring-violet-500/20"
                />
                <span>Force Re-ingest (Overwrite existing chunks)</span>
              </label>
            </div>
          </div>

          {/* Status Indicators */}
          {loading && (
            <div className="p-4 rounded-xl bg-violet-500/10 border border-violet-500/20 flex items-center gap-3 text-violet-300 text-sm animate-pulse">
              <Loader2 className="w-5 h-5 animate-spin shrink-0 text-violet-400" />
              <div>
                <p className="font-medium">Ingesting Knowledge Source...</p>
                <p className="text-xs text-violet-400/80">Loading, chunking, and embedding vectors with Gemini into Qdrant.</p>
              </div>
            </div>
          )}

          {error && (
            <div className="p-4 rounded-xl bg-red-500/10 border border-red-500/20 flex items-start gap-3 text-red-300 text-sm">
              <AlertCircle className="w-5 h-5 shrink-0 text-red-400 mt-0.5" />
              <div>
                <p className="font-semibold">Ingestion Failed</p>
                <p className="text-xs text-red-300/80 mt-0.5">{error}</p>
              </div>
            </div>
          )}

          {result && (
            <div className="p-4 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-sm space-y-2">
              <div className="flex items-center gap-2 text-emerald-400 font-semibold">
                <CheckCircle2 className="w-5 h-5" />
                <span>Ingestion Successful!</span>
              </div>
              <div className="grid grid-cols-2 gap-2 text-xs bg-black/40 p-3 rounded-lg border border-emerald-500/10 text-neutral-300">
                <div><span className="text-neutral-500">Doc ID:</span> <code className="text-emerald-300 font-mono">{result.document_id}</code></div>
                <div><span className="text-neutral-500">Source:</span> <span className="capitalize">{result.source_type}</span></div>
                <div><span className="text-neutral-500">Chunks:</span> <span className="font-semibold text-white">{result.chunks_created}</span></div>
                <div><span className="text-neutral-500">Status:</span> <span className="text-emerald-400">{result.status}</span></div>
              </div>
            </div>
          )}

          {/* Actions */}
          <div className="pt-2 flex justify-end gap-3 items-center">
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2.5 rounded-xl bg-neutral-900 hover:bg-neutral-800 text-neutral-300 text-sm font-medium transition-colors"
            >
              Close
            </button>
            {result && (
              <button
                type="button"
                onClick={() => {
                  setResult(null);
                  setSelectedFile(null);
                  if (activeTab === 'youtube') setInputUri('https://www.youtube.com/watch?v=');
                  else if (activeTab === 'url') setInputUri('https://');
                  else setInputUri('');
                  setError(null);
                }}
                className="px-4 py-2.5 rounded-xl bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/30 text-emerald-300 text-sm font-semibold transition-all flex items-center gap-2"
              >
                <Upload className="w-4 h-4" />
                <span>Upload Another Source</span>
              </button>
            )}
            <button
              type="submit"
              disabled={loading || (activeTab === 'local' ? !selectedFile : !inputUri.trim())}
              className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 hover:from-violet-500 hover:to-indigo-500 text-white text-sm font-semibold shadow-lg shadow-violet-600/20 disabled:opacity-50 disabled:cursor-not-allowed transition-all flex items-center gap-2"
            >
              {loading ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Processing...</span>
                </>
              ) : (
                <>
                  <Sparkles className="w-4 h-4" />
                  <span>{result ? 'Re-ingest Source' : 'Start Ingestion'}</span>
                </>
              )}
            </button>
          </div>
        </form>

      </div>
    </div>
  );
}
