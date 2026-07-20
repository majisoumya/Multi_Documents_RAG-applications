'use client';

import React from 'react';
import { AlertTriangle, RefreshCw, X } from 'lucide-react';

interface ErrorAlertProps {
  error: string;
  onRetry?: () => void;
  onDismiss?: () => void;
}

export default function ErrorAlert({ error, onRetry, onDismiss }: ErrorAlertProps) {
  return (
    <div className="flex gap-4 p-4 rounded-2xl bg-red-950/40 border border-red-500/30 text-red-200 max-w-3xl animate-in fade-in duration-200 shadow-lg">
      <div className="w-8 h-8 rounded-xl bg-red-500/20 text-red-400 flex items-center justify-center shrink-0 border border-red-500/30">
        <AlertTriangle className="w-4 h-4" />
      </div>

      <div className="flex-1 space-y-2 pt-0.5">
        <div className="flex items-center justify-between">
          <h4 className="text-sm font-semibold text-red-300">RAG Request Encountered an Error</h4>
          {onDismiss && (
            <button
              onClick={onDismiss}
              className="p-1 rounded-md hover:bg-red-900/40 text-red-400 hover:text-red-200 transition-colors"
            >
              <X className="w-4 h-4" />
            </button>
          )}
        </div>
        
        <p className="text-xs text-red-200/80 leading-relaxed font-mono bg-black/30 p-2.5 rounded-lg border border-red-500/10">
          {error}
        </p>

        {onRetry && (
          <div className="pt-1 flex justify-end">
            <button
              onClick={onRetry}
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-red-500/20 hover:bg-red-500/30 text-red-200 text-xs font-medium border border-red-500/30 transition-all active:scale-95"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Retry Request</span>
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
