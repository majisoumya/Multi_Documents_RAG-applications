'use client';

import React from 'react';
import {
  Plus,
  MessageSquare,
  Trash2,
  Database,
  Sparkles,
  PanelLeftClose,
  PanelLeftOpen,
  FolderOpen
} from 'lucide-react';
import { ConversationSession } from '@/types/chat';

interface SidebarProps {
  sessions: ConversationSession[];
  activeSessionId: string | null;
  onSelectSession: (id: string) => void;
  onNewChat: () => void;
  onDeleteSession: (id: string, e: React.MouseEvent) => void;
  onOpenSourceModal: () => void;
  isOpen: boolean;
  onToggle: () => void;
}

import { useTheme } from '@/components/ThemeProvider';
import { Moon, Sun } from 'lucide-react';

export default function Sidebar({
  sessions,
  activeSessionId,
  onSelectSession,
  onNewChat,
  onDeleteSession,
  onOpenSourceModal,
  isOpen,
  onToggle,
}: SidebarProps) {
  const { theme, setTheme } = useTheme();

  if (!isOpen) {
    return (
      <button
        onClick={onToggle}
        className="fixed top-4 left-4 z-50 p-2.5 rounded-xl bg-white dark:bg-neutral-900 border border-neutral-200 dark:border-neutral-800 text-neutral-600 dark:text-neutral-300 hover:text-black dark:hover:text-white shadow-lg transition-all"
        title="Open Sidebar"
      >
        <PanelLeftOpen className="w-5 h-5" />
      </button>
    );
  }

  return (
    <aside className="w-72 h-screen flex flex-col bg-[#f9f9f9] dark:bg-[#0f0f12] border-r border-neutral-200/60 dark:border-neutral-800/80 text-neutral-800 dark:text-neutral-200 select-none shrink-0 transition-all duration-300 z-40 relative">
      {/* Header & Toggle */}
      <div className="p-4 flex items-center justify-between border-b border-neutral-200 dark:border-neutral-800/60">
        <div className="flex items-center gap-2.5 font-semibold text-lg tracking-tight bg-gradient-to-r from-violet-600 to-indigo-600 dark:from-violet-400 dark:via-purple-300 dark:to-indigo-400 bg-clip-text text-transparent">
          <div className="w-7 h-7 rounded-lg bg-gradient-to-tr from-violet-600 to-indigo-600 flex items-center justify-center shadow-md shadow-violet-500/20">
            <Sparkles className="w-4 h-4 text-white animate-pulse" />
          </div>
          <span>OmniDoc AI</span>
        </div>
        <button
          onClick={onToggle}
          className="p-1.5 rounded-lg hover:bg-neutral-100 dark:hover:bg-neutral-800 text-neutral-500 dark:text-neutral-400 transition-colors"
        >
          <PanelLeftClose className="w-5 h-5" />
        </button>
      </div>

      {/* Action Buttons */}
      <div className="p-3 space-y-2">
        <button
          onClick={onNewChat}
          className="w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl bg-gradient-to-r from-violet-600 to-indigo-600 text-white font-medium shadow-md shadow-violet-600/20 hover:from-violet-500 hover:to-indigo-500 active:scale-[0.99] transition-all"
        >
          <Plus className="w-5 h-5" />
          <span>New Conversation</span>
        </button>

        <button
          onClick={onOpenSourceModal}
          className="w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl bg-neutral-50 hover:bg-neutral-100 dark:bg-neutral-900/80 dark:hover:bg-neutral-800 border border-neutral-200 dark:border-neutral-800/80 text-neutral-700 dark:text-neutral-300 transition-all group"
        >
          <div className="flex items-center gap-3">
            <FolderOpen className="w-4 h-4 text-violet-600 dark:text-violet-400 group-hover:scale-110 transition-transform" />
            <span>Manage Sources</span>
          </div>
          <span className="text-xs px-2 py-0.5 rounded-full bg-violet-100 text-violet-700 dark:bg-violet-500/10 dark:text-violet-300 border border-violet-200 dark:border-violet-500/20">
            Ingest
          </span>
        </button>
      </div>

      {/* Conversation List */}
      <div className="flex-1 overflow-y-auto px-3 py-2 space-y-1 scrollbar-thin scrollbar-thumb-neutral-200 dark:scrollbar-thumb-neutral-800">
        <div className="px-2 py-1 text-[11px] font-semibold tracking-wider text-neutral-400 dark:text-neutral-500 uppercase">
          Recent Sessions
        </div>

        {sessions.length === 0 ? (
          <div className="text-center py-10 px-4 text-neutral-400 dark:text-neutral-500 text-sm">
            <MessageSquare className="w-8 h-8 mx-auto mb-2 opacity-30 stroke-1" />
            <p>No conversations yet.</p>
          </div>
        ) : (
          sessions.map((session) => {
            const isActive = session.conversation_id === activeSessionId;
            return (
              <div
                key={session.conversation_id}
                onClick={() => onSelectSession(session.conversation_id)}
                className={`group flex items-center justify-between px-3 py-2.5 rounded-xl cursor-pointer transition-all text-sm ${isActive
                    ? 'bg-neutral-100 dark:bg-neutral-800/90 text-neutral-900 dark:text-white font-medium border border-neutral-200 dark:border-neutral-700 shadow-sm'
                    : 'text-neutral-600 dark:text-neutral-400 hover:bg-neutral-50 dark:hover:bg-neutral-900/60 border border-transparent'
                  }`}
              >
                <div className="flex items-center gap-3 truncate pr-2">
                  <MessageSquare className={`w-4 h-4 shrink-0 ${isActive ? 'text-violet-600 dark:text-violet-400' : 'text-neutral-400 dark:text-neutral-500'}`} />
                  <span className="truncate">{session.title || 'Conversation Session'}</span>
                </div>
                <button
                  onClick={(e) => onDeleteSession(session.conversation_id, e)}
                  className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-red-50 dark:hover:bg-red-500/20 text-neutral-400 hover:text-red-500 dark:hover:text-red-400 transition-all shrink-0"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            );
          })
        )}
      </div>

      {/* Footer System Status & Theme Toggle */}
      <div className="p-3 m-3 rounded-xl bg-neutral-50 dark:bg-neutral-950/80 border border-neutral-200 dark:border-neutral-800/60 text-xs text-neutral-500 dark:text-neutral-400 space-y-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Database className="w-3.5 h-3.5 text-emerald-500 dark:text-emerald-400" />
            <span className="font-medium text-neutral-700 dark:text-neutral-300">Qdrant Cloud</span>
          </div>
          <button
            onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
            className="p-1.5 rounded-md hover:bg-neutral-200 dark:hover:bg-neutral-800 transition-colors"
            title="Toggle Theme"
          >
            {theme === 'dark' ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
        </div>
      </div>
    </aside>
  );
}
