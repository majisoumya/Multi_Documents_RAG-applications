'use client';

import React, { useState, useEffect, useRef } from 'react';
import { apiClient, ApiError } from '@/lib/api';
import { ChatMessage, ConversationSession, ChatResponse } from '@/types/chat';
import Sidebar from '@/components/Sidebar';
import ChatArea from '@/components/ChatArea';
import ChatInput from '@/components/ChatInput';
import SourceModal from '@/components/SourceModal';
import TraceSidebar from '@/components/TraceSidebar';

export default function RAGFrontendPage() {
  const [sessions, setSessions] = useState<ConversationSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  
  const [loading, setLoading] = useState(false);
  const [isStreamingActive, setIsStreamingActive] = useState(false);
  const [error, setError] = useState<string | null>(null);
  
  const [isSidebarOpen, setIsSidebarOpen] = useState(true);
  const [isSourceModalOpen, setIsSourceModalOpen] = useState(false);
  const [isTraceSidebarOpen, setIsTraceSidebarOpen] = useState(false);
  const [selectedTraceMsg, setSelectedTraceMsg] = useState<ChatMessage | null>(null);
  
  const abortStreamRef = useRef<(() => void) | null>(null);
  const lastQuestionRef = useRef<{ text: string; isStreaming: boolean } | null>(null);

  // Load active sessions on mount
  useEffect(() => {
    loadSessions();
  }, []);

  // Load history whenever activeSessionId changes
  useEffect(() => {
    if (activeSessionId) {
      loadHistory(activeSessionId);
    } else {
      setMessages([]);
    }
  }, [activeSessionId]);

  const loadSessions = async () => {
    try {
      const data = await apiClient.getConversations();
      setSessions(data);
      
      if (data.length === 0) {
        handleNewChat();
      } else {
        const mostRecent = data[0];
        const hasMessages = (mostRecent.message_count || 0) > 0;
        const hasDocs = mostRecent.metadata?.active_document_ids && mostRecent.metadata.active_document_ids.length > 0;
        
        if (!hasMessages && !hasDocs) {
          // If the most recent chat is completely empty (no msgs, no docs), reuse it
          setActiveSessionId(mostRecent.conversation_id);
        } else {
          // Otherwise, it has content. Auto-create a fresh new chat!
          handleNewChat();
        }
      }
    } catch (err) {
      console.error('Failed to load sessions:', err);
    }
  };

  const loadHistory = async (sessionId: string) => {
    setError(null);
    try {
      const history = await apiClient.getHistory(sessionId);
      setMessages(history);
    } catch (err: any) {
      setError(`Could not load chat history: ${err.message || 'Error fetching messages'}`);
    }
  };

  const handleNewChat = async () => {
    if (isStreamingActive && abortStreamRef.current) {
      abortStreamRef.current();
    }
    setError(null);
    setLoading(false);
    setIsStreamingActive(false);

    try {
      const newSession = await apiClient.createConversation();
      setSessions((prev) => [newSession, ...prev]);
      setActiveSessionId(newSession.conversation_id);
      setMessages([]);
    } catch (err) {
      // Fallback local new session
      const localId = `session-${Date.now()}`;
      const localSession: ConversationSession = {
        conversation_id: localId,
        title: 'New Conversation',
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      };
      setSessions((prev) => [localSession, ...prev]);
      setActiveSessionId(localId);
      setMessages([]);
    }
  };

  const handleDeleteSession = async (sessionId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await apiClient.deleteConversation(sessionId);
      setSessions((prev) => prev.filter((s) => s.conversation_id !== sessionId));
      if (activeSessionId === sessionId) {
        const remaining = sessions.filter((s) => s.conversation_id !== sessionId);
        setActiveSessionId(remaining.length > 0 ? remaining[0].conversation_id : null);
      }
    } catch (err: any) {
      setError(`Failed to delete session: ${err.message}`);
    }
  };

  const handleSendMessage = async (questionText: string, useStreaming: boolean) => {
    if (!questionText.trim()) return;
    lastQuestionRef.current = { text: questionText, isStreaming: useStreaming };

    setError(null);
    setLoading(true);
    let currentSessionId = activeSessionId;

    // Create session if none selected
    if (!currentSessionId) {
      try {
        const created = await apiClient.createConversation(undefined, questionText.slice(0, 40));
        currentSessionId = created.conversation_id;
        setSessions((prev) => [created, ...prev]);
        setActiveSessionId(currentSessionId);
      } catch {
        currentSessionId = `session-${Date.now()}`;
        const fallbackSession = {
          conversation_id: currentSessionId,
          title: questionText.slice(0, 40) + '...',
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
        };
        setSessions((prev) => [fallbackSession, ...prev]);
        setActiveSessionId(currentSessionId);
      }
    } else {
      // Update session title if it was default
      setSessions((prev) =>
        prev.map((s) =>
          s.conversation_id === currentSessionId && (s.title === 'New Conversation' || !s.title)
            ? { ...s, title: questionText.slice(0, 40) + '...' }
            : s
        )
      );
    }

    // Append user message
    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: 'user',
      content: questionText,
      timestamp: new Date().toISOString(),
    };

    // Prepare placeholder assistant message
    const assistantId = `assistant-${Date.now()}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      timestamp: new Date().toISOString(),
      metadata: { isStreaming: useStreaming },
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);

    if (useStreaming) {
      setIsStreamingActive(true);
      setLoading(false);

      const abortFunc = apiClient.chatStream(questionText, currentSessionId, {
        onChunk: (chunkText, metadata) => {
          setMessages((prev) =>
            prev.map((msg) => {
              if (msg.id === assistantId) {
                return {
                  ...msg,
                  content: metadata?.answer || msg.content + chunkText,
                  metadata: {
                    ...msg.metadata,
                    ...metadata,
                    isStreaming: true,
                  },
                };
              }
              return msg;
            })
          );
        },
        onComplete: (fullResponse: ChatResponse) => {
          setIsStreamingActive(false);
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantId
                ? {
                    ...msg,
                    content: fullResponse.answer,
                    metadata: {
                      retrieval_result: fullResponse.retrieval_result,
                      sources: fullResponse.sources,
                      confidence: fullResponse.confidence,
                      key_points: fullResponse.key_points,
                      summary: fullResponse.summary,
                      follow_up_questions: fullResponse.follow_up_questions,
                      isStreaming: false,
                    },
                  }
                : msg
            )
          );
        },
        onError: (err) => {
          setIsStreamingActive(false);
          setError(`Streaming Error: ${err.message}`);
          setMessages((prev) =>
            prev.map((msg) =>
              msg.id === assistantId && !msg.content
                ? { ...msg, content: '❌ Error generating response.', metadata: { error: err.message, isStreaming: false } }
                : msg
            )
          );
        },
      });

      abortStreamRef.current = abortFunc;
    } else {
      // Standard non-streaming request
      setLoading(true);
      try {
        const response = await apiClient.chat(questionText, currentSessionId);
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantId
              ? {
                  ...msg,
                  content: response.answer,
                  metadata: {
                    retrieval_result: response.retrieval_result,
                    sources: response.sources,
                    confidence: response.confidence,
                    key_points: response.key_points,
                    summary: response.summary,
                    follow_up_questions: response.follow_up_questions,
                    isStreaming: false,
                  },
                }
              : msg
          )
        );
      } catch (err: any) {
        setError(`RAG Request Error: ${err.message}`);
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantId && !msg.content
              ? { ...msg, content: '❌ Request encountered an error.', metadata: { error: err.message } }
              : msg
          )
        );
      } finally {
        setLoading(false);
      }
    }
  };

  const handleStopStreaming = () => {
    if (abortStreamRef.current) {
      abortStreamRef.current();
      setIsStreamingActive(false);
      setMessages((prev) =>
        prev.map((msg) =>
          msg.metadata?.isStreaming
            ? { ...msg, metadata: { ...msg.metadata, isStreaming: false } }
            : msg
        )
      );
    }
  };

  const handleRetryLast = () => {
    if (lastQuestionRef.current) {
      // remove last error or incomplete assistant message
      setMessages((prev) => prev.filter((m) => m.role !== 'assistant' || m.content !== '❌ Request encountered an error.'));
      handleSendMessage(lastQuestionRef.current.text, lastQuestionRef.current.isStreaming);
    }
  };

  const activeSession = sessions.find((s) => s.conversation_id === activeSessionId);

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#0a0a0d] text-neutral-100 font-sans">
      {/* Sidebar Component */}
      <Sidebar
        sessions={sessions}
        activeSessionId={activeSessionId}
        onSelectSession={(id) => setActiveSessionId(id)}
        onNewChat={handleNewChat}
        onDeleteSession={handleDeleteSession}
        onOpenSourceModal={() => setIsSourceModalOpen(true)}
        isOpen={isSidebarOpen}
        onToggle={() => setIsSidebarOpen(!isSidebarOpen)}
      />

      {/* Main Chat Work area */}
      <div className="flex-1 flex flex-col h-full relative overflow-hidden">
        <ChatArea
          messages={messages}
          loading={loading}
          error={error}
          onSendMessage={(text, isStreaming) => handleSendMessage(text, isStreaming)}
          onRetryLast={handleRetryLast}
          onDismissError={() => setError(null)}
          onOpenSourceModal={() => setIsSourceModalOpen(true)}
          onToggleTraceSidebar={() => setIsTraceSidebarOpen(!isTraceSidebarOpen)}
          onInspectTraceMessage={(msg) => {
            setSelectedTraceMsg(msg);
            setIsTraceSidebarOpen(true);
          }}
          sessionTitle={activeSession?.title}
        />

        {/* Sticky Chat Input at the bottom */}
        <div className="shrink-0 bg-white dark:bg-[#0c0c0f] pt-2">
          <ChatInput
            onSendMessage={(text, isStreaming) => handleSendMessage(text, isStreaming)}
            onStopStreaming={handleStopStreaming}
            onOpenSourceModal={() => setIsSourceModalOpen(true)}
            disabled={loading}
            isStreamingActive={isStreamingActive}
          />
        </div>
      </div>

      {/* Right Drawer: Swarm Execution Trace & Evidence Graph */}
      <TraceSidebar
        isOpen={isTraceSidebarOpen}
        onClose={() => setIsTraceSidebarOpen(false)}
        metadata={selectedTraceMsg?.metadata || (messages.length > 0 ? (messages.filter(m => m.role === 'assistant').pop()?.metadata || {}) : {})}
        question={selectedTraceMsg?.content || (messages.length > 1 ? (messages.filter(m => m.role === 'user').pop()?.content || '') : '')}
        isStreamingActive={isStreamingActive}
      />

      {/* Source Ingestion Modal */}
      <SourceModal
        isOpen={isSourceModalOpen}
        onClose={() => setIsSourceModalOpen(false)}
        conversationId={activeSessionId || undefined}
        onSuccess={(res) => {
          console.log('Source ingested successfully:', res);
          const notificationMsg: ChatMessage = {
            id: `sys-${Date.now()}`,
            role: 'system',
            content: `📄 **Open Document Uploaded & Attached to Chat**\n- **Document ID**: \`${res.document_id}\`\n- **Source Type**: \`${res.source_type}\`\n- **Chunks Indexed**: **${res.chunks_created}** chunks\n\n_This document is now active in this chat. You can ask questions about it immediately!_`,
            timestamp: new Date().toISOString(),
          };
          setMessages((prev) => [...prev, notificationMsg]);
        }}
      />
    </div>
  );
}
